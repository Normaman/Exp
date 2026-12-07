"""Paired coupled/decoupled neighbor sampling, final L1 only; NO fitting."""
import argparse
import json
import math
from pathlib import Path
import time

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint,TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger
import torch

from experiments.afr_fre.train import StudyExperiment as ReportingBase
from experiments.cross_band_kernel.train import StudyData,EpochSampler
from experiments.cross_band_kernel.run import verify_recipe
from experiments.coherent_band_recovery.training import identity
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.fmr_fre_v2.structure_metrics import fixed_regions,region_metrics
from experiments.fmr_fre_v2.audit import raw_statistics,assert_safe_raw_statistics
from train_experiment import load_model_weights,batch_ssim,make_latest_checkpoint,CompactCheckpointResume
from utils.evaluation_progress import atomic_json,file_digest
from utils.dataset_utils import TASK_NAMES
from .model import AdaIR,optimizer_groups,initialization_record,is_new
from .operators import field_gradient_summary
from .run import ROOT,directories
from experiments.local_band_transfer_v2.cached_validation import ReferenceMetricCache


class StructureReferenceCache(ReferenceMetricCache):
    VERSION=2

    @staticmethod
    def _validate(record):
        if set(record) not in ({'psnr','ssim'},{'psnr','ssim','regions'}):
            raise RuntimeError('Invalid source metric/structure cache fields')
        if not all(math.isfinite(record[k]) for k in ('psnr','ssim')):
            raise RuntimeError('Nonfinite source cache metric')
        if 'regions' in record:
            values=record['regions']
            if (set(values)!={'keep_gradient_mae','affected_pixel_mse','flat_pixel_mse'} or
                    not all(math.isfinite(v) and v>=0 for v in values.values())):
                raise RuntimeError('Invalid source structure proxy cache')


class StudyExperiment(ReportingBase):
    def __init__(self,cfg):
        pl.LightningModule.__init__(self)
        self.cfg=cfg
        self.save_hyperparameters(dict(cfg=cfg,model_variant='cart_ablation_deformable_band_reparam_'+cfg['arm']))
        state=load_model_weights(Path(cfg['init_ckpt']))
        torch.manual_seed(cfg['seed'])
        self.net=AdaIR(configuration='deformable_band_reparam_'+cfg['arm'],source_state=state)
        groups=optimizer_groups(self.net,cfg['backbone_lr'],cfg['retained_lr'],cfg['new_lr'])
        self.initialization=initialization_record(self.net)
        self.trainability={g['name']:dict(parameters=sum(p.numel() for p in g['params']),lr=g['lr']) for g in groups}
        reference=Source().eval().requires_grad_(False)
        reference.load_state_dict(state,strict=True)
        object.__setattr__(self,'_reference',reference)
        self.results,self.checkpoints=directories(cfg)
        self.history_path=self.results/'history.json'
        self.history=json.loads(self.history_path.read_text()) if self.history_path.exists() else []
        self.epoch_started=time.monotonic()
        self._gradient_epoch=None

    def configure_optimizers(self):
        return torch.optim.AdamW(optimizer_groups(self.net,self.cfg['backbone_lr'],self.cfg['retained_lr'],self.cfg['new_lr']),
            betas=(.9,.999),eps=1e-8,weight_decay=.01)

    def training_step(self,batch,batch_idx):
        _,image,target=batch
        prediction=self.net(image)
        with torch.autocast(device_type=image.device.type,enabled=False):
            loss=(prediction.float()-target.float()).abs().mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite final L1 loss')
        self.log('train_loss',loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=image.shape[0])
        return loss

    def on_fit_start(self):
        atomic_json(self.results/'initialization_load.json',dict(self.initialization,groups=self.trainability,
            source_sha256=self.cfg['source_sha256'],
            discarded_source_keys=self.net.discarded_keys))
        print('DEFORMABLE-REPARAM TRAINABILITY: '+json.dumps(self.initialization),flush=True)

    def on_save_checkpoint(self,checkpoint):
        checkpoint['deformable_band_reparam_recipe_sha256']=identity(self.cfg)
        checkpoint['deformable_band_reparam_source_sha256']=self.cfg['source_sha256']

    def on_load_checkpoint(self,checkpoint):
        if (checkpoint.get('deformable_band_reparam_recipe_sha256')!=identity(self.cfg) or
                checkpoint.get('deformable_band_reparam_source_sha256')!=self.cfg['source_sha256']):
            raise RuntimeError('Changed native recipe/source initialization')

    def on_train_start(self):
        expected=self.trainer.datamodule.start_epoch
        actual=getattr(self.trainer.datamodule.sampler,'last_iterator_epoch',expected)
        if actual!=expected or int(self.current_epoch)!=expected:
            raise RuntimeError('Wrong resumed/prefetched sampling epoch')
        path=self.results/'initial_scale_audit.json'
        report=json.loads(path.read_text()) if path.exists() else {}
        if report.get('recipe_sha256')!=identity(self.cfg) or report.get('status')!='passed':
            raise RuntimeError('Missing complete pre-update RGB amplitude audit')

    def on_train_epoch_start(self):
        self.epoch_started=time.monotonic()
        for i in (1,2,3):getattr(self.net,f'fre{i}').frequency_refine.collect_diagnostics=False
        print(f"DEFORMABLE-REPARAM {self.cfg['arm']} epoch{self.current_epoch+1}/{self.cfg['epochs']}; "
              f"updates/epoch={self.cfg['updates_per_epoch']}; "
              f"LRs={[(g['name'],g['lr']) for g in self.trainer.optimizers[0].param_groups]}",flush=True)

    def on_after_backward(self):
        if self._gradient_epoch==self.current_epoch:
            return
        record=dict(epoch=self.current_epoch+1,global_step=int(self.global_step),interaction_gradients={})
        for name,p in self.net.named_parameters():
            if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all()):
                raise RuntimeError('Missing/nonfinite ACTIVE gradient: '+name)
            if p.requires_grad and is_new(name):
                record['interaction_gradients'][name]=float(p.grad.float().norm())
        record['note']='Source center aggregation active at init. Paired neighbor-gradient reparameterization. Finite gradients do not prove gains.'
        record['field_gradient_summary']={f'fre{i}':field_gradient_summary(getattr(self.net,f'fre{i}').frequency_refine) for i in (1,2,3)}
        path=self.results/'gradient_history.json'
        old=json.loads(path.read_text()) if path.exists() else []
        atomic_json(path,[r for r in old if r['epoch']<record['epoch']]+[record])
        self._gradient_epoch=self.current_epoch

    def on_validation_epoch_start(self):
        if not hasattr(self,'reference_cache'):
            protocol=dict(source_sha256=self.cfg['source_sha256'],seed=self.cfg['seed'],
                patch=self.cfg['patch_size'],train_root=self.cfg['train_root'],lists_sha256=self.cfg['lists_sha256'],
                code_sha256=self.cfg['code_sha256'],precision='FP32_no_TF32',torch=str(torch.__version__),
                cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),structure_schema=2,
                device=torch.cuda.get_device_name(self.device) if self.device.type=='cuda' else 'cpu')
            self.reference_cache=StructureReferenceCache(self.results.parent/'reference_cache',protocol)
        super().on_validation_epoch_start()
        self._raw_rows=[]
        self._initial_differences=[]
        for i in (1,2,3):getattr(self.net,f'fre{i}').frequency_refine.collect_diagnostics=True

    def validation_step(self,batch,batch_idx):
        metadata,image,target=batch
        task,content=int(metadata[1][0]),metadata[2][0]
        baseline=self.reference_cache.get(task,content)
        def measure(value):
            pred=value.float().clamp(0,1)
            mse=(pred-target.float()).square().mean().clamp_min(1e-12)
            return pred,float(-10*mse.log10()),float(batch_ssim(pred,target.float())[0])
        # Every derivative, region mask and native/altered score uses FP32.
        with torch.autocast(device_type=self.device.type,enabled=False):
            if baseline is None or self.trainer.sanity_checking:
                self._reference.to(self.device)
                reference_raw=self._reference(image.float())
                reference_prediction,bp,bs=measure(reference_raw)
                baseline=dict(psnr=bp,ssim=bs)
                if task in (1,3):
                    masks,clean_gradient=fixed_regions(image,target)
                    baseline['regions']=region_metrics(reference_prediction,target,masks,clean_gradient)
                self.reference_cache.put(task,content,baseline);self.cache_misses+=1
            else:
                self.cache_hits+=1
            raw=self.net(image.float())
            if self.trainer.sanity_checking:
                self._initial_differences.append(float((raw-reference_raw).abs().max()))
            prediction,psnr,ssim=measure(raw)
            if not all(math.isfinite(v) for v in (psnr,ssim)):
                raise RuntimeError('Nonfinite validation metrics')
            if self.trainer.sanity_checking:
                self._raw_rows.append(raw_statistics(raw))
            row=self.statistics[task]
            for key,value in dict(count=1,psnr=psnr,ssim=ssim,base_psnr=baseline['psnr'],base_ssim=baseline['ssim']).items():
                row[key]+=value
            for key,value in self.net.adapter_diagnostics().items():
                self.mechanism[key].append(float(value))
            if task in (1,3):
                regions,clean_grad=fixed_regions(image,target)
                native_regions=region_metrics(prediction,target,regions,clean_grad)
                for key,value in native_regions.items():
                    self.mechanism[TASK_NAMES[task]+'_'+key].append(value)
                    if 'regions' in baseline:
                        base=baseline['regions'][key]
                        self.mechanism[TASK_NAMES[task]+'_source_'+key].append(base)
                        self.mechanism[TASK_NAMES[task]+'_delta_'+key].append(value-base)
            if (not self.trainer.sanity_checking and (self.current_epoch+1)%5==0 and
                    task in (1,3) and row['count']<=self.cfg['intervention_crops_per_task']):
                modes=['center_only','zero_coefficients','no_condition','shuffle_condition']
                modes+=['zero_offsets','mean_offsets','shuffle_offsets']
                if self.cfg['arm']=='decoupled':modes+=['no_reparam']
                try:
                    for mode in modes:
                        self.net.set_intervention(mode)
                        altered,ap,_=measure(self.net(image.float()))
                        changed=region_metrics(altered,target,regions,clean_grad)
                        self.interventions.append(dict(task=TASK_NAMES[task],image=metadata[0][0],mode=mode,
                            delta_psnr=ap-psnr,output_change_rms=float((altered-prediction).square().mean().sqrt()),
                            region_delta={k:v-native_regions[k] for k,v in changed.items()}))
                finally:
                    self.net.set_intervention('native')

    def on_validation_epoch_end(self):
        initial=self.trainer.sanity_checking
        super().on_validation_epoch_end()
        if initial:
            values={key:sum(x[key] for x in self._raw_rows)/len(self._raw_rows)
                    for key in ('raw_rms','outside_01_fraction')}
            report=dict(recipe_sha256=identity(self.cfg),status='passed',images=len(self._raw_rows),raw=values,
                        max_source_abs_error=max(self._initial_differences),atol=self.cfg['initial_atol'],
                        note='All pre-update FP32 outputs must match source; no functional fitting')
            try:
                assert_safe_raw_statistics(values)
                if report['max_source_abs_error']>self.cfg['initial_atol']:
                    raise RuntimeError('Source-function initialization mismatch; formal training NOT started')
            except RuntimeError:
                report['status']='failed';atomic_json(self.results/'initial_scale_audit.json',report);raise
            atomic_json(self.results/'initial_scale_audit.json',report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();cfg=json.loads(args.config.read_text());verify_recipe(cfg)
    if not torch.cuda.is_available():
        raise RuntimeError('Formal training/calibration requires CUDA')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pl.seed_everything(cfg['seed'],workers=True)
    results,weights=directories(cfg)
    if not args.resume and weights.exists() and any(weights.iterdir()):
        raise RuntimeError('Existing weights; refusing fresh optimization')
    resume,start_epoch=None,0
    if args.resume:
        resume=weights/'last.ckpt'
        saved=torch.load(resume,map_location='cpu',weights_only=False,mmap=True)
        start_epoch=int(saved['epoch'])+1
        if (saved.get('deformable_band_reparam_recipe_sha256')!=identity(cfg) or
                int(saved['global_step'])!=start_epoch*cfg['updates_per_epoch']):
            raise RuntimeError('Only same-recipe completed-epoch resume is supported')
        del saved
    module=StudyExperiment(cfg)
    best=ModelCheckpoint(dirpath=weights,filename='best-macro-{epoch:03d}-{val_macro_delta_psnr:.4f}',
        monitor='val_macro_delta_psnr',mode='max',save_top_k=1,auto_insert_metric_name=False,save_on_train_epoch_end=False)
    callbacks=[EpochSampler(),best,make_latest_checkpoint(weights),TQDMProgressBar(refresh_rate=10)]
    if args.resume:
        callbacks.insert(0,CompactCheckpointResume(best))
    trainer=pl.Trainer(accelerator='gpu',devices=1,max_epochs=cfg['epochs'],precision=cfg['precision'],
        accumulate_grad_batches=cfg['accumulate'],logger=CSVLogger(str(ROOT/'experiment_logs'),name=cfg['tag']+'-'+cfg['arm'],version=0),
        callbacks=callbacks,num_sanity_val_steps=0 if args.resume else -1,deterministic='warn',benchmark=False,
        check_val_every_n_epoch=1,log_every_n_steps=25,enable_model_summary=False,default_root_dir=results)
    trainer.fit(module,datamodule=StudyData(cfg,start_epoch),ckpt_path=str(resume) if resume else None,
                weights_only=False if resume else None)
    if not trainer.interrupted and trainer.current_epoch>=cfg['epochs']:
        atomic_json(results/'complete.json',dict(status='complete',epochs=cfg['epochs'],recipe_sha256=identity(cfg),
            best=best.best_model_path,last=str(weights/'last.ckpt'),global_step=int(trainer.global_step)))


if __name__=='__main__':
    main()
