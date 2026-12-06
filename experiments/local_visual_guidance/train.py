"""Paired-budget final-L1 training with explicit TQDM and full FP32 validation."""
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
from .model import AdaIR,optimizer_groups,initialization_record,is_core
from .losses import demand_loss,demand_metrics
from .run import ROOT,directories


class StudyExperiment(ReportingBase):
    def __init__(self,cfg):
        pl.LightningModule.__init__(self)
        self.cfg=cfg
        self.save_hyperparameters(dict(cfg=cfg,model_variant='cart_ablation_local_visual_guidance_'+cfg['arm']))
        state=load_model_weights(Path(cfg['init_ckpt']))
        torch.manual_seed(cfg['seed'])
        self.net=AdaIR(configuration='local_visual_guidance_'+cfg['arm'],source_state=state)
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
            pixel=(prediction.float()-target.float()).abs().mean()
            proxy=demand_loss(self.net,image,target,self.cfg['demand_tau'])
            weight=self.cfg['demand_weight'] if self.cfg['arm']=='supervised' else 0.
            loss=pixel+weight*proxy
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite local-visual loss')
        for name,value in dict(train_loss=loss,train_pixel=pixel,train_demand=proxy).items():
            self.log(name,value,on_step=True,on_epoch=True,prog_bar=name=='train_loss',batch_size=image.shape[0])
        # Sparse probes at the PREDICTED MAP, not an all-layer conflict claim.
        if batch_idx%100==0:
            logits=self.net.bottleneck_enhancer.afem.last_logits
            main=torch.autograd.grad(pixel,logits,retain_graph=True)[0].float().norm()
            auxiliary=torch.autograd.grad(proxy,logits,retain_graph=True)[0].float().norm()
            self.log('map_aux_to_main_grad_ratio',weight*auxiliary/main.clamp_min(1e-12),on_step=True)
        return loss

    def on_fit_start(self):
        atomic_json(self.results/'initialization_load.json',dict(self.initialization,groups=self.trainability,
            source_sha256=self.cfg['source_sha256'],
            discarded_source_keys=self.net.discarded_keys))
        print('LOCAL-VISUAL TRAINABILITY: '+json.dumps(self.initialization),flush=True)

    def on_save_checkpoint(self,checkpoint):
        checkpoint['local_visual_guidance_recipe_sha256']=identity(self.cfg)

    def on_load_checkpoint(self,checkpoint):
        if checkpoint.get('local_visual_guidance_recipe_sha256')!=identity(self.cfg):
            raise RuntimeError('Changed native local-visual recipe')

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
        print(f"LOCAL-VISUAL {self.cfg['arm']} epoch{self.current_epoch+1}/{self.cfg['epochs']}; "
              f"updates/epoch={self.cfg['updates_per_epoch']}; "
              f"LRs={[(g['name'],g['lr']) for g in self.trainer.optimizers[0].param_groups]}",flush=True)

    def on_after_backward(self):
        if self._gradient_epoch==self.current_epoch:
            return
        record=dict(epoch=self.current_epoch+1,global_step=int(self.global_step),interaction_gradients={})
        for name,p in self.net.named_parameters():
            if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all()):
                raise RuntimeError('Missing/nonfinite ACTIVE gradient: '+name)
            if p.requires_grad and is_core(name):
                record['interaction_gradients'][name]=float(p.grad.float().norm())
        record['note']='Demand output head is zero-initialized for exact source equivalence; earlier new-head layers open after its first update. Auxiliary cannot reach source tensors.'
        path=self.results/'gradient_history.json'
        old=json.loads(path.read_text()) if path.exists() else []
        atomic_json(path,[r for r in old if r['epoch']<record['epoch']]+[record])
        self._gradient_epoch=self.current_epoch

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self._raw_rows=[]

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
            if baseline is None:
                self._reference.to(self.device)
                _,bp,bs=measure(self._reference(image.float()))
                baseline=dict(psnr=bp,ssim=bs)
                self.reference_cache.put(task,content,baseline);self.cache_misses+=1
            else:
                self.cache_hits+=1
            raw=self.net(image.float())
            prediction,psnr,ssim=measure(raw)
            if not all(math.isfinite(v) for v in (psnr,ssim)):
                raise RuntimeError('Nonfinite validation metrics')
            if self.trainer.sanity_checking:
                self._raw_rows.append(raw_statistics(raw))
            row=self.statistics[task]
            for key,value in dict(count=1,psnr=psnr,ssim=ssim,base_psnr=baseline['psnr'],base_ssim=baseline['ssim']).items():
                row[key]+=value
            condition_scores=demand_metrics(self.net,image,target,self.cfg['demand_tau'])
            condition_scores.update({TASK_NAMES[task]+'_'+k:v for k,v in list(condition_scores.items())})
            for key,value in {**self.net.adapter_diagnostics(),**condition_scores}.items():
                self.mechanism[key].append(float(value))
            if task in (1,3):
                regions,clean_grad=fixed_regions(image,target)
                native_regions=region_metrics(prediction,target,regions,clean_grad)
                for key,value in native_regions.items():
                    self.mechanism[TASK_NAMES[task]+'_'+key].append(value)
            if (not self.trainer.sanity_checking and (self.current_epoch+1)%5==0 and
                    task in (1,3) and row['count']<=self.cfg['intervention_crops_per_task']):
                modes=['identity_condition','image_mean','shuffle_condition']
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
                        note='Numerical amplitude safety; separate source-equivalence check below; no fitting')
            try:
                assert_safe_raw_statistics(values)
            except RuntimeError:
                report['status']='failed';atomic_json(self.results/'initial_scale_audit.json',report);raise
            entry=json.loads((self.results/'initial_metrics.json').read_text())
            max_delta=max(abs(r['delta_psnr']) for r in entry['tasks'].values())
            if max_delta>2e-5:
                report['status']='failed'
                atomic_json(self.results/'initial_scale_audit.json',report)
                raise RuntimeError('Unexpected initial source regression: '+str(max_delta))
            report['initial_max_abs_delta_psnr']=max_delta
            atomic_json(self.results/'initial_scale_audit.json',report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();cfg=json.loads(args.config.read_text());verify_recipe(cfg)
    if not torch.cuda.is_available():
        raise RuntimeError('Formal training requires idle CUDA')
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
        if (saved.get('local_visual_guidance_recipe_sha256')!=identity(cfg) or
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
