"""Offline paired training; L1 only, full active backbone, constant LR."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from experiments.afr_fre.train import StudyExperiment as ReportingBase
from experiments.cross_band_kernel.train import StudyData, EpochSampler
from experiments.cross_band_kernel.run import verify_recipe
from experiments.coherent_band_recovery.training import identity, datasets
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.deformable_band_reparam.train import StructureReferenceCache
from experiments.fmr_fre_v2.structure_metrics import fixed_regions, region_metrics
from experiments.fmr_fre_v2.audit import raw_statistics, assert_safe_raw_statistics
from train_experiment import load_model_weights, batch_ssim, make_latest_checkpoint, CompactCheckpointResume
from utils.evaluation_progress import atomic_json, file_digest
from utils.dataset_utils import TASK_NAMES
from .model import AdaIR, optimizer_groups, initialization_record, is_new
from .prepare import prepare, verified_prepared
from .run import ROOT, directories


def score(raw, target):
    prediction = raw.float().clamp(0,1)
    mse = (prediction-target.float()).square().mean().clamp_min(1e-12)
    return prediction, float(-10*mse.log10()), float(batch_ssim(prediction,target.float())[0])


class StudyExperiment(ReportingBase):
    def __init__(self, cfg, prepared):
        pl.LightningModule.__init__(self)
        self.cfg, self.prepared_sha256 = cfg, file_digest(prepared)
        self.save_hyperparameters(dict(cfg=cfg, model_variant='cart_ablation_wavelet_group_prior_'+cfg['arm'],
            prepared_sha256=self.prepared_sha256))
        state = load_model_weights(cfg['init_ckpt'])
        torch.manual_seed(cfg['seed'])
        self.net = AdaIR(configuration='wavelet_group_prior_'+cfg['arm'], source_state=state)
        payload = torch.load(prepared, map_location='cpu', weights_only=False, mmap=True)
        if payload.get('preparation_signature')!=identity(cfg) or not payload.get('preparation_only'):
            raise RuntimeError('Wrong arm-specific migration checkpoint')
        self.net.load_state_dict(load_model_weights(prepared), strict=True)
        groups = optimizer_groups(self.net,cfg['backbone_lr'],cfg['retained_lr'],cfg['new_lr'],carrier_adapter_lr=cfg['carrier_adapter_lr'])
        self.trainability = {g['name']:dict(parameters=sum(p.numel() for p in g['params']),lr=g['lr']) for g in groups}
        self.initialization = initialization_record(self.net)
        reference = Source().eval().requires_grad_(False)
        reference.load_state_dict(state,strict=True)
        object.__setattr__(self,'_reference',reference)
        self.results, self.checkpoints = directories(cfg)
        self.history_path = self.results/'history.json'
        self.history = json.loads(self.history_path.read_text()) if self.history_path.exists() else []
        self.epoch_started, self._gradient_epoch = time.monotonic(), None

    def configure_optimizers(self):
        return torch.optim.AdamW(optimizer_groups(self.net,self.cfg['backbone_lr'],self.cfg['retained_lr'],self.cfg['new_lr'],carrier_adapter_lr=self.cfg['carrier_adapter_lr']),
            betas=(.9,.999),eps=1e-8,weight_decay=.01)

    def training_step(self, batch, batch_idx):
        _,image,target = batch
        prediction = self.net(image)
        with torch.autocast(device_type=image.device.type,enabled=False):
            loss = (prediction.float()-target.float()).abs().mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite final L1')
        self.log('train_loss',loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=image.shape[0])
        return loss

    def on_fit_start(self):
        atomic_json(self.results/'initialization_load.json',dict(self.initialization,groups=self.trainability,
            prepared_sha256=self.prepared_sha256,source_sha256=self.cfg['source_sha256'],
            discarded_source_keys=self.net.discarded_keys))
        print('WAVELET-GROUP-PRIOR TRAINABILITY '+json.dumps(self.initialization),flush=True)

    def on_save_checkpoint(self, checkpoint):
        checkpoint['wavelet_group_prior_recipe_sha256'] = identity(self.cfg)
        checkpoint['wavelet_group_prior_prepared_sha256'] = self.prepared_sha256

    def on_load_checkpoint(self, checkpoint):
        if (checkpoint.get('wavelet_group_prior_recipe_sha256')!=identity(self.cfg) or
                checkpoint.get('wavelet_group_prior_prepared_sha256')!=self.prepared_sha256):
            raise RuntimeError('Changed arm/recipe/prepared initialization')

    def on_train_start(self):
        data = self.trainer.datamodule
        if int(self.current_epoch)!=data.start_epoch or getattr(data.sampler,'last_iterator_epoch',data.start_epoch)!=data.start_epoch:
            raise RuntimeError('Wrong resumed/prefetched sampling epoch')
        report = json.loads((self.results/'initial_scale_audit.json').read_text())
        if report.get('recipe_sha256')!=identity(self.cfg) or report.get('status')!='passed':
            raise RuntimeError('Missing full pre-update initialization audit')

    def on_train_epoch_start(self):
        self.epoch_started = time.monotonic()
        for i in (1,2,3):
            getattr(self.net,f'fre{i}').core.collect_diagnostics = False
        print(f"WAVELET-GROUP-PRIOR {self.cfg['arm']} epoch{self.current_epoch+1}/{self.cfg['epochs']}; "
            f"updates/epoch={self.cfg['updates_per_epoch']}; "
            f"LRs={[(g['name'],g['lr']) for g in self.trainer.optimizers[0].param_groups]}",flush=True)

    def on_after_backward(self):
        if self._gradient_epoch==self.current_epoch:
            return
        values = {}
        for name,p in self.net.named_parameters():
            if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all()):
                raise RuntimeError('Missing/nonfinite ACTIVE gradient: '+name)
            if p.requires_grad and is_new(name):
                values[name] = float(p.grad.float().norm())
        path = self.results/'gradient_history.json'
        rows = json.loads(path.read_text()) if path.exists() else []
        atomic_json(path,[x for x in rows if x['epoch']<self.current_epoch+1]+[
            dict(epoch=self.current_epoch+1,global_step=int(self.global_step),gradients=values)])
        self._gradient_epoch = self.current_epoch

    def on_validation_epoch_start(self):
        protocol = dict(source_sha256=self.cfg['source_sha256'],seed=self.cfg['seed'],patch=self.cfg['patch_size'],
            train_root=self.cfg['train_root'],lists_sha256=self.cfg['lists_sha256'],code_sha256=self.cfg['code_sha256'],
            precision='FP32_no_TF32',torch=str(torch.__version__),cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),structure_schema=2,
            device=torch.cuda.get_device_name(self.device) if self.device.type=='cuda' else 'cpu')
        if not hasattr(self,'reference_cache'):
            self.reference_cache = StructureReferenceCache(self.results.parent/'reference_cache',protocol)
        # Initialize the shared reporter without constructing its schema1 cache.
        self.statistics = defaultdict(lambda:dict(count=0,psnr=0.,ssim=0.,base_psnr=0.,base_ssim=0.))
        self.mechanism, self.interventions = defaultdict(list), []
        self.cache_hits = self.cache_misses = 0
        self._raw_rows = []
        for i in (1,2,3):
            getattr(self.net,f'fre{i}').core.collect_diagnostics = True

    def validation_step(self, batch, batch_idx):
        metadata,image,target = batch
        task,content = int(metadata[1][0]),metadata[2][0]
        baseline = self.reference_cache.get(task,content)
        with torch.autocast(device_type=image.device.type,enabled=False):
            if baseline is None:
                self._reference.to(self.device)
                reference,bp,bs = score(self._reference(image.float()),target)
                baseline = dict(psnr=bp,ssim=bs)
                if task in (1,3):
                    masks,gradient = fixed_regions(image,target)
                    baseline['regions'] = region_metrics(reference,target,masks,gradient)
                self.reference_cache.put(task,content,baseline)
                self.cache_misses += 1
            else:
                self.cache_hits += 1
            raw = self.net(image.float())
            prediction,psnr,ssim = score(raw,target)
            # Checks unclamped outputs, not only apparently finite clipped PSNR.
            measures = raw_statistics(raw)
            if self.trainer.sanity_checking:
                self._raw_rows.append(measures)
            row = self.statistics[task]
            for k,v in dict(count=1,psnr=psnr,ssim=ssim,base_psnr=baseline['psnr'],base_ssim=baseline['ssim']).items():
                row[k] += v
            for k,v in self.net.adapter_diagnostics().items():
                self.mechanism[k].append(float(v))
            if task in (1,3):
                masks,gradient = fixed_regions(image,target)
                regions = region_metrics(prediction,target,masks,gradient)
                for k,v in regions.items():
                    self.mechanism[TASK_NAMES[task]+'_'+k].append(v)
                    self.mechanism[TASK_NAMES[task]+'_source_'+k].append(baseline['regions'][k])
                    self.mechanism[TASK_NAMES[task]+'_delta_'+k].append(v-baseline['regions'][k])
                if not self.trainer.sanity_checking and (self.current_epoch+1)%5==0 and row['count']<=self.cfg['intervention_crops_per_task']:
                    modes = ['no_shrink', 'no_nonlinear', 'one_step', 'no_feedback']
                    if self.cfg['arm']=='group':
                        modes += ['identity_groups','uniform_groups','shuffle_groups']
                    try:
                        for mode in modes:
                            self.net.set_intervention(mode)
                            altered,ap,_ = score(self.net(image.float()),target)
                            changed = region_metrics(altered,target,masks,gradient)
                            self.interventions.append(dict(task=TASK_NAMES[task],image=metadata[0][0],mode=mode,
                                delta_psnr=ap-psnr,output_change_rms=float((altered-prediction).square().mean().sqrt()),
                                region_delta={k:v-regions[k] for k,v in changed.items()}))
                    finally:
                        self.net.set_intervention('native')

    def on_validation_epoch_end(self):
        initial = self.trainer.sanity_checking
        super().on_validation_epoch_end()
        if initial:
            raw = {k:sum(x[k] for x in self._raw_rows)/len(self._raw_rows)
                   for k in ('raw_rms','outside_01_fraction')}
            report = dict(recipe_sha256=identity(self.cfg),prepared_sha256=self.prepared_sha256,
                status='passed',images=len(self._raw_rows),raw=raw,
                note='Numerical safety ONLY; task PSNR damage is in initial_metrics.json, NOT treated as improvement')
            try:
                assert_safe_raw_statistics(raw)
            except RuntimeError:
                report['status']='failed'
                atomic_json(self.results/'initial_scale_audit.json',report)
                raise
            atomic_json(self.results/'initial_scale_audit.json',report)


@torch.inference_mode()
def audit_prepared(cfg, prepared):
    """Full initial RGB scores WITHOUT a Trainer, formal optimizer or updates."""
    net = AdaIR(configuration='wavelet_group_prior_'+cfg['arm']).cuda().eval()
    net.load_state_dict(load_model_weights(prepared),strict=True)
    source = Source().cuda().eval().requires_grad_(False)
    source.load_state_dict(load_model_weights(cfg['init_ckpt']),strict=True)
    _,validation = datasets(cfg)
    loader = DataLoader(validation,batch_size=1,num_workers=cfg['num_workers'],pin_memory=True)
    rows, raw_rows = defaultdict(list), []
    for metadata,image,target in tqdm(loader,desc='Full initial RGB audit (NO formal training)',dynamic_ncols=True):
        image,target = image.cuda(non_blocking=True).float(),target.cuda(non_blocking=True).float()
        with torch.autocast('cuda',enabled=False):
            raw = net(image)
            _,p,s = score(raw,target)
            _,bp,bs = score(source(image),target)
            raw_rows.append(raw_statistics(raw))
            rows[TASK_NAMES[int(metadata[1][0])]].append(dict(psnr=p,ssim=s,base_psnr=bp,base_ssim=bs))
    if set(rows)!=set(cfg['tasks']):
        raise RuntimeError('Incomplete initial RGB audit')
    tasks = {}
    for task,values in rows.items():
        item = {k:sum(v[k] for v in values)/len(values) for k in values[0]}
        tasks[task] = dict(item,count=len(values),delta_psnr=item['psnr']-item['base_psnr'])
    raw = {k:sum(x[k] for x in raw_rows)/len(raw_rows) for k in ('raw_rms','outside_01_fraction')}
    assert_safe_raw_statistics(raw)
    record = dict(recipe_sha256=identity(cfg),prepared_sha256=file_digest(prepared),tasks=tasks,raw=raw,
        macro_delta_psnr=sum(v['delta_psnr'] for v in tasks.values())/5,
        kind='After bounded migration, BEFORE formal training; fixed holdout, NOT public test')
    atomic_json(directories(cfg)[0]/'prepared_rgb_audit.json',record)
    print('PREPARED RGB AUDIT '+json.dumps(record),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--prepare-only',action='store_true')
    args = p.parse_args()
    if args.resume and args.prepare_only:
        raise ValueError('Resume never prepares again')
    cfg = json.loads(args.config.read_text())
    if cfg.get('study') != 'wavelet_group_prior':
        raise RuntimeError('Expected a native wavelet-group-prior recipe')
    verify_recipe(cfg)
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    if not torch.cuda.is_available():
        raise RuntimeError('Formal training/preparation requires idle CUDA')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.backends.cudnn.benchmark=False
    pl.seed_everything(cfg['seed'],workers=True)
    results,weights = directories(cfg)
    if not args.resume and weights.exists() and any(weights.iterdir()):
        raise RuntimeError('Existing trained weights; refusing overwrite')
    prepared = verified_prepared(cfg) if args.resume else prepare(cfg)
    if args.prepare_only:
        audit_prepared(cfg,prepared)
        print('Preparation/audit only; NO formal training.',flush=True)
        return
    resume, start = None, 0
    if args.resume:
        resume = weights/'last.ckpt'
        saved = torch.load(resume,map_location='cpu',weights_only=False,mmap=True)
        start = int(saved['epoch'])+1
        if (saved.get('wavelet_group_prior_recipe_sha256')!=identity(cfg) or
                saved.get('wavelet_group_prior_prepared_sha256')!=file_digest(prepared) or
                int(saved['global_step'])!=start*cfg['updates_per_epoch']):
            raise RuntimeError('Only same-recipe completed-epoch native resume is supported')
        del saved
    module = StudyExperiment(cfg,prepared)
    best = ModelCheckpoint(dirpath=weights,filename='best-macro-{epoch:03d}-{val_macro_delta_psnr:.4f}',
        monitor='val_macro_delta_psnr',mode='max',save_top_k=1,auto_insert_metric_name=False,save_on_train_epoch_end=False)
    callbacks = [EpochSampler(),best,make_latest_checkpoint(weights),TQDMProgressBar(refresh_rate=10)]
    if args.resume:
        callbacks.insert(0,CompactCheckpointResume(best))
    trainer = pl.Trainer(accelerator='gpu',devices=1,max_epochs=cfg['epochs'],precision=cfg['precision'],
        accumulate_grad_batches=cfg['accumulate'],logger=CSVLogger(str(ROOT/'experiment_logs'),name=cfg['tag']+'-'+cfg['arm'],version=0),
        callbacks=callbacks,num_sanity_val_steps=0 if args.resume else -1,deterministic='warn',benchmark=False,
        check_val_every_n_epoch=1,log_every_n_steps=25,enable_model_summary=False,default_root_dir=results)
    trainer.fit(module,datamodule=StudyData(cfg,start),ckpt_path=str(resume) if resume else None,
        weights_only=False if resume else None)
    if not trainer.interrupted and trainer.current_epoch>=cfg['epochs']:
        atomic_json(results/'complete.json',dict(status='complete',epochs=cfg['epochs'],recipe_sha256=identity(cfg),
            best=best.best_model_path,last=str(weights/'last.ckpt'),global_step=int(trainer.global_step)))


if __name__ == '__main__':
    main()
