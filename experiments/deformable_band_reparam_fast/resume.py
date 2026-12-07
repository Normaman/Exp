"""Restore native model+AdamW+epoch sampler; keep immutable base recipe intact."""
import argparse
import json
import time
from pathlib import Path
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint,TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger
import torch
from experiments.deformable_band_reparam import train as native
from experiments.deformable_band_reparam.run import ROOT,directories
from experiments.coherent_band_recovery.training import identity
from experiments.cross_band_kernel.run import verify_recipe
from train_experiment import make_latest_checkpoint,CompactCheckpointResume
from utils.evaluation_progress import atomic_json,file_digest
from .runtime import install


def runtime_descriptor(settings):
    return dict(version=1,settings=settings,base_operator='UNCHANGED; runtime only',
        implementation={str(p.relative_to(ROOT)):file_digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))})


def inspect_checkpoint(cfg,payload):
    if (payload.get('deformable_band_reparam_recipe_sha256')!=identity(cfg) or
            payload.get('deformable_band_reparam_source_sha256')!=cfg['source_sha256']):
        raise RuntimeError('Wrong native source/recipe checkpoint')
    completed=int(payload['epoch'])+1
    if completed<1 or int(payload['global_step'])!=completed*cfg['updates_per_epoch']:
        raise RuntimeError('Only a complete-epoch checkpoint can be resumed')
    states=payload.get('optimizer_states',[])
    expected={'backbone':cfg['backbone_lr'],'retained_adapters':cfg['retained_lr'],'new_sampling':cfg['new_lr']}
    if len(states)!=1 or not states[0].get('state'):
        raise RuntimeError('Missing AdamW state: not a full resume checkpoint')
    groups=states[0].get('param_groups',[])
    if {g.get('name'):g.get('lr') for g in groups}!=expected:
        raise RuntimeError('Changed optimizer groups or LR')
    return completed


class FastExperiment(native.StudyExperiment):
    def __init__(self,cfg,descriptor,total_epochs,start_epoch):
        super().__init__(cfg)
        self.fast_descriptor=descriptor
        self.runtime_total_epochs=total_epochs
        self.runtime_start_epoch=start_epoch
        if descriptor['settings'] is not None:install(self.net,descriptor['settings'])

    def on_fit_start(self):
        atomic_json(self.results/'fast_runtime_load.json',dict(runtime=self.fast_descriptor,
            total_epochs=self.runtime_total_epochs,starting_completed_epoch=self.runtime_start_epoch,
            original_recipe_sha256=identity(self.cfg),optimizer_restored_by_trainer=True))
        print('FAST RESUME: same batch/draws/384updates/LR/loss; no new weights or optimizer reset',flush=True)

    def on_save_checkpoint(self,checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint['deformable_band_reparam_fast']=dict(runtime=self.fast_descriptor,total_epochs=self.runtime_total_epochs)

    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        previous=checkpoint.get('deformable_band_reparam_fast')
        if previous is not None and (previous['runtime']!=self.fast_descriptor or
                int(previous['total_epochs'])>self.runtime_total_epochs):
            raise RuntimeError('Changed fast runtime or reduced training limit')

    def on_train_start(self):
        super().on_train_start()
        expected=self.runtime_start_epoch*self.cfg['updates_per_epoch']
        if int(self.global_step)!=expected:
            raise RuntimeError('Optimizer/global-step restoration failed')
        actual={g['name']:g['lr'] for g in self.trainer.optimizers[0].param_groups}
        required={'backbone':self.cfg['backbone_lr'],'retained_adapters':self.cfg['retained_lr'],'new_sampling':self.cfg['new_lr']}
        if actual!=required:raise RuntimeError('Restored LR mismatch')
        path=self.results/'fast_resume_transitions.json'
        rows=json.loads(path.read_text()) if path.exists() else []
        rows.append(dict(start_epoch=self.runtime_start_epoch,next_phase_epoch=self.runtime_start_epoch+1,
            global_step=int(self.global_step),total_epochs=self.runtime_total_epochs,runtime=self.fast_descriptor))
        atomic_json(path,rows)
        print(f'VERIFIED: resume at epoch{self.current_epoch+1}, global_step={self.global_step}, optimizer/sampler restored',flush=True)

    def on_train_epoch_start(self):
        self.epoch_started=time.monotonic()
        for i in (1,2,3):getattr(self.net,f'fre{i}').frequency_refine.collect_diagnostics=False
        print(f'FAST DEFORMABLE-REPARAM epoch{self.current_epoch+1}/{self.runtime_total_epochs}; '
            f"updates/epoch={self.cfg['updates_per_epoch']}; LRs={[(g['name'],g['lr']) for g in self.trainer.optimizers[0].param_groups]}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--total-epochs',type=int,required=True)
    args=p.parse_args();cfg=json.loads(args.config.read_text());verify_recipe(cfg)
    selection=json.loads(args.selection.read_text())
    descriptor=runtime_descriptor(selection['selected'])
    if selection['runtime']!=descriptor or selection['base_recipe_sha256']!=identity(cfg):
        raise RuntimeError('Changed selected runtime/base recipe')
    results,weights=directories(cfg);last=weights/'last.ckpt'
    payload=torch.load(last,map_location='cpu',weights_only=False,mmap=True)
    start=inspect_checkpoint(cfg,payload)
    previous=payload.get('deformable_band_reparam_fast')
    if previous is not None and previous['runtime']!=descriptor:raise RuntimeError('Saved runtime mismatch')
    if args.total_epochs<=start:raise RuntimeError('No remaining epochs; use a higher total limit')
    del payload
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for offline formal resume')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pl.seed_everything(cfg['seed'],workers=True)
    module=FastExperiment(cfg,descriptor,args.total_epochs,start)
    best=ModelCheckpoint(dirpath=weights,filename='best-macro-{epoch:03d}-{val_macro_delta_psnr:.4f}',
        monitor='val_macro_delta_psnr',mode='max',save_top_k=1,auto_insert_metric_name=False,save_on_train_epoch_end=False)
    callbacks=[CompactCheckpointResume(best),native.EpochSampler(),best,make_latest_checkpoint(weights),TQDMProgressBar(refresh_rate=10)]
    trainer=pl.Trainer(accelerator='gpu',devices=1,max_epochs=args.total_epochs,precision=cfg['precision'],
        accumulate_grad_batches=cfg['accumulate'],logger=CSVLogger(str(ROOT/'experiment_logs'),name=cfg['tag']+'-'+cfg['arm'],version=0),
        callbacks=callbacks,num_sanity_val_steps=0,deterministic='warn',benchmark=False,
        check_val_every_n_epoch=1,log_every_n_steps=25,enable_model_summary=False,default_root_dir=results)
    trainer.fit(module,datamodule=native.StudyData(cfg,start),ckpt_path=str(last),weights_only=False)
    if not trainer.interrupted and trainer.current_epoch>=args.total_epochs:
        atomic_json(results/'complete.json',dict(status='complete',epochs=args.total_epochs,
            original_recipe_epochs=cfg['epochs'],recipe_sha256=identity(cfg),fast_runtime=descriptor,
            best=best.best_model_path,last=str(last),global_step=int(trainer.global_step)))


if __name__=='__main__':main()
