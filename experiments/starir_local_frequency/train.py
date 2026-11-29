"""Offline-only training. No AdaIR weights, teacher or task-conditioned routes."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from evaluate_experiment import restore,metrics,clean_state_dict
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json
from .model import StarIR
from .operators import auxiliary_loss
from .runtime import check
from .data import datasets


def rgb_metrics(prediction,target):
    a=prediction.detach().float().clamp(0,1)[0].permute(1,2,0).cpu().numpy()
    b=target.detach().float()[0].permute(1,2,0).cpu().numpy()
    return metrics(a,b)


class SelectedCheckpoint(ModelCheckpoint):
    def on_validation_end(self,trainer,module):
        if module.selection_ready:super().on_validation_end(trainer,module)

    def on_train_epoch_end(self,trainer,module):
        if module.selection_ready:super().on_train_epoch_end(trainer,module)


class Experiment(pl.LightningModule):
    def __init__(self,configuration):
        super().__init__()
        self.save_hyperparameters(dict(configuration=configuration,model_variant='starir_lf_'+configuration['arm']))
        self.cfg=configuration
        self.net=StarIR(configuration['arm'])
        self.full_dataset=None;self.full_indices=[];self.selection_ready=False

    def configure_optimizers(self):
        optimizer=torch.optim.AdamW(self.net.parameters(),lr=self.cfg['lr'],betas=(.9,.999),weight_decay=0.)
        warmup=self.cfg['warmup_updates']
        schedule=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:min((step+1)/max(warmup,1),1.))
        return dict(optimizer=optimizer,lr_scheduler=dict(scheduler=schedule,interval='step'))

    def on_train_epoch_start(self):
        self.trainer.train_dataloader.sampler.set_epoch(self.current_epoch)
        print(f"Full StarIR {self.cfg['arm']}: epoch {self.current_epoch+1}/{self.cfg['epochs']}; "
              'all weights trainable; five families20%; noise25; no automatic stop/decay',flush=True)

    def training_step(self,batch,batch_idx):
        _,image,target=batch
        prediction,records=self.net(image,return_aux=True)
        pixel=F.l1_loss(prediction.float(),target.float())
        image_aux,gain=pixel*0,pixel*0
        if records:image_aux,gain=auxiliary_loss(records,target,self.cfg['arm']=='contribution')
        ramp=min((self.global_step+1)/max(self.cfg['warmup_updates'],1),1.)
        loss=pixel+ramp*(self.cfg['image_aux_weight']*image_aux+self.cfg['gain_weight']*gain)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss; inspect checkpoint/data')
        for name,value in dict(pixel=pixel,image_aux=image_aux,gain=gain,total=loss).items():
            self.log('train_'+name,value,on_step=True,on_epoch=True,batch_size=len(image),prog_bar=name=='total')
        self.log('learning_rate',self.optimizers().param_groups[0]['lr'],on_step=True)
        return loss

    def on_validation_epoch_start(self):
        self.stats=defaultdict(list);self.selection_ready=False

    def validation_step(self,batch,batch_idx):
        meta,image,target=batch
        with torch.autocast(device_type=image.device.type,enabled=False):
            self.stats[TASK_NAMES[int(meta[1][0])]].append(rgb_metrics(self.net(image.float()),target))

    def on_validation_epoch_end(self):
        epoch=self.current_epoch+1
        summary={t:dict(count=len(v),psnr=statistics.mean(x[0] for x in v),ssim=statistics.mean(x[1] for x in v))
                 for t,v in self.stats.items()}
        if len(summary)!=5:raise RuntimeError('Incomplete five-task validation')
        folder=Path(self.cfg['result_dir'])
        record=dict(epoch=epoch,kind='fixed_center_crop_FP32',metrics=summary)
        atomic_json(folder/f'validation-{epoch:03d}.json',record)
        self.log_dict({f'val_psnr_{t}':r['psnr'] for t,r in summary.items()})
        print('Crop validation: '+json.dumps(summary),flush=True)
        if epoch%5==0 or epoch==self.cfg['epochs']:
            full=defaultdict(list)
            for position,index in enumerate(self.full_indices):
                meta,x,y=self.full_dataset[index]
                task=int(meta[1]);x=x[None].to(self.device);y=y[None].to(self.device)
                with torch.autocast(device_type=self.device.type,enabled=False):
                    tile=256 if task==5 and min(x.shape[-2:])>32 else 0
                    value=rgb_metrics(restore(self.net,x.float(),tile,32),y)
                full[TASK_NAMES[task]].append(value)
                if (position+1)%25==0 or position+1==len(self.full_indices):
                    print(f'Full-image validation {position+1}/{len(self.full_indices)}',flush=True)
            values={t:dict(count=len(v),psnr=statistics.mean(x[0] for x in v),ssim=statistics.mean(x[1] for x in v))
                    for t,v in full.items()}
            score=statistics.mean(v['psnr'] for v in values.values())
            atomic_json(folder/f'full-validation-{epoch:03d}.json',dict(epoch=epoch,metrics=values,score=score,
                inventory=[self.full_dataset.sample_ids[i] for i in self.full_indices]))
            self.log('val_score',score);self.selection_ready=True
            print('Full-image validation: '+json.dumps(values),flush=True)
        if epoch%5==0:
            history={int(p.stem.split('-')[-1]):json.loads(p.read_text())['metrics'] for p in folder.glob('validation-*.json')}
            means=lambda start,end:{t:statistics.mean(history[i][t]['psnr'] for i in range(start,end+1)) for t in summary}
            recent=means(epoch-4,epoch);previous=means(epoch-9,epoch-5) if epoch>=10 else None
            report=dict(epoch=epoch,recent_five=recent,previous_five=previous,
                changes={t:recent[t]-previous[t] for t in recent} if previous else None,
                note='Crop means are trends, not test metrics. Report only: no automatic stop/LR decrease.')
            atomic_json(folder/f'window-{epoch:03d}.json',report)
            print('每5轮汇报：'+json.dumps(report,ensure_ascii=False),flush=True)

    def on_load_checkpoint(self,checkpoint):
        if checkpoint['hyper_parameters']['configuration']!=self.cfg:raise RuntimeError('Resume recipe differs')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration',type=Path,required=True)
    args=parser.parse_args();cfg=json.loads(args.configuration.read_text());check(cfg)
    # Refuse accidental CPU formal training; CPU unit tests never enter main().
    if not torch.cuda.is_available():raise RuntimeError('Formal study requires CUDA')
    pl.seed_everything(cfg['seed'],workers=True)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True,warn_only=True)
    checkpoint_dir=Path(cfg['checkpoint_dir']);last=checkpoint_dir/'last.ckpt'
    start=0
    if last.exists():
        payload=torch.load(last,map_location='cpu',weights_only=False,mmap=True)
        if payload['hyper_parameters']['configuration']!=cfg:raise RuntimeError('Resume recipe differs')
        start=int(payload['epoch'])+1
        if start>=cfg['epochs']:
            print('Requested training already complete');return
        del payload
    train,crops,full,indices=datasets(cfg,start)
    generator=torch.Generator().manual_seed(cfg['seed'])
    loader=DataLoader(train,batch_size=cfg['batch_size'],sampler=train.sampler,num_workers=cfg['workers'],
        pin_memory=True,persistent_workers=cfg['workers']>0,drop_last=True,generator=generator)
    validation=DataLoader(crops,batch_size=1,shuffle=False,num_workers=cfg['workers'],pin_memory=True)
    # Reset before constructing every arm: common backbone tensors match exactly.
    pl.seed_everything(cfg['seed'],workers=True)
    model=Experiment(cfg);model.full_dataset=full;model.full_indices=indices
    if cfg['init_starir'] and not last.exists():
        payload=torch.load(cfg['init_starir'],map_location='cpu',weights_only=False,mmap=True)
        state=clean_state_dict(payload)
        if any(k.startswith('local_frequency.') for k in state):raise RuntimeError('Initial weights must be PURE official StarIR')
        # Validate exact official keys before adding any new module state.
        pure=StarIR('baseline');pure.load_state_dict(state,strict=True)
        if cfg['arm']!='baseline':state.update({k:v for k,v in model.net.state_dict().items() if k.startswith('local_frequency.')})
        model.net.load_state_dict(state,strict=True)
        del pure,payload,state
    common=dict(dirpath=str(checkpoint_dir),auto_insert_metric_name=False)
    best=SelectedCheckpoint(**common,filename='best-{epoch:03d}-{val_score:.4f}',monitor='val_score',mode='max',save_top_k=1)
    rolling=ModelCheckpoint(**common,filename='unused',save_top_k=0,save_last=True,every_n_epochs=1)
    trainer=pl.Trainer(accelerator='gpu',devices=1,max_epochs=cfg['epochs'],precision=cfg['precision'],
        accumulate_grad_batches=cfg['accumulation'],gradient_clip_val=1.,num_sanity_val_steps=0,
        logger=CSVLogger(cfg['log_dir'],name='',version='version_0'),callbacks=[best,rolling],
        log_every_n_steps=25,deterministic='warn')
    trainer.fit(model,loader,validation,ckpt_path=str(last) if last.exists() else None)
    atomic_json(checkpoint_dir/'training_complete.json',dict(epochs=cfg['epochs'],global_step=trainer.global_step,
        fingerprint=cfg['fingerprint'],last=str(last),best=best.best_model_path))


if __name__=='__main__':main()
