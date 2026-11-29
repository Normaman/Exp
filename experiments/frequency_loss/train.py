import torch
from experiments.star_encoder import train as base
from experiments.star_encoder_transfer.train import TransferExperiment
from experiments.star_encoder_startup_fix import stable_dataset_defaults
from .runtime import register,VARIANTS,source_digest,paths,check_initialization
from .calibrate import load_calibration
from .losses import restoration_loss
from .validation import full_validation


class FrequencyLossExperiment(TransferExperiment):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        cfg = self.hparams.study_configuration
        calibration = load_calibration(cfg)
        self.frequency_coefficient = 0. if cfg['arm'] == 'l1' else calibration['weights'][cfg['arm']]
        self.save_hyperparameters(dict(frequency_loss_version=1,loss='L1' if cfg['arm']=='l1' else 'L1+'+cfg['arm'],
            frequency_coefficient=self.frequency_coefficient,frequency_scope=cfg['frequency_loss_scope'],
            calibration_integrity=calibration['integrity']))

    def training_step(self,batch,batch_idx):
        meta,image,target = batch
        prediction = self.net(image)
        cfg = self.hparams.study_configuration
        progress = min((self.global_step+1)/max(cfg['frequency_warmup_updates'],1),1.)
        loss,parts = restoration_loss(prediction,target,meta[1],cfg['arm'],self.frequency_coefficient,
                                     progress,cfg['frequency_loss_scope'])
        for name,value in parts.items():
            self.log('loss_'+name,value,on_step=True,on_epoch=True,batch_size=len(image))
        if cfg['arm'] != 'l1' and batch_idx%200 == 0:
            # Stop at restored RGB: diagnose the added loss without an extra
            # backward through the restoration network or modifying .grad.
            gp = torch.autograd.grad(parts['pixel'],prediction,retain_graph=True)[0].float()
            gf = torch.autograd.grad(parts['weighted_spectral'],prediction,retain_graph=True)[0].float()
            self.log('frequency_output_gradient_ratio',gf.norm()/gp.norm().clamp_min(1e-12),on_step=True,on_epoch=False)
            self.log('frequency_output_gradient_cosine',(gp*gf).sum()/(gp.norm()*gf.norm()).clamp_min(1e-12),on_step=True,on_epoch=False)
        self.log('frequency_ramp',progress,on_step=True,on_epoch=False)
        self.log('train_loss',loss,on_step=True,on_epoch=True,prog_bar=True,batch_size=len(image))
        return loss

    def on_train_epoch_start(self):
        self._configure_cart_trainability(); self.selection_ready = False
        cfg = self.hparams.study_configuration
        self.trainer.train_dataloader.sampler.set_epoch(cfg['source_epoch']+self.current_epoch)
        print(f'Frequency loss {cfg["arm"]}, epoch{self.current_epoch+1}/{cfg["epochs"]}; '
              f'fixed lambda={self.frequency_coefficient:.6g}, scope={cfg["frequency_loss_scope"]}; '
              'all active backbone trainable; constant group LR.',flush=True)

    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        hp = checkpoint['hyper_parameters']
        if (hp.get('frequency_loss_version') != 1
                or hp.get('calibration_integrity') != self.hparams.calibration_integrity
                or hp.get('frequency_coefficient') != self.frequency_coefficient):
            raise RuntimeError('Loss arm/calibration differs from checkpoint')


def main():
    import train_experiment as shared
    default_parser = shared.build_parser
    keys = ('register','VARIANTS','source_digest','check_prepared','paths','StarEncoderExperiment','full_validation')
    previous = {k:getattr(base,k) for k in keys}
    base.register = register; base.VARIANTS = VARIANTS; base.source_digest = source_digest
    base.check_prepared = check_initialization; base.paths = paths
    base.StarEncoderExperiment = FrequencyLossExperiment; base.full_validation = full_validation
    try:
        with stable_dataset_defaults(default_parser):
            base.main()
    finally:
        for k,v in previous.items():setattr(base,k,v)


if __name__ == '__main__':
    main()
