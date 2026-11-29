from experiments.star_encoder import train as base
from .runtime import register,VARIANTS,source_digest
from .prepare import check_prepared,paths


class ThreeScaleExperiment(base.StarEncoderExperiment):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.save_hyperparameters(dict(star_three_scale_version=1))

    def on_train_epoch_start(self):
        self._configure_cart_trainability(); self.selection_ready = False
        cfg = self.hparams.study_configuration
        self.trainer.train_dataloader.sampler.set_epoch(cfg['source_epoch']+self.current_epoch)
        print(f'Three-scale Star encoder epoch{self.current_epoch+1}; '
              f'{len(self.net.targets)} replacement blocks; all active backbone trainable; '
              'five tasks sigma25; final L1 only; constant LR.',flush=True)

    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint['hyper_parameters'].get('star_three_scale_version') != 1:
            raise RuntimeError('Three-scale checkpoint version changed')


def main():
    keys = ('register','VARIANTS','source_digest','check_prepared','paths','StarEncoderExperiment')
    old = {k:getattr(base,k) for k in keys}
    base.register = register; base.VARIANTS = VARIANTS; base.source_digest = source_digest
    base.check_prepared = check_prepared; base.paths = paths; base.StarEncoderExperiment = ThreeScaleExperiment
    try:
        base.main()
    finally:
        for k,v in old.items():
            setattr(base,k,v)


if __name__ == '__main__':
    main()
