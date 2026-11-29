from experiments.star_encoder import train as base
from .runtime import register,VARIANTS,source_digest
from .prepare import check_prepared,paths


class TransferExperiment(base.StarEncoderExperiment):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.save_hyperparameters(dict(star_transfer_version=1))

    def on_train_epoch_start(self):
        self._configure_cart_trainability(); self.selection_ready = False
        cfg = self.hparams.study_configuration
        self.trainer.train_dataloader.sampler.set_epoch(cfg['source_epoch']+self.current_epoch)
        print(f'Star transfer {self.net.transfer_arm}, epoch{self.current_epoch+1}; '
              f'{len(self.net.targets)} pure replacement blocks; all active backbone trainable; L1 only; constant LR.',flush=True)

    def on_load_checkpoint(self,checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint['hyper_parameters'].get('star_transfer_version') != 1:
            raise RuntimeError('Transfer training version differs')


def main():
    keys = ('register','VARIANTS','source_digest','check_prepared','paths','StarEncoderExperiment')
    old = {k:getattr(base,k) for k in keys}
    base.register = register; base.VARIANTS = VARIANTS; base.source_digest = source_digest
    base.check_prepared = check_prepared; base.paths = paths; base.StarEncoderExperiment = TransferExperiment
    try: base.main()
    finally:
        for key,value in old.items(): setattr(base,key,value)


if __name__ == '__main__':
    main()
