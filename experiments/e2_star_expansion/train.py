"""Offline entrypoint; same optimizer/data/metrics, new E2 scope only."""
from experiments.star_encoder import train as base
from experiments.context_spatial.train import ContextSpatialExperiment
from experiments.star_encoder_startup_fix import stable_dataset_defaults
from .runtime import register, VARIANTS, source_digest
from .prepare import check_prepared, paths
from .validation import full_validation


class ExpansionExperiment(base.StarEncoderExperiment):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.save_hyperparameters(dict(e2_expansion_version=1))

    def on_train_epoch_start(self):
        self._configure_cart_trainability(); self.selection_ready = False
        cfg = self.hparams.study_configuration
        self.trainer.train_dataloader.sampler.set_epoch(cfg['source_epoch']+self.current_epoch)
        print(f'E2 expansion {self.net.expansion_arm}, epoch {self.current_epoch+1}; '
              'all active backbone trainable; sigma25 five-task uniform; L1; constant group LRs.',flush=True)

    def on_before_optimizer_step(self, optimizer):
        # The parent audit assumes every target contains StarAttention. DFFN-only
        # extension blocks deliberately retain their original MDTA instead.
        ContextSpatialExperiment.on_before_optimizer_step(self,optimizer)
        for name,p in self.net.named_parameters():
            if name.endswith('filter.delta') and p.grad is not None:
                self.log('gradient_'+name.replace('.','_'),p.grad.detach().float().norm(),on_step=True,on_epoch=False)

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint['hyper_parameters'].get('e2_expansion_version') != 1:
            raise RuntimeError('Expansion checkpoint version changed')


def main():
    import train_experiment as shared
    replacements = dict(register=register,VARIANTS=VARIANTS,source_digest=source_digest,
        check_prepared=check_prepared,paths=paths,StarEncoderExperiment=ExpansionExperiment,
        full_validation=full_validation)
    previous = {key:getattr(base,key) for key in replacements}
    try:
        for key,value in replacements.items():
            setattr(base,key,value)
        with stable_dataset_defaults(shared.build_parser):
            base.main()
    finally:
        for key,value in previous.items():
            setattr(base,key,value)


if __name__ == '__main__':
    main()
