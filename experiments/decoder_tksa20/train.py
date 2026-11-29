"""Reuse the pinned five-task trainer without changing its source files."""
from experiments.multiscale_tksa import train as parent
from .runtime import VARIANTS,register,source_digest,training_data_digest


class CompleteDecoderExperiment(parent.MultiScaleExperiment):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.save_hyperparameters(dict(decoder_tksa20_version=1,
            attention_scope='all Decoder and Refinement blocks:6+6+4+4=20'))

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        print('Complete restoration path: Decoder6+6+4 and Refinement4 all use TKSA; '
              f'{len(self.net.added_targets)} new sparse layers plus the preserved trained TKSA.',flush=True)

    def on_load_checkpoint(self,checkpoint):
        if checkpoint['hyper_parameters'].get('decoder_tksa20_version')!=1:raise RuntimeError('Not a native20-layer training checkpoint')
        super().on_load_checkpoint(checkpoint)


def main():
    bindings=dict(VARIANTS=VARIANTS,register=register,source_digest=source_digest,
        training_data_digest=training_data_digest,MultiScaleExperiment=CompleteDecoderExperiment)
    previous={key:getattr(parent,key) for key in bindings}
    try:
        for key,value in bindings.items():setattr(parent,key,value)
        parent.main()
    finally:
        for key,value in previous.items():setattr(parent,key,value)


if __name__=='__main__':main()
