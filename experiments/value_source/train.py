"""L1-only source ablation; constant group rates and deterministic epoch resume."""
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.structure_matching.train import StructureExperiment
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json
from .model import TARGET
from .runtime import register, VARIANTS, source_digest, training_data_digest


class ValueSourceExperiment(StructureExperiment):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.hparams.study_configuration
        self.save_hyperparameters(dict(value_source_version=1, loss='final_L1_only',
            lr_schedule='constant_peak', value_source=cfg['arm']))
        self.net.set_reference_progress(0., cfg['mix_strength'])

    def _record_optimizer_update(self, optimizer, args, kwargs):
        super()._record_optimizer_update(optimizer, args, kwargs)
        cfg = self.hparams.study_configuration
        self.net.set_reference_progress(min(1., self._optimizer_successful_steps / cfg['mix_updates']))

    def training_step(self, batch, batch_idx):
        _, degraded, clean = batch
        restored, diagnostics = self.net(degraded, return_aux=True)
        loss = F.l1_loss(restored.float(), clean.float())
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=len(clean))
        values = dict(train_l1=loss,
            train_local_reference_relative_change=loss.detach().new_zeros(()),
            train_local_correction_rms=loss.detach().new_zeros(()),
            train_local_value_scale=loss.detach().new_ones(()))
        if self.net.structure_arm != 'conv':
            values['train_local_self_probability'] = loss.detach().new_ones(())
        if diagnostics is not None:
            values['train_local_reference_relative_change'] = diagnostics['relative_change']
            values['train_local_correction_rms'] = diagnostics['correction_rms']
            values['train_local_value_scale'] = diagnostics['value_scale']
            if 'self_probability' in diagnostics:
                values['train_local_self_probability'] = diagnostics['self_probability']
        self.log_dict(values, on_step=False, on_epoch=True, batch_size=len(clean))
        return loss

    def on_train_epoch_start(self):
        self._configure_cart_trainability()
        self.trainer.train_dataloader.sampler.set_epoch(self.current_epoch)
        print(f'Value source={self.net.structure_arm}; epoch {self.current_epoch+1}; '
              'decoder+latent+frequency; L1 only; constant peak LR; '
              'scheduled local correction; original bands.', flush=True)

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self._intervention_rows = []
        self._audit_indices = set()
        loader = getattr(self.trainer, 'val_dataloaders', None)
        if loader is not None:
            dataset = loader.dataset
            for task in range(4):
                indices = [i for i, sample in enumerate(dataset.sample_ids) if sample['de_type'] == task]
                indices.sort(key=lambda i: hashlib.sha256(
                    f"value-source-20261029:{dataset.sample_ids[i]['clean_id']}".encode()).digest())
                self._audit_indices.update(indices[:self.hparams.study_configuration['audit_per_task']])

    def validation_step(self, batch, batch_idx):
        captured = {}
        def capture(module, args, output):
            captured['restored'] = (output[0] if isinstance(output, tuple) else output).detach()
        handle = self.net.register_forward_hook(capture)
        try:
            super().validation_step(batch, batch_idx)
        finally:
            handle.remove()
        if self.trainer.sanity_checking or (self.current_epoch+1) % 5 or batch_idx not in self._audit_indices:
            return
        metadata, degraded, clean = batch
        native = captured['restored'].float().clamp(0, 1)
        base = -10 * (native-clean.float()).square().mean().clamp_min(1e-12).log10()
        layer = self.net.get_submodule(TARGET)
        modes = ('bypass',) if self.net.structure_arm == 'conv' else ('bypass', 'uniform', 'shuffle')
        previous = layer.audit_mode
        try:
            for mode in modes:
                layer.audit_mode = mode
                changed = self.net(degraded).float().clamp(0, 1)
                score = -10 * (changed-clean.float()).square().mean().clamp_min(1e-12).log10()
                self._intervention_rows.append(dict(task=TASK_NAMES[int(metadata[1][0])],
                    image=str(metadata[0][0]), mode=mode, delta_psnr=float(score-base),
                    output_change_rms=float((changed-native).square().mean().sqrt())))
        finally:
            layer.audit_mode = previous

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        if self._intervention_rows:
            path = Path(self.hparams.study_configuration['report_directory'])
            groups = []
            for task in sorted({r['task'] for r in self._intervention_rows}):
                for mode in sorted({r['mode'] for r in self._intervention_rows}):
                    rows = [r for r in self._intervention_rows if r['task'] == task and r['mode'] == mode]
                    groups.append(dict(task=task, mode=mode, count=len(rows),
                        mean_delta_psnr=sum(r['delta_psnr'] for r in rows)/len(rows),
                        native_better_count=sum(r['delta_psnr'] < 0 for r in rows),
                        mean_output_change_rms=sum(r['output_change_rms'] for r in rows)/len(rows)))
            atomic_json(path/f'reference-interventions-{self.current_epoch+1:03d}.json',
                dict(epoch=self.current_epoch+1, comparisons=self._intervention_rows, summary=groups,
                    note='Fixed hash-random rain/noise validation samples; positive delta favours intervention. '
                         'Diagnostic only; never changes selection, LR or training length.'))
            print('Reference intervention summary:', json.dumps(groups), flush=True)

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint['hyper_parameters'].get('value_source_version') != 1:
            raise RuntimeError('Wrong value-source experiment version')
        cfg = self.hparams.study_configuration
        expected = min(1., self._optimizer_successful_steps/cfg['mix_updates'])
        state = checkpoint['state_dict']
        if abs(float(state['net.'+TARGET+'.mix_progress']) - expected) > 1e-6:
            raise RuntimeError('Local migration differs from saved optimizer counters')
        if abs(float(state['net.'+TARGET+'.max_mix']) - cfg['mix_strength']) > 1e-6:
            raise RuntimeError('Local correction strength changed')


def main():
    import train_experiment as shared
    from experiments.structure_matching import train as parent
    from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
    bindings = {key: getattr(parent, key) for key in
                ('register', 'VARIANTS', 'source_digest', 'training_data_digest', 'StructureExperiment')}
    shared_bindings = {key: getattr(shared, key) for key in
                       ('build_parser', 'AdaIRExperiment', 'AdaIRTrainDataset', 'CompactCheckpointResume')}
    old_trainer = shared.pl.Trainer
    parent.register = register
    parent.VARIANTS = VARIANTS
    parent.source_digest = source_digest
    parent.training_data_digest = training_data_digest
    parent.StructureExperiment = ValueSourceExperiment
    shared.CompactCheckpointResume = BalancedCheckpointResume
    try:
        parent.main()
    finally:
        for key, value in bindings.items():
            setattr(parent, key, value)
        for key, value in shared_bindings.items():
            setattr(shared, key, value)
        shared.pl.Trainer = old_trainer


if __name__ == '__main__':
    main()
