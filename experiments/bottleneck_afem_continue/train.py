"""Higher-LR continuation, restoring native AdamW and cumulative epoch loops."""
import argparse
import json
from pathlib import Path

import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

from evaluate_experiment import clean_state_dict
from experiments.bottleneck_afem.train import (Experiment as ParentExperiment, FullImageBest,
    fp32_evaluation, tensor_metrics, full_validation, region_errors, Official)
from experiments.multiscale_tksa.data import FiveTaskDataset, TASK_IDS
from experiments.reference_recovery_fast.callbacks import BalancedCheckpointResume
from experiments.training_reports import window_report, render
from train_experiment import make_latest_checkpoint
from utils.dataset_utils import TASK_NAMES
from utils.evaluation_progress import atomic_json
from .runtime import ROOT, VERSION, hparams, rates, validate_configuration, native_checkpoint, data_args, load_payload


class Experiment(ParentExperiment):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.save_hyperparameters(hparams(cfg))

    def phase_epoch(self):
        return self.current_epoch+1-self.cfg['continuation_start_epoch']

    def full_due(self):
        return self.phase_epoch() % self.cfg['full_validation_every'] == 0 or self.current_epoch+1 == self.cfg['epochs']

    def _full_validation(self):
        if self._official is None:
            reference = Official(configuration='original').eval().requires_grad_(False).to(self.device)
            reference.load_state_dict(clean_state_dict(load_payload(self.cfg['official_checkpoint'])))
            object.__setattr__(self, '_official', reference)
        return full_validation(self.net, self._official, self.cfg)

    def on_train_start(self):
        actual = {g['name']:g['lr'] for g in self.trainer.optimizers[0].param_groups}
        if actual != rates(self.cfg):
            raise RuntimeError(f'Native optimizer restored wrong LR: {actual}')
        # Must run AFTER native checkpoint weights/optimizer state restoration.
        root = Path(self.cfg['report_directory'])
        initial = root/'continuation_initial_full_validation.json'
        if self.global_step == self.cfg['continuation_start_step'] and not initial.exists():
            full = self._full_validation()
            full.update(epoch=self.cfg['continuation_start_epoch'], continuation_epoch=0,
                        note='Unchanged parent weights before any higher-LR update; NOT a new trained best')
            atomic_json(initial, full)
        print('Verified restored AdamW rates: '+json.dumps(actual)+'; moments and counters preserved.', flush=True)

    def on_train_epoch_start(self):
        self.selection_ready = False
        self.trainer.train_dataloader.sampler.set_epoch(self.cfg['source_epoch']+self.current_epoch)
        print(f'Bottleneck RFEM+AFEM high-LR: cumulative epoch {self.current_epoch+1}/{self.cfg["epochs"]}, '
              f'additional epoch {self.phase_epoch()}/{self.cfg["additional_epochs"]}; '
              f'1536 microbatches / 384 updates; rates={rates(self.cfg)}; '
              'same five-task reduced data, all active weights unfrozen, L1 only, no fitting.', flush=True)

    def validation_step(self, batch, batch_idx):
        meta, image, target = batch
        task = int(meta[1][0])
        with fp32_evaluation(self.net):
            prediction = self.net(image.float()).float().clamp(0, 1)
            psnr, ssim = tensor_metrics(prediction, target)
            self.rows.append(dict(task=task, psnr=psnr, ssim=ssim))
            if task in (1, 3):
                for name, (total, count) in region_errors(prediction, target.float(), image.float(), task).items():
                    pair = self.regions.setdefault(TASK_NAMES[task]+'_'+name, [0., 0])
                    pair[0] += total; pair[1] += count
            if not self.full_due() or batch_idx not in self.audit_indices:
                return
            captured = {}
            def capture(module, inputs):
                captured['latent'] = inputs[0].detach()
            enhancer = self.net.bottleneck_enhancer
            handle = enhancer.register_forward_pre_hook(capture)
            try:
                for mode in ('bypass_all', 'bypass_rfem', 'bypass_afem', 'flat_groups', 'shuffle_gains'):
                    self.net.set_bottleneck_audit_mode(mode)
                    changed = self.net(image.float()).float().clamp(0, 1)
                    score, _ = tensor_metrics(changed, target)
                    self.interventions.append(dict(task=TASK_NAMES[task], image=str(meta[0][0]), mode=mode,
                        delta_psnr=score-psnr, output_change_rms=float((changed-prediction).square().mean().sqrt())))
            finally:
                self.net.set_bottleneck_audit_mode('native'); handle.remove()
            latent = captured['latent']; expanded = enhancer.rfem(latent)
            self.interventions.append(dict(task=TASK_NAMES[task], image=str(meta[0][0]), mode='module_statistics',
                rfem_update_rms=float((expanded-latent).square().mean().sqrt()), **enhancer.afem.diagnostics(expanded)))

    def on_validation_epoch_end(self):
        root = Path(self.cfg['report_directory']); epoch = self.current_epoch+1
        metrics = {}
        for task in TASK_IDS:
            rows = [r for r in self.rows if r['task'] == task]
            if not rows:
                raise RuntimeError('Missing validation task')
            metrics[TASK_NAMES[task]] = dict(psnr=sum(r['psnr'] for r in rows)/len(rows),
                                           ssim=sum(r['ssim'] for r in rows)/len(rows), count=len(rows))
        if self.initial_crop is None:
            raise RuntimeError('Missing original source crop baseline in native checkpoint')
        deltas = {t:r['psnr']-self.initial_crop[t]['psnr'] for t,r in metrics.items()}
        deltas['denoise'] = deltas['denoise_25']
        parent = self.cfg['continuation_initial_crop']
        vs_parent = {t:r['psnr']-parent[t]['psnr'] for t,r in metrics.items()}
        atomic_json(root/f'validation-{epoch:03d}.json', dict(epoch=epoch, continuation_epoch=self.phase_epoch(),
            metrics=metrics, deltas=deltas, delta_vs_parent=vs_parent,
            diagnostics={k:v[0]/v[1] for k,v in self.regions.items()},
            protocol='Same fixed192 holdout: deltas vs ORIGINAL Star25, delta_vs_parent vs epoch16; NOT test'))
        self.log_dict({f'val_psnr_{t}':r['psnr'] for t,r in metrics.items()}, on_epoch=True)
        self.log_dict({f'val_ssim_{t}':r['ssim'] for t,r in metrics.items()}, on_epoch=True)
        print('Crop validation: '+json.dumps(metrics)+'; delta_vs_parent='+json.dumps(vs_parent), flush=True)
        if self.full_due():
            full = self._full_validation()
            full.update(epoch=epoch, continuation_epoch=self.phase_epoch())
            initial = json.loads((root/'continuation_initial_full_validation.json').read_text())
            full['delta_vs_continuation_start'] = {t:r['psnr']-initial['metrics']['current'][t]['psnr']
                                                  for t,r in full['metrics']['current'].items()}
            atomic_json(root/f'full-validation-{epoch:03d}.json', full)
            self.log('val_score', full['score'], on_epoch=True)
            self.selection_ready = True
            print('Full-image validation: '+json.dumps(dict(score=full['score'],
                delta_vs_source=full['delta_vs_source'], delta_vs_continuation_start=full['delta_vs_continuation_start'])), flush=True)
        self.validated_epoch = epoch
        if self.phase_epoch() % 5 == 0:
            history = {int(p.stem.split('-')[-1])-self.cfg['continuation_start_epoch']:
                       json.loads(p.read_text())['deltas'] for p in root.glob('validation-*.json')}
            event = window_report(history, self.phase_epoch(), start=1)
            if event:
                event.update(cumulative_epoch=epoch,
                             note='高LR阶段五轮窗口；固定裁块相对原Star25，不是测试集。只汇报，不自动停训或降LR。')
                atomic_json(root/f'window-{epoch:03d}.json', event)
                message = f'累计第{epoch}轮，高LR阶段第{self.phase_epoch()}轮。'+render(event)
                print(message, flush=True)
                with (root/'reports.log').open('a') as handle:
                    handle.write(message)
            atomic_json(root/f'interventions-{epoch:03d}.json', dict(records=self.interventions,
                note='Small-sample inference sensitivity only, not proof of semantic/causal module contribution'))

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint['lr_transition'] = dict(source_sha256=self.cfg['parent_checkpoint_sha256'],
            start_epoch=self.cfg['continuation_start_epoch'], start_step=self.cfg['continuation_start_step'],
            previous_rates=self.cfg['parent_learning_rates'], new_rates=rates(self.cfg), moments_preserved=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-config', type=Path, required=True)
    parser.add_argument('--resume', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.study_config.read_text()); validate_configuration(cfg)
    _, epoch = native_checkpoint(args.resume, cfg)
    if not torch.cuda.is_available():
        raise RuntimeError('Offline formal training requires CUDA')
    if cfg['precision'] == 'bf16-mixed' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('GPU does not support this unchanged BF16 recipe')
    pl.seed_everything(cfg['seed'], workers=True)
    torch.set_num_threads(2); torch.set_float32_matmul_precision('high')
    module = Experiment(cfg)
    dataset = FiveTaskDataset(data_args(cfg, 'train', epoch))
    validation = FiveTaskDataset(data_args(cfg, 'validation'))
    def loader(data, training):
        return DataLoader(data, batch_size=cfg['batch_size'] if training else 1,
            sampler=data.sampler if training else None, shuffle=False, drop_last=training,
            num_workers=cfg['num_workers'], persistent_workers=cfg['num_workers'] > 0, pin_memory=True,
            generator=torch.Generator().manual_seed(cfg['seed']+(0 if training else 1)))
    directory = ROOT/'experiment_checkpoints'/cfg['run_name']
    best = FullImageBest(dirpath=directory, filename='best-balanced-{epoch:03d}-{val_score:.4f}',
        monitor='val_score', mode='max', save_top_k=1, save_on_train_epoch_end=False, auto_insert_metric_name=False)
    trainer = pl.Trainer(accelerator='gpu', devices=1, max_epochs=cfg['epochs'], precision=cfg['precision'],
        accumulate_grad_batches=cfg['accumulate_grad_batches'],
        callbacks=[BalancedCheckpointResume(best), best, make_latest_checkpoint(directory)],
        logger=CSVLogger(ROOT/'experiment_logs', name=cfg['run_name']), deterministic='warn',
        num_sanity_val_steps=0, log_every_n_steps=50, enable_model_summary=False)
    trainer.fit(module, train_dataloaders=loader(dataset, True), val_dataloaders=loader(validation, False),
                ckpt_path=args.resume, weights_only=False)


if __name__ == '__main__':
    main()
