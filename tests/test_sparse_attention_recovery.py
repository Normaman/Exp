import pytest
import torch

from experiments.sparse_attention import train as base
from experiments.sparse_attention_recovery import run, train
from test_sparse_attention_runner import experiment


def test_factor_warms_from_saved_rate_then_stays_at_peak():
    factor = lambda s: train.recovery_factor(s, 4608, 384, .2)
    assert factor(0) == factor(4608) == .2
    assert factor(4800) == pytest.approx(.6)
    assert factor(4992) == factor(100000) == 1.
    with pytest.raises(ValueError):
        train.recovery_factor(0, 0, 0, .2)


def source_payload():
    peaks = [5e-6, 5e-5, 2e-6]
    names = ['frequency_shared', 'new_modules', 'main_backbone']
    return dict(epoch=11, global_step=4608,
        hyper_parameters=dict(model_variant='cart_ablation_sparse_attention_tksa',
            lr_schedule='groupwise_step_warmup_cosine', updates_per_epoch=384,
            learning_rate=peaks[0], new_module_learning_rate=peaks[1],
            cart_backbone_learning_rate=peaks[2], max_epochs=15, study_fingerprint='old'),
        state_dict={'net.decoder_level1.2.attn.sparse_progress': torch.tensor(1.)},
        sparse_attention_optimizer_steps=dict(attempted=4608, successful=4608),
        optimizer_states=[dict(state={0: {'exp_avg': torch.tensor(3.), 'step': torch.tensor(4608.)}},
            param_groups=[dict(name=n, lr=p*.2, initial_lr=p) for n, p in zip(names, peaks)])],
        lr_schedulers=[dict(last_epoch=4608, base_lrs=peaks)],
        loops={'unchanged': 1}, callbacks={'old_path': 'keep old files'})


def test_transition_preserves_weights_moments_loops_and_original_metadata():
    source = source_payload()
    result = run.prepare_payload(source, source_path='original', source_sha='hash',
        extra_epochs=5, implementation_sha='implementation')
    assert result['hyper_parameters']['max_epochs'] == 17
    assert result['hyper_parameters']['lr_schedule'] == train.SCHEDULE
    assert source['hyper_parameters']['max_epochs'] == 15
    assert source['callbacks'] == {'old_path': 'keep old files'}
    for key in ('state_dict', 'optimizer_states', 'lr_schedulers', 'loops'):
        assert result[key] is source[key]
    assert result['callbacks'] == {}
    assert result['hyper_parameters']['lr_recovery']['start_step'] == 4608


@pytest.mark.parametrize('kind', ['partial', 'skipped', 'sparse', 'scheduler', 'moments'])
def test_transition_rejects_invalid_sources(kind):
    payload = source_payload()
    if kind == 'partial': payload['global_step'] -= 1
    if kind == 'skipped': payload['sparse_attention_optimizer_steps']['successful'] -= 1
    if kind == 'sparse': payload['state_dict']['net.decoder_level1.2.attn.sparse_progress'].fill_(.5)
    if kind == 'scheduler': payload['lr_schedulers'][0]['last_epoch'] -= 1
    if kind == 'moments': payload['optimizer_states'][0]['state'] = {}
    with pytest.raises(ValueError):
        run.prepare_payload(payload, source_path='x', source_sha='x', extra_epochs=5, implementation_sha='x')


def test_command_keeps_original_recipe_and_uses_native_resume():
    payload = source_payload()
    payload['hyper_parameters'].update(sampling_strategy='original_profile', training_precision='bf16-mixed',
        reference_backbone='/tmp/official.ckpt', warmup_updates=384, sparse_warmup_updates=384,
        lr_start_factor=.1, lr_min_factor=.1, source_sha256='s', training_data_sha256='d', official_sha256='o')
    prepared = run.prepare_payload(payload, source_path='x', source_sha='x', extra_epochs=5, implementation_sha='x')
    argv = run.command(prepared, '/tmp/transition.ckpt', 'new-stage')
    assert argv[2] == 'experiments.sparse_attention_recovery.train'
    for flag, value in {'--epochs':'17', '--batch-size':'2', '--accumulate-grad-batches':'4',
                        '--samples-per-epoch':'3072', '--patch-size':'192', '--seed':'20261013',
                        '--resume':'/tmp/transition.ckpt', '--cart-backbone-scope':'decoder_latent',
                        '--precision':'bf16-mixed', '--sampling-strategy':'original_profile'}.items():
        assert argv[argv.index(flag)+1] == value
    assert '--init-backbone' not in argv


def test_real_lightning_resume_keeps_adam_steps_and_uses_new_schedule(tmp_path, monkeypatch):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint, Callback
    from torch.utils.data import DataLoader, TensorDataset

    images = torch.rand(4, 3, 16, 16)
    loader = DataLoader(TensorDataset(torch.zeros(4), images, images*.9), batch_size=1)

    def model():
        return experiment(monkeypatch, max_epochs=4, updates_per_epoch=2,
            warmup_updates=1, sparse_warmup_updates=2, training_precision='32-true')

    observed = []

    class Capture(Callback):
        def on_train_start(self, trainer, module):
            observed.append((trainer.global_step,
                [float(s['step']) for s in trainer.optimizers[0].state.values()],
                [g['lr'] for g in trainer.optimizers[0].param_groups]))

    def trainer(epochs, folder):
        return pl.Trainer(max_epochs=epochs, accelerator='cpu', devices=1, precision='32-true',
            accumulate_grad_batches=2, logger=False, num_sanity_val_steps=0,
            enable_model_summary=False, enable_progress_bar=False,
            callbacks=[Capture(), ModelCheckpoint(dirpath=folder, filename='last',
                monitor=None, save_on_train_epoch_end=True, enable_version_counter=False)])

    first = trainer(1, tmp_path/'first')
    first.fit(model(), train_dataloaders=loader)
    cp = torch.load(tmp_path/'first/last.ckpt', weights_only=False)
    original_steps = [float(s['step']) for s in cp['optimizer_states'][0]['state'].values()]
    groups = cp['optimizer_states'][0]['param_groups']
    meta = dict(start_step=2, warmup_updates=2,
        start_factors={g['name']:g['lr']/g['initial_lr'] for g in groups})
    cp['hyper_parameters'].update(lr_recovery=meta, lr_schedule=train.SCHEDULE)
    cp['callbacks'] = {}
    transfer = tmp_path/'transition.ckpt'
    torch.save(cp, transfer)
    monkeypatch.setattr(base, 'SparseAttentionExperiment',
        lambda *a, **kw: train.RecoveryExperiment(*a, recovery=meta, **kw))
    second = trainer(2, tmp_path/'second')
    resumed = model()
    second.fit(resumed, train_dataloaders=loader, ckpt_path=transfer, weights_only=False)
    assert observed[-1][0] == 2
    assert observed[-1][1] == original_steps
    assert observed[-1][2] == [g['lr'] for g in groups]
    peaks = [g['initial_lr'] for g in groups]
    assert [g['lr'] for g in second.optimizers[0].param_groups] == pytest.approx(peaks)
    assert resumed.net.get_sparse_progress() == 1.
    third = trainer(3, tmp_path/'third')
    third.fit(model(), train_dataloaders=loader, ckpt_path=tmp_path/'second/last.ckpt', weights_only=False)
    assert observed[-1][0] == 4
    assert observed[-1][2] == pytest.approx(peaks)
    assert [g['lr'] for g in third.optimizers[0].param_groups] == pytest.approx(peaks)
    assert third.global_step == 6
