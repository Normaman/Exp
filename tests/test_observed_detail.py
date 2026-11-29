"""CPU synthetic tests only: no real-data formal training is launched."""
import copy
import json
from pathlib import Path
import sys
import pytest
import torch
from torch.nn import functional as F

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.observed_detail.model import AdaIR, ARMS, PREFIX
from experiments.observed_detail.operators import DetailReconstruction, haar_analysis, haar_synthesis

KW = dict(dim=8, num_blocks=[3, 2, 2, 1], num_refinement_blocks=1, heads=[1, 2, 4, 8])


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads(); torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def make(arm='anchored', source=None):
    torch.manual_seed(17)
    source = Source(configuration='bottleneck_afem_rfem_afem', **KW) if source is None else source
    return AdaIR(configuration=PREFIX+arm, source_state=source.state_dict(), width=8, **KW)


@pytest.mark.parametrize('shape', [(1, 3, 32, 48), (2, 3, 16, 24)])
def test_invertible_wavelet_and_zero_low_correction(shape):
    x = torch.rand(*shape, requires_grad=True)
    low, detail = haar_analysis(x)
    torch.testing.assert_close(haar_synthesis(low, detail), x, rtol=1e-6, atol=1e-7)
    correction = haar_synthesis(torch.zeros_like(low), torch.randn_like(detail))
    torch.testing.assert_close(F.avg_pool2d(correction, 2), torch.zeros_like(low), atol=2e-7, rtol=0)
    haar_synthesis(low, detail).square().mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    with pytest.raises(ValueError): haar_analysis(x[..., :-1])


def test_source_exact_equality_all_native_weights_preserved_and_wrong_arm_rejected():
    torch.manual_seed(4)
    source = Source(configuration='bottleneck_afem_rfem_afem', **KW).eval()
    state = copy.deepcopy(source.state_dict()); x = torch.rand(1, 3, 32, 48)
    models = []
    with torch.inference_mode():
        expected = source(x)
        for arm in ARMS:
            net = make(arm, source).eval(); models.append(net)
            torch.testing.assert_close(net(x), expected, atol=0, rtol=0)
            for name, value in state.items(): torch.testing.assert_close(net.state_dict()[name], value, atol=0, rtol=0)
            assert all(p.requires_grad for n,p in net.named_parameters() if not net.is_permanently_frozen_parameter(n))
    assert sum(p.numel() for p in models[0].parameters()) == sum(p.numel() for p in models[1].parameters())
    for name in models[0].state_dict():
        if name != '_observed_detail_arm': assert torch.equal(models[0].state_dict()[name], models[1].state_dict()[name])
    with pytest.raises(RuntimeError, match='arm/version'): models[1].load_state_dict(models[0].state_dict())
    missing = dict(state); missing.pop(next(iter(missing)))
    with pytest.raises(RuntimeError, match='complete'): models[1].load_source(missing)


@pytest.mark.parametrize('arm', ARMS)
def test_real_gradients_and_active_interventions_after_nonzero_head(arm):
    net = make(arm)
    with torch.no_grad(): net.detail_reconstruction.readout.weight.normal_(std=.03)
    net.detail_reconstruction.collect_diagnostics = True
    x = torch.rand(1, 3, 32, 48)
    actual = net(x); actual.square().mean().backward()
    for name, parameter in net.named_parameters():
        if net.is_detail_parameter(name):
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    assert net.detail_reconstruction.last_diagnostics['rgb_correction_rms'] > 0
    saved = copy.deepcopy(net.state_dict()); loaded = make(arm); loaded.load_state_dict(saved)
    with torch.inference_mode():
        torch.testing.assert_close(loaded(x), actual, atol=0, rtol=0)
        for mode in ('bypass', 'no_anchor', 'no_regeneration', 'mean_transfer', 'shuffle_transfer'):
            net.set_detail_audit(mode)
            assert (net(x)-actual).square().mean() > 0, mode
        net.set_detail_audit('native')


def test_observed_detail_is_actual_value_not_just_a_condition_and_regeneration_is_independent():
    op = DetailReconstruction(4, 8, 'anchored', 8).eval()
    with torch.no_grad(): op.readout.bias[:9].fill_(.5)
    x = torch.rand(1, 3, 16, 24); y = torch.zeros_like(x)
    e, d = torch.zeros(1, 4, 16, 24), torch.zeros(1, 8, 16, 24)
    actual = op(x, y, e, d)
    _, dx = haar_analysis(x)
    expected = haar_synthesis(torch.zeros(1, 3, 8, 12), torch.tanh(torch.tensor(.5))*dx)
    torch.testing.assert_close(actual, expected)
    op.audit_mode = 'no_anchor'; assert op(x, y, e, d).count_nonzero() == 0
    # Independent generation can create a detail update even if x==current;
    # the operation is not restricted to a blend of existing image candidates.
    with torch.no_grad(): op.readout.bias[9:].fill_(.5)
    op.audit_mode = 'native'
    assert (op(x, x, e, d)-x).square().mean() > 0


def test_zero_head_gets_gradients_at_first_step_and_cpu_bf16_is_finite():
    net = make()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out = net(torch.rand(1, 3, 32, 32))
    out.square().mean().backward()
    assert torch.isfinite(out).all()
    assert net.detail_reconstruction.readout.weight.grad.abs().sum() > 0


def test_optimizer_exact_coverage_and_configuration_checkpoint_guards(monkeypatch, tmp_path):
    from experiments.observed_detail.train import optimizer_groups
    from experiments.observed_detail import runtime, run
    net = make(); args = run.parser().parse_args(['--tag', 'test', '--epochs', '20'])
    monkeypatch.setattr(runtime, 'ROOT', tmp_path)
    monkeypatch.setattr(runtime, 'source_digest', lambda:'code')
    monkeypatch.setattr(runtime, 'training_data_digest', lambda:'data')
    cfg = runtime.configuration(args, 'anchored', (dict(seed=31, source_epoch=100, official_checkpoint='official', official_sha256='sha'), 26, 'source'))
    runtime.check(cfg, training=False)
    groups = optimizer_groups(net, cfg); parameters = [id(p) for g in groups for p in g['params']]
    assert len(parameters) == len(set(parameters))
    assert set(parameters) == {id(p) for p in net.parameters() if p.requires_grad}
    assert {g['name'] for g in groups} == {'main_backbone', 'frequency_shared', 'existing_adapters', 'detail_reconstruction'}
    bad = dict(cfg, epochs=21)
    with pytest.raises(RuntimeError): runtime.check(bad, training=False)
    payload = dict(hyper_parameters=runtime.hparams(cfg), epoch=0, global_step=384, successful_updates=384,
                   validated_epoch=1, state_dict=net.state_dict())
    monkeypatch.setattr(runtime, 'load_payload', lambda p:payload)
    assert runtime.native_checkpoint('fake', cfg)[1] == 1
    payload['validated_epoch'] = 0
    with pytest.raises(RuntimeError): runtime.native_checkpoint('fake', cfg)
    path = tmp_path/'configuration.json'; runtime.save_configuration(path, cfg)
    with pytest.raises(RuntimeError): runtime.save_configuration(path, bad)


def test_dry_run_is_read_only(monkeypatch, tmp_path):
    from experiments.observed_detail import run
    monkeypatch.setattr(sys, 'argv', ['run', '--dry-run'])
    monkeypatch.setattr(run, 'configurations', lambda args:[dict(arm='anchored', report_directory=str(tmp_path/'absent'),
        epochs=20, patch_size=192, samples_per_epoch=3072, batch_size=2, accumulate_grad_batches=4,
        backbone_lr=5e-6, lr=1e-5, new_module_lr=5e-5, detail_lr=1e-4)])
    monkeypatch.setattr(run.subprocess, 'run', lambda *a,**k:pytest.fail('Dry run launched training'))
    run.main(); assert not (tmp_path/'absent').exists()


def test_synthetic_cpu_training_validation_and_native_optimizer_resume(monkeypatch, tmp_path):
    import lightning.pytorch as pl
    from torch.utils.data import Dataset, DataLoader, SequentialSampler
    from experiments.observed_detail import train, runtime
    import experiments.adair_skip_matching.train as bookkeeping
    from utils.dataset_utils import TASK_NAMES
    cfg = dict(arm='anchored', model_variant='cart_ablation_observed_detail_anchored', width=8,
        backbone_lr=5e-6, lr=1e-5, new_module_lr=5e-5, detail_lr=1e-4,
        source_epoch=50, source_afem_epoch=26, epochs=2, samples_per_epoch=5, batch_size=1,
        accumulate_grad_batches=1, full_validation_every=1, audit_per_task=1,
        report_directory=str(tmp_path/'reports'), official_checkpoint='fake-official')
    class FakeData(Dataset):
        def __init__(self):
            self.sample_ids = [dict(de_type=t, clean_id=str(t)) for t in (1,3,4,5,6)]
            generator = torch.Generator().manual_seed(3)
            self.x = torch.rand(5,3,32,32,generator=generator)
        def __len__(self): return 5
        def __getitem__(self, i): return ((str(i), self.sample_ids[i]['de_type']), self.x[i], self.x[i]*.9)
    class EpochSampler(SequentialSampler):
        def __init__(self, data): super().__init__(data); self.epochs=[]; self.used=[]
        def set_epoch(self, epoch): self.epochs.append(epoch)
        def __iter__(self): self.used.append(self.epochs[-1]); return super().__iter__()
    data = FakeData(); sampler = EpochSampler(data)
    training = DataLoader(data, batch_size=1, sampler=train.SourceAlignedSampler(sampler, cfg['source_epoch']))
    validation = DataLoader(data, batch_size=1)
    original = train.AdaIR
    monkeypatch.setattr(train, 'AdaIR', lambda **kwargs: original(**kwargs, **KW))
    reference = torch.nn.Conv2d(3,3,1)
    monkeypatch.setattr(bookkeeping, 'Official', lambda **kwargs: copy.deepcopy(reference))
    monkeypatch.setattr(bookkeeping, 'load_payload', lambda path:reference.state_dict())
    def full(*args):
        deltas = {TASK_NAMES[t]:0.01 for t in (1,3,4,5,6)}
        return dict(score=.01, delta_vs_source=deltas, metrics={}, deltas=deltas)
    monkeypatch.setattr(bookkeeping, 'full_validation', full)
    torch.manual_seed(8)
    module = train.Experiment(cfg, source_state=Source(configuration='bottleneck_afem_rfem_afem', **KW).state_dict())
    checkpoint = tmp_path/'checkpoints/last.ckpt'
    def trainer(epochs, sanity):
        return pl.Trainer(accelerator='cpu', devices=1, max_epochs=epochs, logger=False,
            callbacks=[train.make_latest_checkpoint(checkpoint.parent)],
            enable_progress_bar=False, enable_model_summary=False,
            num_sanity_val_steps=sanity, log_every_n_steps=1)
    first = trainer(1,-1); first.fit(module, training, validation)
    payload, epoch = runtime.native_checkpoint(checkpoint, cfg)
    assert epoch == 1 and payload['successful_updates'] == 5 and module.initial_crop is not None
    assert payload['optimizer_states'][0]['state']
    resumed = train.Experiment(cfg); second = trainer(2,0)
    second.fit(resumed, training, validation, ckpt_path=checkpoint)
    assert resumed.successful_updates == 10 and resumed.validated_epoch == 2
    # Lightning's set_epoch(0/1) is aligned BEFORE sampler consumption.
    assert sampler.used == [50,51]
    assert (tmp_path/'reports/full-validation-002.json').is_file()


def test_framework_prefetch_and_resume_logical_epochs_are_aligned_before_hook():
    from experiments.observed_detail.train import SourceAlignedSampler
    from experiments.official_msfn.data import EpochWeightedSampler
    wrapped = SourceAlignedSampler(EpochWeightedSampler([1,2,3], 12, 17), 80, 3)
    assert all(k[2] == 83 for k in wrapped)
    # Framework may create the iterator before on_train_epoch_start.
    wrapped.set_epoch(0); first = list(wrapped)
    wrapped.set_epoch(1); second = list(wrapped)
    assert all(k[2] == 80 for k in first) and all(k[2] == 81 for k in second)
    rebuilt = SourceAlignedSampler(EpochWeightedSampler([1,2,3], 12, 17), 80, 1)
    assert list(rebuilt) == second and len(rebuilt) == 12
