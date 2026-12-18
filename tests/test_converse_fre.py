import copy
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from net.model_original import FreRefine
from experiments.converse_fre.operators import (
    ARMS, AUDITS, JointInverseRecovery, kernel_spectrum, fuse_observations, LAMBDA_FLOOR,
)
from experiments.converse_fre.model import AdaIR, MARKERS, is_core, is_solver, optimizer_groups
from experiments.converse_fre.prepare import signature
from experiments.bottleneck_afem.model import AdaIR as Source


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def circular_convolve(x, kernel):
    # Independent spatial implementation, including repeated offsets on tiny grids.
    kh, kw = kernel.shape[-2:]
    out = torch.zeros_like(x)
    for y in range(kh):
        for z in range(kw):
            out = out + kernel[None, :, y, z, None, None] * x.roll(
                (y - kh // 2, z - kw // 2), (-2, -1))
    return out


@pytest.mark.parametrize('size', [(7, 9), (2, 3), (1, 1)])
def test_otf_matches_independent_circular_convolution(size):
    x = torch.randn(2, 3, *size, dtype=torch.double)
    k = torch.randn(3, 5, 5, dtype=torch.double)
    spectral = torch.fft.irfft2(torch.fft.rfft2(x) * kernel_spectrum(k, size)[None], s=size)
    assert torch.allclose(spectral, circular_convolve(x, k), atol=2e-13, rtol=2e-13)


@pytest.mark.parametrize('size', [(5, 7), (2, 1)])
def test_inverse_satisfies_two_observation_normal_equations(size):
    low, high, prior = [torch.randn(1, 2, *size, dtype=torch.double) for _ in range(3)]
    kl, kh = [torch.randn(2, 3, 3, dtype=torch.double) * .2 for _ in range(2)]
    lam = torch.rand(1, 2, 1, 1, dtype=torch.double) + .1
    output, _, _ = fuse_observations(low, high, prior, kl, kh, lam)
    candidate = output.detach().requires_grad_(True)
    objective = ((circular_convolve(candidate, kl) - low).square() +
                 (circular_convolve(candidate, kh) - high).square() +
                 lam * (candidate - prior).square()).sum()
    gradient, = torch.autograd.grad(objective, candidate)
    assert gradient.abs().max() < 2e-12
    # A nearby non-optimal solution must have a larger quadratic objective.
    perturbed = candidate.detach() + .02 * torch.randn_like(candidate)
    other = ((circular_convolve(perturbed, kl) - low).square() +
             (circular_convolve(perturbed, kh) - high).square() +
             lam * (perturbed - prior).square()).sum()
    assert other > objective.detach()


def test_consistent_evidence_and_prior_recover_exact_signal():
    clean = torch.randn(2, 3, 7, 9, dtype=torch.double)
    kl, kh = [torch.randn(3, 5, 5, dtype=torch.double) * .1 for _ in range(2)]
    low, high = circular_convolve(clean, kl), circular_convolve(clean, kh)
    lam = torch.full((1, 3, 1, 1), .7, dtype=torch.double)
    recovered, _, _ = fuse_observations(low, high, clean, kl, kh, lam)
    assert torch.allclose(recovered, clean, atol=2e-14, rtol=2e-14)


def test_solver_gradients_reach_both_evidence_kernels_prior_and_lambda():
    values = [torch.randn(1, 2, 3, 5, dtype=torch.double, requires_grad=True) for _ in range(3)]
    kernels = [torch.randn(2, 3, 3, dtype=torch.double, requires_grad=True) for _ in range(2)]
    lam = torch.full((1, 2, 1, 1), .8, dtype=torch.double, requires_grad=True)
    out, _, _ = fuse_observations(*values, *kernels, lam)
    out.square().mean().backward()
    for p in (*values, *kernels, lam):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('shape', [(2, 16, 9, 13), (1, 16, 1, 1)])
def test_core_forward_backward_and_positive_regularization(arm, shape):
    core = JointInverseRecovery(FreRefine(16), arm)
    values = [torch.randn(shape) for _ in range(3)]
    output = core(*values)
    assert output.shape == values[0].shape and torch.isfinite(output).all()
    output.square().mean().backward()
    for name, p in core.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for p in (core.kernel_low, core.kernel_high, core.log_regularization,
              core.low_stem.project_in.weight, core.high_stem.project_in.weight,
              core.prior_stem.project_in.weight, core.project_out.weight):
        assert p.grad.norm() > 0
    with torch.no_grad():
        core.log_regularization.fill_(-1000)
    assert core.regularization().min() >= LAMBDA_FLOOR


@pytest.mark.parametrize('amp', [False, True])
def test_paired_kernels_identity_function_and_batch_independence(amp):
    direct = JointInverseRecovery(FreRefine(16), 'direct')
    inverse = copy.deepcopy(direct)
    inverse.arm = 'inverse'
    values = [torch.randn(2, 16, 9, 13) for _ in range(3)]
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        a, b = direct(*values), inverse(*values)
        separate = torch.cat([inverse(*(x[i:i + 1] for x in values)) for i in range(2)])
    tolerance = .004 if amp else 3e-6
    assert torch.allclose(a, b, atol=tolerance, rtol=tolerance)
    assert torch.allclose(b, separate, atol=tolerance, rtol=tolerance)
    b.float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in inverse.parameters())


def test_interventions_are_reversible_and_have_effect():
    core = JointInverseRecovery(FreRefine(16), 'inverse')
    with torch.no_grad():
        core.kernel_low.add_(torch.randn_like(core.kernel_low) * .03)
        core.kernel_high.add_(torch.randn_like(core.kernel_high) * .03)
    values = [torch.randn(1, 16, 9, 13) for _ in range(3)]
    native = core(*values)
    for mode in AUDITS[1:]:
        core.audit_mode = mode
        altered = core(*values)
        assert torch.isfinite(altered).all()
        assert (altered - native).abs().max() > 1e-6, mode
    core.audit_mode = 'native'
    assert torch.equal(core(*values), native)
    core.collect_diagnostics = True
    core(*values)
    assert all(torch.isfinite(x) for x in core.latest_stats.values())
    assert core.latest_stats['denominator_min'] >= LAMBDA_FLOOR


def tiny():
    opts = dict(dim=8, num_blocks=[3, 2, 1, 1], num_refinement_blocks=1, heads=[1, 1, 2, 4])
    source = Source(**opts).eval()
    with torch.no_grad():
        for i in (1, 2, 3):
            getattr(source, f'fre{i}').para1.fill_(.2)
            getattr(source, f'fre{i}').para2.fill_(.02)
    return source, opts


@pytest.mark.parametrize('amp', [False, True])
def test_full_model_contract_paired_preparation_and_native_markers(amp):
    source, opts = tiny()
    direct = AdaIR(**opts, configuration='converse_fre_direct', source_state=source.state_dict()).eval()
    # Simulate a nontrivial common fitted stem WITHOUT any training/optimizer.
    with torch.no_grad():
        direct.fre1.frequency_refine.low_stem.project_out.weight.add_(.03)
    inverse = AdaIR(**opts, configuration='converse_fre_inverse').eval()
    inverse.load_common_preparation(direct.state_dict())
    for name, value in source.state_dict().items():
        if not is_core(name):
            assert torch.equal(value, direct.state_dict()[name]), name
    assert set(dict(direct.named_parameters())) == set(dict(inverse.named_parameters()))
    assert sum(p.numel() for p in direct.parameters()) == sum(p.numel() for p in inverse.parameters())
    for i in (1, 2, 3):
        core = getattr(inverse, f'fre{i}').frequency_refine
        assert not hasattr(core, 'SpatialGate') and not hasattr(core, 'ChannelGate')
    image = torch.rand(1, 3, 32, 40)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        a, b = direct(image), inverse(image)
    assert torch.allclose(a, b, atol=.004 if amp else 3e-6, rtol=.004 if amp else 3e-6)
    optimizer_groups(inverse, 5e-6, 1e-5, 5e-5)
    b.float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in inverse.parameters() if p.requires_grad)
    with pytest.raises(RuntimeError, match='arm/version'):
        inverse.load_state_dict(direct.state_dict())
    bad = copy.deepcopy(direct.state_dict())
    bad['fre1.frequency_refine.kernel_low'][0, 0, 0] += .01
    with pytest.raises(RuntimeError, match='identity kernels'):
        AdaIR(**opts, configuration='converse_fre_inverse').load_common_preparation(bad)


def test_optimizer_migration_and_carrier_adapter_rates():
    source, opts = tiny()
    net = AdaIR(**opts, configuration='converse_fre_inverse', source_state=source.state_dict())
    groups = optimizer_groups(net, 5e-6, 1e-5, 5e-5, fitting=True)
    assert all(not p.requires_grad or is_core(n) and not is_solver(n) for n, p in net.named_parameters())
    assert all(not p.requires_grad for n, p in net.named_parameters() if is_solver(n))
    groups = optimizer_groups(net, 5e-6, 1e-5, 5e-5, carrier_adapter_lr=5e-5)
    assert all(p.requires_grad for n, p in net.named_parameters() if is_solver(n))
    rates = {g['name']: g['lr'] for g in groups}
    assert rates == dict(backbone=5e-6, retained_frequency=1e-5,
                         carrier_adapters=5e-5, new_inverse_core=5e-5)
    assert all(p.requires_grad or net.is_permanently_frozen_parameter(n) for n, p in net.named_parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires CPU checkpoint -> CUDA model regression')
def test_cpu_common_preparation_loads_into_cuda_model():
    source, opts = tiny()
    direct = AdaIR(**opts, configuration='converse_fre_direct', source_state=source.state_dict()).eval()
    state = {name: value.detach().cpu().clone() for name, value in direct.state_dict().items()}
    inverse = AdaIR(**opts, configuration='converse_fre_inverse').cuda().eval()
    inverse.load_common_preparation(state)
    assert inverse.fre1.frequency_refine.kernel_low.device.type == 'cuda'
    for name, value in inverse.state_dict().items():
        if name not in MARKERS:
            assert torch.equal(value.cpu(), state[name]), name
    bad = copy.deepcopy(state)
    bad['fre1.frequency_refine.kernel_low'][0, 0, 0] += .01
    with pytest.raises(RuntimeError, match='identity kernels'):
        inverse.load_common_preparation(bad)


def test_common_signature_ignores_only_arm_and_registry():
    a = dict(arm='direct', epochs=20, seed=20261013)
    assert signature(a) == signature(dict(a, arm='inverse'))
    assert signature(a) != signature(dict(a, epochs=30))
    from experiments.converse_fre import register_models
    from utils.model_factory import MODEL_MODULES
    register_models()
    for arm in ARMS:
        assert MODEL_MODULES['cart_ablation_converse_fre_' + arm] == 'experiments.converse_fre.model'


def test_recipe_defaults_and_epoch_update_budget():
    from experiments.converse_fre.run import parser
    args = parser().parse_args([])
    assert args.arms == ['direct', 'inverse'] and args.epochs == 20
    assert args.samples_per_epoch == 3072 and args.batch_size * args.accumulate_grad_batches == 8
    assert args.samples_per_epoch // 8 == 384
    assert args.carrier_adapter_lr == 5e-5


def test_recipe_dry_run_and_resume_contract(tmp_path, monkeypatch):
    from experiments.converse_fre import run
    from experiments.cross_band_kernel.run import LISTS
    train, lists, source = tmp_path / 'Train', tmp_path / 'lists', tmp_path / 'source.pt'
    train.mkdir()
    for folder in ('Denoise', 'Derain/rainy', 'Derain/gt', 'Dehaze/synthetic', 'Dehaze/original',
                   'Deblur/blur', 'Deblur/sharp', 'Enhance/low', 'Enhance/gt'):
        (train / folder).mkdir(parents=True, exist_ok=True)
    lists.mkdir()
    for name in LISTS:
        (lists / name).parent.mkdir(parents=True, exist_ok=True)
        (lists / name).write_text('fixture\n')
    source.write_bytes(b'fixture, no real checkpoint or training')
    args = run.parser().parse_args(['--tag', 'unit', '--init-ckpt', str(source), '--train-root', str(train),
                                   '--lists-root', str(lists), '--dry-run'])
    direct, inverse = [run.recipe(args, arm) for arm in ARMS]
    assert signature(direct) == signature(inverse)
    assert direct['schedule'] == 'constant' and direct['updates_per_epoch'] == 384
    assert direct['total_updates'] == 7680
    assert direct['tasks'] == ['denoise_25', 'derain', 'dehaze', 'deblur', 'enhance']
    assert direct['carrier_adapter_lr'] == 5e-5
    assert direct['same_parameter_count'] and direct['fitting_kernels_frozen']
    for name in direct['code_sha256']:
        assert (run.ROOT / name).is_file()
    monkeypatch.setattr(run, 'ROOT', tmp_path)
    assert not run.check_job(direct, False).exists()
    with pytest.raises(RuntimeError, match='resume'):
        run.check_job(direct, True)
    results, weights = run.directories(direct)
    results.mkdir(parents=True)
    (results / 'configuration.json').write_text(json.dumps(direct))
    weights.mkdir(parents=True)
    (weights / 'last.ckpt').write_bytes(b'fixture')
    run.check_job(direct, True)
    with pytest.raises(RuntimeError, match='Existing weights'):
        run.check_job(direct, False)
    with pytest.raises(RuntimeError, match='Changed recipe'):
        run.check_job(dict(direct, epochs=30), True)
