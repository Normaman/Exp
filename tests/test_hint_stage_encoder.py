import copy
import json
from types import SimpleNamespace

import pytest
import torch

from net.model_original import TransformerBlock
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.hint_stage_encoder.operators import (
    ARMS, HierarchicalAttention, EncoderStage, group_sizes,
    gather_relation, sample_ranking,
)
from experiments.hint_stage_encoder.model import (
    AdaIR, MARKERS, is_encoder, is_history, optimizer_groups, initialization_record,
)
from experiments.hint_stage_encoder.prepare import feature_loss, source_features, signature


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def previous(channels=16):
    return TransformerBlock(channels, 2, 2., False, 'WithBias')


def open_history(module):
    with torch.no_grad():
        for block in module.modules():
            if isinstance(block, HierarchicalAttention):
                for head in block.history_modulators:
                    head.readout.weight.normal_(std=.2)


def tiny():
    opts = dict(dim=8, num_blocks=[3, 2, 1, 1], num_refinement_blocks=1, heads=[1, 1, 2, 4])
    source = Source(**opts).eval()
    with torch.no_grad():
        for i in (1, 2, 3):
            getattr(source, f'fre{i}').para1.fill_(.2)
            getattr(source, f'fre{i}').para2.fill_(.02)
    return source, opts


def test_unequal_groups_and_original_coordinate_relation_roundtrip():
    assert group_sizes(48) == (6, 12, 12, 18)
    assert group_sizes(192) == (24, 48, 48, 72)
    with pytest.raises(ValueError):
        group_sizes(10)
    matrix = torch.randn(2, 16, 16)
    order = torch.stack((torch.randperm(16), torch.randperm(16)))
    assert torch.equal(gather_relation(gather_relation(matrix, order), order.argsort(-1)), matrix)


def test_ranking_is_per_sample_and_constant_safe():
    x = torch.randn(2, 16, 19)
    together = sample_ranking(x)
    assert torch.equal(together[:1], sample_ranking(x[:1]))
    assert torch.equal(together[1:], sample_ranking(x[1:]))
    assert torch.equal(sample_ranking(torch.ones(1, 16, 1)), torch.arange(16)[None])


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('shape', [(2, 16, 7, 9), (1, 16, 1, 1)])
def test_attention_shapes_and_first_backward(arm, shape):
    attn = HierarchicalAttention(previous().attn, 16, arm)
    x = torch.randn(shape)
    out, state = attn(x, torch.randn(shape[0], 16, 16))
    assert out.shape == x.shape and state.shape == (shape[0], 16, 16)
    assert torch.isfinite(out).all() and not state.requires_grad
    out.square().mean().backward()
    for name, p in attn.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert attn.qkv.weight.grad.norm() > 0
    assert attn.project_out.weight.grad.norm() > 0
    assert attn.intra_up.weight.grad.norm() > 0
    if shape[-1] > 1:
        assert any(h.readout.weight.grad.norm() > 0 for h in attn.history_modulators)
    # Hidden history weights intentionally have zero first gradient, not the
    # entire restoration path. Opening the readout opens these gradients.
    assert all(h.hidden.weight.grad.norm() == 0 for h in attn.history_modulators)


def test_open_history_changes_output_and_hidden_gradients():
    attn = HierarchicalAttention(previous().attn, 16, 'collaborative')
    open_history(attn)
    x, state = torch.randn(2, 16, 7, 9), torch.randn(2, 16, 16)
    native, _ = attn(x, state)
    for mode in ('current_only', 'shuffle_history', 'zero_context', 'no_intra', 'identity_ranking', 'uniform_attention'):
        attn.audit_mode = mode
        changed, _ = attn(x, state)
        assert (changed - native).abs().max() > 1e-6, mode
    attn.audit_mode = 'native'
    attn(x, state)[0].square().mean().backward()
    assert all(h.hidden.weight.grad is not None for h in attn.history_modulators)
    assert sum(h.hidden.weight.grad.norm() for h in attn.history_modulators) > 0


@pytest.mark.parametrize('amp', [False, True])
def test_stage_batch_independence_and_no_cross_forward_cache(amp):
    stage = EncoderStage(torch.nn.Sequential(previous(), previous(), previous()), 'collaborative').eval()
    open_history(stage)
    x = torch.randn(2, 16, 7, 9)
    state_before = {k: v.clone() for k, v in stage.state_dict().items()}
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        native = stage(x)
        split = torch.cat([stage(x[i:i + 1]) for i in range(2)])
        stage(torch.randn_like(x) * 5)
        repeated = stage(x)
    tol = .005 if amp else 3e-6
    assert torch.allclose(native, split, atol=tol, rtol=tol)
    assert torch.equal(native, repeated)
    assert all(torch.equal(v, state_before[k]) for k, v in stage.state_dict().items())
    assert not hasattr(stage, 'history') and not hasattr(stage, 'qv_cache')


def test_current_only_counterfactual_matches_independent_with_identical_weights():
    a = EncoderStage(torch.nn.Sequential(previous(), previous(), previous()), 'independent').eval()
    open_history(a)
    b = copy.deepcopy(a)
    for block in b.blocks:
        block.attn.arm = 'collaborative'
        block.attn.audit_mode = 'current_only'
    x = torch.randn(2, 16, 9, 13)
    assert torch.equal(a(x), b(x))


def test_checkpointed_stage_matches_eager_outputs_and_gradients():
    eager = EncoderStage(torch.nn.Sequential(previous(), previous()), 'collaborative').eval()
    open_history(eager)
    recompute = copy.deepcopy(eager).train()
    x = torch.randn(1, 16, 7, 9)
    a, b = eager(x), recompute(x)
    assert torch.equal(a, b)
    a.square().mean().backward()
    b.square().mean().backward()
    for (n, p), (m, q) in zip(eager.named_parameters(), recompute.named_parameters()):
        assert n == m and torch.allclose(p.grad, q.grad, atol=2e-6, rtol=2e-5), n


@pytest.mark.parametrize('amp', [False, True])
def test_complete_model_migration_pair_and_retained_recovery(amp):
    source, opts = tiny()
    a = AdaIR(**opts, configuration='hint_stage_encoder_independent', source_state=source.state_dict()).eval()
    with torch.no_grad():
        a.encoder_level1.blocks[0].attn.qkv.weight.add_(.03)
    b = AdaIR(**opts, configuration='hint_stage_encoder_collaborative').eval()
    b.load_common_preparation(a.state_dict())
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    for name, value in source.state_dict().items():
        if not is_encoder(name):
            assert torch.equal(value, a.state_dict()[name]), name
    for i, count in ((1, 3), (2, 2), (3, 1)):
        assert len(getattr(a, f'encoder_level{i}').blocks) == count
    image = torch.rand(1, 3, 32, 40)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        out_a, out_b = a(image), b(image)
    assert torch.equal(out_a, out_b)
    optimizer_groups(b, 5e-6, 1e-5, 5e-5)
    out_b.float().square().mean().backward()
    for name, p in b.named_parameters():
        assert not p.requires_grad or p.grad is not None and torch.isfinite(p.grad).all(), name
    with pytest.raises(RuntimeError, match='arm/version'):
        b.load_state_dict(a.state_dict())
    bad = copy.deepcopy(a.state_dict())
    bad['encoder_level1.blocks.0.attn.history_modulators.0.readout.weight'][0, 0, 0, 0] = 1
    with pytest.raises(RuntimeError, match='remain zero'):
        b.load_common_preparation(bad)
    record = initialization_record(b)
    assert not record['fre_replaced'] and not record['decoder_replaced'] and not record['latent_replaced']


def test_student_chain_feature_loss_and_fitting_scope():
    source, opts = tiny()
    net = AdaIR(**opts, configuration='hint_stage_encoder_independent', source_state=source.state_dict()).train()
    optimizer_groups(net, 5e-6, 1e-5, 5e-5, fitting=True)
    assert all(not p.requires_grad or is_encoder(n) and not is_history(n) for n, p in net.named_parameters())
    image = torch.rand(1, 3, 32, 40)
    with torch.no_grad():
        target = source_features(source, image)
    loss = feature_loss(net.encode(image), target)
    assert torch.isfinite(loss)
    loss.backward()
    assert net.encoder_level1.blocks[0].attn.qkv.weight.grad.norm() > 0
    assert all(p.grad is None for n, p in net.named_parameters() if not is_encoder(n) or is_history(n))
    groups = optimizer_groups(net, 5e-6, 1e-5, 5e-5)
    assert {g['name']: g['lr'] for g in groups} == dict(backbone=5e-6, retained_frequency=1e-5,
        carrier_adapters=5e-5, new_encoder_collaboration=5e-5)
    assert all(p.requires_grad or net.is_permanently_frozen_parameter(n) for n, p in net.named_parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA CPU-preparation regression')
def test_cpu_preparation_can_load_into_cuda_model():
    source, opts = tiny()
    a = AdaIR(**opts, configuration='hint_stage_encoder_independent', source_state=source.state_dict())
    state = {k: v.detach().cpu().clone() for k, v in a.state_dict().items()}
    b = AdaIR(**opts, configuration='hint_stage_encoder_collaborative').cuda().eval()
    b.load_common_preparation(state)
    assert b.encoder_level1.blocks[0].attn.qkv.weight.is_cuda
    with torch.inference_mode():
        assert torch.isfinite(b(torch.rand(1, 3, 32, 40, device='cuda'))).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA paired audit regression')
def test_prepared_pair_audit_runs_without_training(tmp_path, monkeypatch):
    from experiments.hint_stage_encoder import prepare
    from experiments.band_channel_recovery.prepare import save
    source, opts = tiny()
    net = AdaIR(**opts, configuration='hint_stage_encoder_independent', source_state=source.state_dict())
    cfg = dict(arm='independent', seed=20261013, epochs=20)
    saved = tmp_path / 'prepared.pt'
    save(saved, net, preparation_signature=signature(cfg))
    class Validation:
        base = SimpleNamespace(sample_ids=[dict(de_type=t) for t in (1, 3, 4, 5, 6)])
        def __getitem__(self, i):
            image = torch.full((3, 32, 40), .2 + i * .05)
            return [str(i), self.base.sample_ids[i]['de_type'], str(i)], image, image
    factory = prepare.AdaIR
    monkeypatch.setattr(prepare, 'AdaIR', lambda **kwargs: factory(**opts, **kwargs))
    monkeypatch.setattr(prepare, 'location', lambda _cfg: tmp_path)
    monkeypatch.setattr(prepare, 'datasets', lambda _cfg: (None, Validation()))
    report = prepare.verify_paired_function(cfg, saved)
    assert report['status'] == 'passed' and len(report['rows']) == 5
    assert max(r['max_abs'] for r in report['rows']) == 0
    assert (tmp_path / 'paired_function_audit.json').is_file()
    assert not (tmp_path / 'history.json').exists()


def test_recipe_registry_and_resume_contract(tmp_path, monkeypatch):
    from experiments.hint_stage_encoder import run, register_models
    from experiments.cross_band_kernel.run import LISTS
    from utils.model_factory import MODEL_MODULES
    register_models()
    for arm in ARMS:
        assert MODEL_MODULES['cart_ablation_hint_stage_encoder_' + arm] == 'experiments.hint_stage_encoder.model'
    train, lists, source = tmp_path / 'Train', tmp_path / 'lists', tmp_path / 'source.pt'
    for folder in ('Denoise', 'Derain/rainy', 'Derain/gt', 'Dehaze/synthetic', 'Dehaze/original',
                   'Deblur/blur', 'Deblur/sharp', 'Enhance/low', 'Enhance/gt'):
        (train / folder).mkdir(parents=True, exist_ok=True)
    for name in LISTS:
        (lists / name).parent.mkdir(parents=True, exist_ok=True)
        (lists / name).write_text('fixture\n')
    source.write_bytes(b'test fixture only, no real fitting or training')
    args = run.parser().parse_args(['--tag', 'unit', '--init-ckpt', str(source), '--train-root', str(train),
                                   '--lists-root', str(lists), '--dry-run'])
    configs = [run.recipe(args, arm) for arm in ARMS]
    assert signature(configs[0]) == signature(configs[1])
    cfg = configs[0]
    assert cfg['epochs'] == 20 and cfg['fit_updates'] == 1024
    assert cfg['updates_per_epoch'] == 384 and cfg['total_updates'] == 7680
    assert cfg['schedule'] == 'constant' and not cfg['fre_replaced']
    assert cfg['tasks'] == ['denoise_25', 'derain', 'dehaze', 'deblur', 'enhance']
    assert all((run.ROOT / n).is_file() for n in cfg['code_sha256'])
    monkeypatch.setattr(run, 'ROOT', tmp_path)
    assert not run.check_job(cfg, False).exists()
    with pytest.raises(RuntimeError, match='resume'):
        run.check_job(cfg, True)
    results, weights = run.directories(cfg)
    results.mkdir(parents=True)
    (results / 'configuration.json').write_text(json.dumps(cfg))
    weights.mkdir(parents=True)
    (weights / 'last.ckpt').write_bytes(b'fixture')
    run.check_job(cfg, True)
    with pytest.raises(RuntimeError, match='Changed recipe'):
        run.check_job(dict(cfg, epochs=30), True)
