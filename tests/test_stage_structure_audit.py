import copy

import pytest
import torch

from experiments.stage_structure_audit import clean_encoder_skips, conditions, intervene, parser, readouts, run
from net.model_frequency_expert_ablation import AdaIR


def tiny(configuration="original"):
    torch.set_num_threads(2)
    torch.manual_seed(21)
    return AdaIR(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1,
                 heads=[1, 1, 2, 4], configuration=configuration).eval().requires_grad_(False)


@torch.inference_mode()
def test_full_resolution_readouts_preserve_native_and_last_equals_final():
    model = tiny("original")
    x = torch.rand(1, 3, 32, 32)
    expected = model(x)
    actual, stages = readouts(model, x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(stages["refinement.0"], actual, rtol=0, atol=0)
    assert len(stages) == 3
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


@torch.inference_mode()
def test_all_interventions_are_finite_preserve_weights_and_cleanup():
    model = tiny("original")
    before = copy.deepcopy(model.state_dict())
    x, y = torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)
    oracle = clean_encoder_skips(model, y)
    cases = conditions(model)
    assert len({c["name"] for c in cases}) == len(cases)
    for c in cases:
        with intervene(model, c, oracle):
            assert torch.isfinite(model(x)).all()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    assert all(p.grad is None for p in model.parameters())
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


@torch.inference_mode()
def test_clean_skips_for_clean_input_and_gain_one_match_native():
    model = tiny("original")
    x = torch.rand(1, 3, 32, 32)
    expected = model(x)
    oracle = clean_encoder_skips(model, x)
    cases = [c for c in conditions(model) if c["kind"] == "clean_skip"]
    cases += [dict(kind="part", target="refinement.0.ffn", gain=1.),
              dict(kind="skip", target="skip1", gain=1.),
              dict(kind="stage", target="refinement", gain=1.)]
    for c in cases:
        with intervene(model, c, oracle):
            torch.testing.assert_close(model(x), expected, rtol=1e-6, atol=1e-7)


@torch.inference_mode()
def test_skip_substitution_preserves_decoder_branch():
    model = tiny("original")
    x, y = torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)
    oracle = clean_encoder_skips(model, y)
    records = []
    module = model.reduce_chan_level2
    h = module.register_forward_pre_hook(lambda m, inputs: records.append(inputs[0].clone()))
    model(x)
    h.remove()
    with intervene(model, dict(kind="clean_skip", target="skip2", equal_energy=False), oracle):
        h = module.register_forward_pre_hook(lambda m, inputs: records.append(inputs[0].clone()))
        model(x)
        h.remove()
    native_up, native_skip = records[0].chunk(2, 1)
    changed_up, changed_skip = records[1].chunk(2, 1)
    torch.testing.assert_close(native_up, changed_up, rtol=0, atol=0)
    torch.testing.assert_close(changed_skip, oracle["skip2"], rtol=0, atol=0)
    assert not torch.allclose(native_skip, changed_skip)


def test_hook_cleanup_on_exception_and_dry_run(tmp_path):
    model = tiny("original")
    with pytest.raises(RuntimeError):
        with intervene(model, dict(kind="part", target="refinement.0.ffn", gain=.5)):
            raise RuntimeError("intentional")
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    path = tmp_path / "new"
    run(parser().parse_args(["--output", str(path), "--dry-run"]))
    assert not path.exists()
    path.mkdir()
    with pytest.raises(FileExistsError):
        run(parser().parse_args(["--output", str(path), "--dry-run"]))
