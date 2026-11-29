import copy

import numpy as np
import pytest
import torch

from experiments.frequency_interaction_audit import (
    OPERATIONS, error_metrics, intervention, match_rms, parser, rms, run,
    select_indices, summary_rows,
)
from net.model_frequency_expert_ablation import AdaIR


def tiny(configuration="frequency_fixed"):
    torch.set_num_threads(2)
    torch.manual_seed(19)
    model = AdaIR(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1,
                  heads=[1, 1, 2, 4], configuration=configuration).eval().requires_grad_(False)
    for name in ("fre1", "fre2", "fre3"):
        getattr(model, name).para1.fill_(.4)
    return model


@torch.inference_mode()
def test_capture_matches_native_and_distinguishes_empty_guide_from_ca_output():
    model = tiny("original")
    x, y = torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)
    expected = model(x)
    with intervention(model, y, capture=True) as features:
        actual = model(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(features) == 3
    assert all(r["raw_low_empty"] and r["clean_raw_low_empty"] for r in features)
    assert any(r["post_ca_low_rms"] > 0 for r in features)
    with intervention(model, y, "fre2", "guide_low_clean"):
        same = model(x)
    torch.testing.assert_close(same, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_identical_clean_input_oracles_reproduce_native_and_preserve_weights():
    model = tiny()
    x = torch.rand(1, 3, 32, 32)
    state = copy.deepcopy(model.state_dict())
    expected = model(x)
    for scale in ("fre1", "fre2", "fre3"):
        for operation in OPERATIONS:
            with intervention(model, x, scale, operation):
                actual = model(x)
            assert torch.isfinite(actual).all()
            if operation.endswith(("clean", "clean_rms")):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)
    assert all(p.grad is None for p in model.parameters())
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


@torch.inference_mode()
def test_high_query_change_keeps_native_decoder_feature_and_other_query():
    model = tiny()
    x, y = torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)
    records = []
    fre = model.fre2
    h = fre.channel_cross_l.register_forward_pre_hook(lambda m, inputs: records.append(
        (inputs[0].clone(), inputs[1].clone())))
    model(x)
    h.remove()
    with intervention(model, y, "fre2", "guide_high_clean"):
        # Installed after the intervention, so this sees the transplanted query.
        h = fre.channel_cross_l.register_forward_pre_hook(lambda m, inputs: records.append(
            (inputs[0].clone(), inputs[1].clone())))
        model(x)
        h.remove()
    torch.testing.assert_close(records[0][1], records[1][1], rtol=0, atol=0)
    assert not torch.allclose(records[0][0], records[1][0])


def test_hooks_are_removed_even_on_failure():
    model = tiny()
    with pytest.raises(RuntimeError, match="intentional"):
        with intervention(model, torch.rand(1, 3, 32, 32), "fre2", "gate_spatial_clean"):
            raise RuntimeError("intentional")
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_rms_control_preserves_sample_energy_and_zeros():
    source, reference = torch.rand(1, 7, 6, 6), torch.rand(1, 7, 6, 6) * 3
    torch.testing.assert_close(rms(match_rms(source, reference)), rms(reference))
    assert match_rms(source, torch.zeros_like(reference)).count_nonzero() == 0
    assert match_rms(torch.zeros_like(source), reference).count_nonzero() == 0


def test_error_proxies_have_known_limits_and_gt_defined_texture_is_fixed():
    torch.manual_seed(3)
    clean = torch.rand(1, 3, 32, 32) * .8 + .1
    degraded = clean + torch.randn_like(clean) * .04
    perfect = error_metrics(degraded, clean, clean)
    raw = error_metrics(degraded, clean, degraded)
    assert perfect["mse"] == perfect["positive_degradation_aligned_mse"] == 0
    assert perfect["texture_gradient_mse"] == 0
    assert abs(perfect["texture_gradient_gain"] - 1) < 1e-6
    assert abs(raw["degradation_aligned_coefficient"] - 1) < 1e-6
    assert raw["orthogonal_error_mse"] < 1e-9
    assert perfect["texture_cell_fraction"] == raw["texture_cell_fraction"]
    flat = error_metrics(degraded, torch.full_like(clean, .5), torch.full_like(clean, .5))
    assert flat["texture_cell_fraction"] == 0 and flat["texture_gradient_gain"] is None


def test_selection_aligns_noise_and_is_fixed():
    samples = [dict(de_type=t, clean_id=f"image_{i}") for t in range(5) for i in range(10)]
    chosen = select_indices(samples, list(range(5)), 3, 42)
    groups = [{samples[i]["clean_id"] for i in chosen if samples[i]["de_type"] == t} for t in range(3)]
    assert groups[0] == groups[1] == groups[2]
    assert chosen == select_indices(samples, list(range(5)), 3, 42)
    assert len(select_indices(samples, list(range(5)), 0, 42)) == 50


def test_summary_clusters_repeated_haze_scenes_and_marks_tiny_sample_ci():
    common = dict(carrier="original", task="dehaze", intervention="fre2__guide_high_clean", psnr=30.)
    rows = [dict(**common, scene="a", delta_psnr=1.)] * 10 + [dict(**common, scene="b", delta_psnr=3.)]
    result = summary_rows(rows, 10)[0]
    assert result["scene_mean_delta_psnr"] == 2
    assert result["independent_scenes"] == 2
    assert result["ci95_low"] is None


def test_dry_run_writes_nothing_and_existing_directory_is_refused(tmp_path):
    output = tmp_path / "audit"
    run(parser().parse_args(["--output", str(output), "--dry-run"]))
    assert not output.exists()
    output.mkdir()
    with pytest.raises(FileExistsError):
        run(parser().parse_args(["--output", str(output), "--dry-run"]))
