import copy
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.local_band_transfer_v2.diagnose import (
    LEVELS, MODES, cosine, image_metrics, intervention, parameter_group, parser,
    summarize_gradients, summarize_interventions, task_gradients,
)
from experiments.local_band_transfer_v2.operators import LocalCrossBandRefine
from experiments.local_band_transfer_v2.trace_writeback import capture


class Carrier(nn.Module):
    def __init__(self):
        super().__init__()
        for level in LEVELS:
            fre = nn.Module()
            fre.frequency_refine = LocalCrossBandRefine(4)
            nn.init.normal_(fre.frequency_refine.band_update[-1].weight, std=.2)
            nn.init.normal_(fre.frequency_refine.band_update[-1].bias, std=.1)
            fre.frequency_refine.update_scale.data.fill_(.8)
            setattr(self, level, fre)

    def forward(self, x):
        state = torch.cat((x, x[:, :1]), 1)
        for level in LEVELS:
            state = getattr(self, level).frequency_refine.forward_with_context(
                state * .2, state * .8, image=x, restoration=state)
        return state


@pytest.fixture
def model():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    return Carrier().eval().requires_grad_(False)


@torch.inference_mode()
def test_native_exact_and_all_off_is_input(model):
    x = torch.rand(1, 3, 16, 16)
    expected = model(x)
    with intervention(model) as stats:
        native = model(x)
    torch.testing.assert_close(native, expected, rtol=0, atol=0)
    assert len(stats) == 3
    with intervention(model, "no_wavelet") as stats:
        off = model(x)
    torch.testing.assert_close(off, torch.cat((x, x[:, :1]), 1), rtol=0, atol=0)
    assert all(v["correction_rms"] == 0 for v in stats.values())
    assert not torch.allclose(off, expected)


@torch.inference_mode()
def test_zero_message_only_and_scales(model):
    x = torch.rand(1, 3, 16, 16)
    with intervention(model, "zero_messages", ("fre2",)) as stats:
        model(x)
    assert stats["fre2"]["message_rms"] == 0
    assert stats["fre1"]["message_rms"] > 0 and stats["fre3"]["message_rms"] > 0
    assert stats["fre2"]["guide_rms"] > 0 and stats["fre2"]["target_rms"] > 0


@torch.inference_mode()
def test_shuffles_act_and_leave_weights_hooks_and_methods_unchanged(model):
    x = torch.rand(1, 3, 16, 16)
    state = copy.deepcopy(model.state_dict())
    expected = model(x)
    for mode in MODES:
        with intervention(model, mode):
            changed = model(x)
        if mode != "native":
            assert not torch.equal(changed, expected)
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
    for k,v in model.state_dict().items():
        torch.testing.assert_close(v, state[k], rtol=0, atol=0)
    assert all(p.grad is None for p in model.parameters())
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    for level in LEVELS:
        module = getattr(model, level).frequency_refine
        assert "forward_with_context" not in module.__dict__
        assert "_get_prompt_bands" not in module.__dict__


def test_restores_on_error(model):
    with pytest.raises(RuntimeError, match="intentional"):
        with intervention(model, "shuffle_condition"):
            raise RuntimeError("intentional")
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_grad_mode_does_not_leak_state(model):
    model.train()
    with pytest.raises(ValueError):
        with intervention(model):
            pass


def test_structure_metrics_and_fixed_mask():
    torch.manual_seed(8)
    clean = torch.rand(1, 3, 32, 32) * .8 + .1
    x = clean + .05 * torch.randn_like(clean)
    a = image_metrics(x, clean, clean, clean, (2, 2, 20, 20))
    b = image_metrics(x, clean, x, clean, (2, 2, 20, 20))
    assert a["keep_gradient_mse"] == a["roi_gradient_mse"] == 0
    assert a["output_change_rms"] == 0
    assert a["keep_pixel_count"] == b["keep_pixel_count"]
    assert b["output_change_rms"] > 0
    with pytest.raises(ValueError):
        image_metrics(x, clean, x, clean, (0, 0, 50, 50))


def test_cosines_groups_and_summaries():
    assert cosine(torch.tensor([1., 0]), torch.tensor([-1., 0])) == -1
    assert cosine(torch.zeros(2), torch.ones(2)) is None
    assert parameter_group("encoder_level2.0.attn.qkv.weight") == "encoder"
    assert parameter_group("latent.0.attn.qkv.weight") == "latent"
    assert parameter_group("decoder_level1.0.attn.qkv.weight") == "decoder"
    assert parameter_group("fre1.frequency_refine.value_proj.weight") == "frequency"
    p = [dict(group="encoder", task_a="a", task_b="b", cosine=v) for v in [-.4, -.2, .1]]
    summary = summarize_gradients([], p, [dict(group="encoder", task="a", cosine=.7)])
    assert summary["pairs"][0]["negative_fraction"] == 2/3
    assert summary["within_task_consistency"][0]["mean"] == .7
    summary = summarize_interventions([dict(cohort="validation", task="a", mode="off", scale="all",
                                           delta_psnr=-.1, output_change_rms=.002)])
    assert summary[0]["metrics"]["delta_psnr"]["mean"] == -.1


def test_cli_exposes_actual_launch_options():
    args = parser().parse_args(["--ckpt", "epoch61.ckpt", "--config", "continuation.json",
        "--output", "results", "--test-root", "test", "--stage", "both"])
    assert args.ckpt.name == "epoch61.ckpt" and args.device == "cpu"
    assert args.rounds == 8 and args.gradient_batch == 2


def test_task_gradient_screen_never_updates_parameters_or_populates_grad(tmp_path):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder_level1 = nn.Conv2d(3, 3, 1)
            self.latent = nn.Conv2d(3, 3, 1)
            self.decoder_level1 = nn.Conv2d(3, 3, 1)
            self.fre1 = nn.Conv2d(3, 3, 1)

        def forward(self, x):
            return self.fre1(self.decoder_level1(self.latent(self.encoder_level1(x))))

        def is_permanently_frozen_parameter(self, name):
            return False

    class Data:
        sample_ids = [dict(de_type=t, clean_id=f"scene{i}_frame.png")
                      for t in (1, 3, 4, 5, 6) for i in range(4)]

        def __getitem__(self, index):
            g = torch.Generator().manual_seed(index)
            x = torch.rand(3, 8, 8, generator=g)
            return None, x, x * .9

    net = Net().eval()
    initial = copy.deepcopy(net.state_dict())
    args = SimpleNamespace(seed=61, rounds=2, gradient_batch=2, device="cpu", output=tmp_path)
    result = task_gradients(net, Data(), args)
    assert result["status"] == "complete"
    assert all(p.grad is None for p in net.parameters())
    for k,v in net.state_dict().items():
        torch.testing.assert_close(v, initial[k], rtol=0, atol=0)
    report = json.loads((tmp_path / "gradient-summary.json").read_text())
    assert len(report["pairs"]) == 4 * 10
    assert all(r["count"] == 2 for r in report["pairs"])
    assert all(r["count"] == 1 for r in report["within_task_consistency"])


@torch.inference_mode()
def test_writeback_capture_including_disabled_refine_restores_nested_methods():
    class Fre(nn.Module):
        def __init__(self):
            super().__init__()
            self.frequency_refine = LocalCrossBandRefine(3)
            self.channel_cross_agg = nn.Identity()

        def forward(self, x, image):
            a = self.frequency_refine.forward_with_context(x, x, image=image, restoration=x)
            return x + .3 * self.channel_cross_agg(a)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            for level in LEVELS: setattr(self, level, Fre())

        def forward(self, x):
            image = x
            for level in LEVELS: x = getattr(self, level)(x, image)
            return x

    net = Net().eval().requires_grad_(False)
    x = torch.rand(1, 3, 16, 16)
    expected = net(x)
    with intervention(net, "no_wavelet", ("fre2",)), capture(net) as records:
        net(x)
    torch.testing.assert_close(records["fre2"]["aggregate"], records["fre2"]["input"], rtol=0, atol=0)
    assert all(set(v) == {"input", "aggregate", "tail", "fre_output"} for v in records.values())
    torch.testing.assert_close(net(x), expected, rtol=0, atol=0)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())
