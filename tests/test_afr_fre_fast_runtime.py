"""Numerical, checkpoint and optimizer equivalence; no dataset training."""
import copy

import pytest
import torch

from experiments.afr_fre.fast_runtime import install, fingerprint, validate_resume
from experiments.afr_fre.operators import AFRFre
from experiments.afr_fre.model import AdaIR, optimizer_groups


@pytest.fixture(autouse=True)
def setup():
    torch.set_num_threads(2)
    torch.manual_seed(34)


@pytest.mark.parametrize("backend", ["lean", "grouped"])
@pytest.mark.parametrize("arm", ["afrm", "scb", "full"])
@pytest.mark.parametrize("mixed", [False, True])
def test_outputs_and_all_input_parameter_gradients(backend, arm, mixed):
    native = AFRFre(8, arm).train()
    fast = copy.deepcopy(native)
    install(fast, backend)
    inputs = [torch.randn(2, 8, 11, 13, requires_grad=True) for _ in range(2)]
    copies = [v.detach().clone().requires_grad_() for v in inputs]
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed):
        expected = native(*inputs)
        actual = fast(*copies)
    # Grouped kernels can choose different accumulation orders, especially BF16.
    tolerance = dict(rtol=.025, atol=2e-4) if mixed and backend == "grouped" else dict(rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual, expected, **tolerance)
    signal = torch.randn_like(actual)
    (expected * signal).sum().backward()
    (actual * signal).sum().backward()
    for a, b in zip(inputs, copies):
        if a.grad is None:
            assert b.grad is None
        else:
            torch.testing.assert_close(b.grad, a.grad, **tolerance)
    for (name, a), (_, b) in zip(native.named_parameters(), fast.named_parameters()):
        assert a.grad is not None and b.grad is not None, name
        torch.testing.assert_close(b.grad, a.grad, **tolerance)
    assert fast.latest_stats == {}
    assert native.latest_stats


@pytest.mark.parametrize("backend", ["lean", "grouped"])
def test_native_eval_and_all_audits_are_bitwise_unchanged(backend):
    native = AFRFre(8).eval()
    fast = copy.deepcopy(native)
    install(fast, backend)
    images = [torch.randn(1, 8, 9, 11) for _ in range(2)]
    with torch.no_grad():
        for mode in ("native", "off", "no_recombination", "uniform_mix", "shuffle_mix",
                     "no_compensation", "shuffle_encoder", "uniform_isa"):
            native.audit = fast.audit = mode
            torch.testing.assert_close(fast(*images), native(*images), atol=0, rtol=0)
            assert native.latest_stats.keys() == fast.latest_stats.keys()
            for name, value in native.latest_stats.items():
                torch.testing.assert_close(fast.latest_stats[name], value, atol=0, rtol=0)


def test_parameter_identity_native_checkpoint_and_optimizer_state_survive():
    native = AFRFre(8)
    optimizer = torch.optim.AdamW(native.parameters(), lr=5e-5)
    x, e = [torch.randn(1, 8, 8, 8) for _ in range(2)]
    native(x, e).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    state = copy.deepcopy(native.state_dict())
    optim_state = copy.deepcopy(optimizer.state_dict())
    fast = copy.deepcopy(native)
    ids = [id(p) for p in fast.parameters()]
    install(fast)
    assert ids == [id(p) for p in fast.parameters()]
    assert state.keys() == fast.state_dict().keys()
    fast.load_state_dict(state, strict=True)
    resumed = torch.optim.AdamW(fast.parameters(), lr=5e-5)
    resumed.load_state_dict(optim_state)
    for a, b in zip(optimizer.state.values(), resumed.state.values()):
        for name in a:
            torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
    native(x, e).square().mean().backward()
    fast(x, e).square().mean().backward()
    optimizer.step()
    resumed.step()
    for name, value in native.state_dict().items():
        torch.testing.assert_close(fast.state_dict()[name], value, rtol=0, atol=0)
    install(fast)  # Idempotent, never binds an already-adapted forward as native.
    with pytest.raises(RuntimeError, match="different fingerprint"):
        install(fast, "grouped")


def test_full_tiny_network_unchanged_groups_and_eval():
    net = AdaIR(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1, heads=[1, 2, 4, 8])
    fast = copy.deepcopy(net)
    before = [(g["name"], g["lr"], [id(p) for p in g["params"]])
              for g in optimizer_groups(fast, 5e-6, 5e-5)]
    install(fast)
    after = [(g["name"], g["lr"], [id(p) for p in g["params"]])
             for g in optimizer_groups(fast, 5e-6, 5e-5)]
    assert before == after
    net.eval(); fast.eval()
    x = torch.rand(1, 3, 24, 32)
    with torch.no_grad():
        torch.testing.assert_close(fast(x), net(x), rtol=0, atol=0)


def test_runtime_provenance_rejects_silent_switch():
    expected = fingerprint("lean")
    assert validate_resume({}, expected) == "legacy_native_to_equivalent_runtime"
    assert validate_resume({"afr_fre_fast_runtime": expected}, expected) == "same_fast_runtime"
    with pytest.raises(RuntimeError, match="implicit migration"):
        validate_resume({"afr_fre_fast_runtime": fingerprint("grouped")}, expected)


def test_fast_foreground_dry_run_does_not_launch(monkeypatch, tmp_path, capsys):
    import sys
    from experiments.afr_fre import foreground
    monkeypatch.setattr(sys, "argv", ["foreground", "--runtime", "lean", "--resume", "--dry-run"])
    monkeypatch.setattr(foreground.run, "recipe", lambda args, arm: {"arm": arm})
    monkeypatch.setattr(foreground.run, "check_existing", lambda cfg, resume: tmp_path / "configuration.json")
    monkeypatch.setattr(foreground.subprocess, "run", lambda *a, **k: pytest.fail("Dry run launched a process"))
    foreground.main()
    output = capsys.readouterr().out
    assert "experiments.afr_fre.fast_train" in output
    assert "--runtime lean --resume" in output
    assert not list(tmp_path.iterdir())
