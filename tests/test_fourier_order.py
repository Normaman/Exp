import pytest
import torch

from net.model_original import AdaIR as OriginalAdaIR
from experiments.fourier_order.model import (
    AdaIR, ARMS, FourierOrderMixer, MARKERS, _order_indices,
)

torch.set_num_threads(2)
TINY = dict(dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1,
            heads=[1, 1, 2, 4])


@pytest.mark.parametrize("arm", ARMS)
def test_official_checkpoint_initializes_with_only_declared_new_parameters(arm):
    model = AdaIR(configuration=f"fourier_order_{arm}", **TINY)
    result = model.load_state_dict(OriginalAdaIR(**TINY).state_dict(), strict=False)
    allowed = MARKERS + tuple(f"fre{i}.band_cutoff." for i in (1, 2, 3)) + tuple(
        prefix for i in (1, 2, 3)
        for prefix in (f"fre{i}.frequency_refine.frequency_scan.",
                       f"fre{i}.frequency_refine.scan_gain")
    )
    assert all(key.startswith(allowed) for key in result.missing_keys)
    assert not result.unexpected_keys


def test_zero_gain_frequency_replacement_is_function_preserving():
    torch.manual_seed(41)
    control = AdaIR(configuration="fourier_order_control", **TINY).eval()
    scan = AdaIR(configuration="fourier_order_zigzag", **TINY).eval()
    # Copy the common pretrained carrier state, omitting arm markers and the
    # scan-only parameters. This mirrors transfer from the common checkpoint.
    common = {key: value for key, value in control.state_dict().items()
              if key not in MARKERS}
    scan.load_state_dict(common, strict=False)
    assert all(float(getattr(scan, f"fre{i}").frequency_refine.scan_gain.detach()) == 0.
               for i in (1, 2, 3))
    x = torch.randn(1, 3, 32, 40)
    with torch.no_grad():
        torch.testing.assert_close(scan(x), control(x), rtol=0, atol=0)


def test_ordered_spectrum_mixer_is_differentiable_and_real_valued():
    torch.manual_seed(3)
    mixer = FourierOrderMixer(8, hidden=4, order="zigzag")
    x = torch.randn(2, 8, 7, 10, requires_grad=True)
    y = mixer(x)
    assert y.shape == x.shape and y.is_floating_point()
    assert torch.isfinite(y).all()
    (y.square().mean()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert mixer.scan.weight_ih_l0.grad is not None


def test_orderings_are_permutations_and_not_identical():
    h, w = 8, 10
    raster = _order_indices(h, w, "raster")
    zigzag = _order_indices(h, w, "zigzag")
    shuffled = _order_indices(h, w, "shuffle")
    target = set(range(h * w))
    assert set(raster) == set(zigzag) == set(shuffled) == target
    assert raster != zigzag and zigzag != shuffled


def test_native_checkpoint_is_arm_scoped():
    scan = AdaIR(configuration="fourier_order_zigzag", **TINY)
    control = AdaIR(configuration="fourier_order_control", **TINY)
    with pytest.raises(RuntimeError, match="arm mismatch"):
        scan.load_state_dict(control.state_dict(), strict=True)
