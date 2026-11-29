import torch

from net.model_cart import AdaIR as CartAdaIR
from net.model_original import AdaIR as OriginalAdaIR


def _kwargs():
    return {
        "dim": 8,
        "num_blocks": [1, 1, 1, 1],
        "num_refinement_blocks": 1,
        "heads": [1, 1, 2, 4],
    }


def _load_original(model, original):
    result = model.load_state_dict(original.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert all(
        key.startswith(model.allowed_missing_from_original())
        for key in result.missing_keys
    )


def test_cart_variants_load_original_weights_and_zero_gates_start_identically():
    torch.manual_seed(1)
    original = OriginalAdaIR(**_kwargs()).eval()
    mask = CartAdaIR(**_kwargs(), conditioning="mask").eval()
    task = CartAdaIR(**_kwargs(), conditioning="task").eval()
    full = CartAdaIR(**_kwargs(), conditioning="full").eval()
    for model in (mask, task, full):
        _load_original(model, original)

    image = torch.randn(1, 3, 32, 48)
    with torch.no_grad():
        output_mask = mask(image)
        output_task = task(image)
        output_full = full(image)
    torch.testing.assert_close(output_task, output_mask)
    torch.testing.assert_close(output_full, output_mask)


def test_soft_band_masks_are_nonempty_and_cutoffs_receive_gradients():
    model = CartAdaIR(**_kwargs(), conditioning="mask").train()
    model.fre1.para1.data.fill_(1.0)
    image = torch.randn(1, 3, 32, 48)
    output = model(image)
    stats = model.adapter_diagnostics()
    assert all(stats[f"cart_low_mask_fraction_level{i}"].item() > 0 for i in (1, 2, 3))
    output.abs().mean().backward()
    assert model.fre1.band_cutoff[-1].weight.grad is not None
    assert model.fre1.band_cutoff[-1].weight.grad.norm() > 0


def test_task_and_local_modulation_receive_reconstruction_and_task_gradients():
    model = CartAdaIR(**_kwargs(), conditioning="full").train()
    for module in (model.fre1, model.fre2, model.fre3):
        module.para1.data.fill_(1.0)
    image = torch.randn(2, 3, 32, 48)
    target = torch.tensor([0, 3])
    output = model(image)
    task_loss = torch.nn.functional.cross_entropy(model.latest_task_logits, target)
    loss = output.abs().mean() + 0.01 * task_loss
    loss.backward()

    assert model.task_classifier.weight.grad is not None
    assert model.fre1.task_modulator.weight.grad is not None
    assert model.fre1.local_modulator[-1].weight.grad is not None
