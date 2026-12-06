"""CPU-safe official-load/forward/backward audit; NO optimizer updates."""
import argparse
import json
from pathlib import Path

import torch

from net.model_original import AdaIR as OriginalAdaIR
from train_experiment import load_model_weights
from .model import AdaIR, optimizer_groups
from .operators import ARMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-ckpt", type=Path, default=Path("ckpt/adair5d.ckpt"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--real-pairs", action="store_true", help="Also check one fixed real validation crop per task")
    args = parser.parse_args()
    torch.set_num_threads(2)
    state = load_model_weights(args.official_ckpt)
    reference = OriginalAdaIR().to(args.device).eval().requires_grad_(False)
    reference.load_state_dict(state, strict=True)
    records = {}
    for arm in ARMS:
        torch.manual_seed(20261203)
        net = AdaIR(configuration="afr_fre_" + arm).to(args.device)
        mismatch = net.load_state_dict(state, strict=False)
        for name, value in net.state_dict().items():
            if not name.startswith(("fre1.", "fre2.", "fre3.", "_afr_fre_")):
                torch.testing.assert_close(value.cpu(), state[name], rtol=0, atol=0)
        groups = optimizer_groups(net, 5e-6, 5e-5)
        image = torch.rand(1, 3, 32, 40, device=args.device)
        net.eval()
        native = net(image)
        if native.shape != image.shape or not torch.isfinite(native).all():
            raise RuntimeError("Bad forward")
        loss = (native - image * .8).square().mean()
        loss.backward()
        new_grads = {}
        for name, parameter in net.named_parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Missing/nonfinite gradient: {name}")
            if name.endswith(("afrm.mix.weight", "scb.qkv.weight", "scb.outputs.0.weight")):
                norm = float(parameter.grad.norm())
                if norm <= 0:
                    raise RuntimeError("Dead new path: " + name)
                new_grads[name] = norm
        net.zero_grad(set_to_none=True)
        with torch.inference_mode():
            changes = {}
            modes = ["off"] + (["no_recombination", "uniform_mix"] if arm != "scb" else []) + (
                ["no_compensation", "shuffle_encoder", "uniform_isa"] if arm != "afrm" else [])
            for mode in modes:
                net.set_intervention(mode)
                changes[mode] = float((net(image) - native.detach()).square().mean().sqrt())
            net.set_intervention("native")
            original_change = float((native.detach() - reference(image)).square().mean().sqrt())
        records[arm] = dict(parameters=sum(p.numel() for p in net.parameters()),
            new_parameters=sum(p.numel() for p in groups[1]["params"]),
            discarded_original_fre_tensors=len(net.discarded_official_fre_keys),
            missing_new_tensors=len(mismatch.missing_keys), new_gradient_norms=new_grads,
            intervention_output_change_rms=changes, initial_vs_official_output_rms=original_change)
        del net, native, loss
    real = []
    if args.real_pairs:
        from experiments.coherent_band_recovery.training import datasets
        from .run import parser as run_parser, recipe
        from train_experiment import batch_ssim
        options = run_parser().parse_args(["--init-ckpt", str(args.official_ckpt)])
        cfg = recipe(options, "full")
        _, validation = datasets(cfg)
        torch.manual_seed(cfg["seed"])
        net = AdaIR().to(args.device).eval().requires_grad_(False)
        net.load_state_dict(state, strict=False)
        seen = set()
        with torch.inference_mode():
            for i, sample in enumerate(validation.base.sample_ids):
                task = sample["de_type"]
                if task in seen:
                    continue
                metadata, image, target = validation[i]
                image, target = image[None].to(args.device), target[None].to(args.device)
                base, proposal = reference(image), net(image)
                scores = {}
                for label, value in (("official", base), ("proposal", proposal)):
                    bounded = value.clamp(0, 1)
                    scores[label] = dict(psnr=float(-10 * (bounded - target).square().mean().clamp_min(1e-12).log10()),
                        ssim=float(batch_ssim(bounded, target)[0]),
                        out_of_range_fraction=float(((value < 0) | (value > 1)).float().mean()),
                        unclipped_abs_max=float(value.abs().max()))
                real.append(dict(task=task, image=metadata[0], **scores,
                    delta_psnr=scores["proposal"]["psnr"] - scores["official"]["psnr"]))
                seen.add(task)
                print("INITIAL REAL-CROP CHECK " + json.dumps(real[-1]), flush=True)
                if seen == {1, 3, 4, 5, 6}:
                    break
    print(json.dumps(dict(status="implementation_checks_passed_NOT_performance_validation", optimizer_updates=0,
        device=args.device, arms=records, initial_real_crop_screen=real), indent=2))


if __name__ == "__main__":
    main()
