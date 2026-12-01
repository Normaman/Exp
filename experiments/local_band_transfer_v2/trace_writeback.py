"""Small paired trace: local correction -> old tail CA -> scaled Fre output.

Read-only, FP32, individual-scale interventions. Directional local gains are
not architecture-independent conditioning numbers or proof of a faulty tail.
"""
import argparse
from contextlib import contextmanager
import gc
from pathlib import Path
import types

import torch

from .diagnose import (LEVELS, examples, image_metrics, intervention, make_dataset,
                       select_indices, write_csv)
from utils.evaluation_progress import atomic_json, file_digest


@contextmanager
def capture(model):
    records, handles, restores = {}, [], []
    try:
        for level in LEVELS:
            fre = getattr(model, level)
            records[level] = {}
            refine = fre.frequency_refine
            old = refine.forward_with_context
            existed, previous = "forward_with_context" in refine.__dict__, refine.__dict__.get("forward_with_context")
            def restore(m=refine, e=existed, p=previous):
                if e: m.forward_with_context = p
                else: m.__dict__.pop("forward_with_context", None)
            restores.append(restore)
            def call(m, low, high, *, image, restoration, old=old, level=level):
                out = old(low, high, image=image, restoration=restoration)
                records[level].update(input=restoration.detach().float().cpu().clone(),
                                      aggregate=out.detach().float().cpu().clone())
                return out
            refine.forward_with_context = types.MethodType(call, refine)
            def tail(m, inputs, output, level=level):
                records[level]["tail"] = output.detach().float().cpu().clone()
            def end(m, inputs, output, level=level):
                records[level]["fre_output"] = output.detach().float().cpu().clone()
            handles.append(fre.channel_cross_agg.register_forward_hook(tail))
            handles.append(fre.register_forward_hook(end))
        yield records
    finally:
        for h in reversed(handles): h.remove()
        for restore in reversed(restores): restore()


def rms(x):
    return float(x.square().mean().sqrt())


@torch.inference_mode()
def main():
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--test-root", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    torch.set_num_threads(2)
    torch.manual_seed(6132026)
    cfg = json.loads(args.config.read_text())
    digest = file_digest(args.ckpt)
    saved = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    from utils.model_factory import build_model
    net = build_model(saved["hyper_parameters"]["model_variant"], decoder=True)
    net.load_state_dict({k.removeprefix("net."):v for k,v in saved["state_dict"].items()}, strict=True)
    epoch = saved["epoch"] + 1
    del saved; gc.collect()
    net.eval().requires_grad_(False)
    initial = {k:v.clone() for k,v in net.state_dict().items()}
    data = make_dataset(cfg["source_recipe"], "validation")
    samples = []
    for index in select_indices(data.sample_ids, [1,3], 1, 6132026):
        _, x, y = data[index]
        samples.append((str(data.sample_ids[index]["clean_id"]), x[None], y[None]))
    for meta,x,y in examples(args.test_root):
        if meta["image"] == "24": samples.append(("historical_image24", x, y))
    args.output.mkdir(parents=True)
    rows = []
    for image, x, y in samples:
        with intervention(net), capture(net) as native_features:
            native = net(x).float()
        baseline = image_metrics(x, y, native, native)
        for level in LEVELS:
            reference = native_features[level]
            for mode in ("no_wavelet", "zero_messages"):
                with intervention(net, mode, (level,)), capture(net) as changed_features:
                    changed = net(x).float()
                feature = changed_features[level]
                if not torch.equal(reference["input"], feature["input"]):
                    raise RuntimeError("Single-scale intervention changed its upstream input")
                record = dict(image=image, scale=level, mode=mode,
                    native_correction_rms=rms(reference["aggregate"]-reference["input"]),
                    aggregate_change_rms=rms(feature["aggregate"]-reference["aggregate"]),
                    tail_change_rms=rms(feature["tail"]-reference["tail"]),
                    fre_output_change_rms=rms(feature["fre_output"]-reference["fre_output"]),
                    final_output_change_rms=rms(changed-native),
                    delta_psnr=image_metrics(x,y,changed,native)["psnr"]-baseline["psnr"])
                rows.append(record)
                write_csv(args.output/"trace.csv", rows)
                print("TRACE", image, level, mode, record, flush=True)
    assert all(torch.equal(initial[k],v) for k,v in net.state_dict().items())
    assert file_digest(args.ckpt) == digest
    atomic_json(args.output/"complete.json", dict(status="complete", checkpoint_sha256=digest,
        epoch=epoch, model_state_unchanged=True, optimizer_steps=0, records=rows,
        source_sha256=file_digest(__file__), caveat="Single-scale OOD sensitivity on only 3 images; local directional gains, not causal fault attribution"))


if __name__ == "__main__": main()
