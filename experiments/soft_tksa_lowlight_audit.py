"""Inference-only paired intervention on trained TKSA; no checkpoint writes."""
import argparse
from contextlib import contextmanager, nullcontext
import csv
import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

from evaluate_experiment import clean_state_dict
from experiments.soft_tksa.runtime import register, source_digest
from experiments.spatial_path_audit import bootstrap_mean, metric_values, state_digest
from train_experiment import build_parser
from utils.dataset_utils import AdaIRTrainDataset
from utils.evaluation_progress import atomic_json, file_digest
from utils.model_factory import build_model


@contextmanager
def dense_relations(layer):
    """Change only masking/mixing, keeping the native QKV and FP32 softmax path."""
    if layer.training or layer.get_parameter('mixture_logits').requires_grad:
        raise RuntimeError('Use a frozen eval model')
    existed = 'attention_weights' in layer.__dict__
    original = layer.attention_weights
    def weights(self, logits):
        with torch.autocast(device_type=logits.device.type, enabled=False):
            return logits.float().softmax(-1)
    try:
        layer.attention_weights = MethodType(weights, layer)
        yield
    finally:
        if existed:
            layer.attention_weights = original
        else:
            del layer.attention_weights


def errors(prediction, target):
    result = metric_values(prediction, target)
    p = prediction.float().clamp(0, 1)
    t = target.float()
    coefficients = t.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)
    yp, yt = (p * coefficients).sum(1), (t * coefficients).sum(1)
    result.update(luminance_bias=float((yp-yt).mean()),
                  luminance_mae=float((yp-yt).abs().mean()),
                  rgb_mean_bias_abs=float((p-t).mean((0, 2, 3)).abs().mean()))
    chroma_p, chroma_t = p-yp[:, None], t-yt[:, None]
    result['chroma_mae'] = float((chroma_p-chroma_t).abs().mean())
    dark = yt < .2  # GT-defined region shared by all modes; not a noise estimator.
    result['dark_fraction'] = float(dark.float().mean())
    result['dark_mse'] = float((p-t).square().mean(1)[dark].mean()) if dark.any() else None
    low = lambda x: F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode='reflect'), 5, 1)
    lp, lt = low(p), low(t)
    result['lowpass_mse'] = float((lp-lt).square().mean())
    result['highpass_mse'] = float(((p-lp)-(t-lt)).square().mean())
    return result


def write_rows(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError('Use a fresh output directory')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this full audit')
    torch.set_num_threads(2)
    torch.manual_seed(20261013)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    register()
    payload = torch.load(args.ckpt, map_location='cpu', weights_only=False, mmap=True)
    cfg = payload['hyper_parameters']['joint_configuration']
    if cfg['source_sha256'] != source_digest():
        raise RuntimeError('Training source changed')
    net = build_model(payload['hyper_parameters']['model_variant'])
    net.load_state_dict(clean_state_dict(payload), strict=True)
    net.eval().requires_grad_(False).cuda()
    layer = net.decoder_level1[2].attn
    if layer._progress != 1.:
        raise RuntimeError('Expected full sparse attention')
    official = build_model('original')
    official.load_state_dict(clean_state_dict(torch.load(cfg['official_checkpoint'],
        map_location='cpu', weights_only=False, mmap=True)), strict=True)
    official.eval().requires_grad_(False).cuda()
    before = state_digest(net.state_dict())
    options = build_parser().parse_args([])
    options.seed, options.patch_size = cfg['seed'], cfg['patch_size']
    options.validation_fraction, options.dataset_split = .1, 'validation'
    options.de_type = ['enhance']
    dataset = AdaIRTrainDataset(options)
    indices = sorted(range(len(dataset)), key=lambda i: str(dataset.sample_ids[i]['clean_id']))
    args.output.mkdir(parents=True)
    manifest = dict(status='running',checkpoint=str(args.ckpt.resolve()),
        checkpoint_sha256=file_digest(args.ckpt), official_sha256=file_digest(cfg['official_checkpoint']),
        source_sha256=source_digest(), epoch=int(payload['epoch'])+1,
        samples=[str(dataset.sample_ids[i]['clean_id']) for i in indices],
        crop=options.patch_size, precision=['bf16','fp32'], tf32=False,
        intervention='Same trained QKV/temperature/projection; replace TopK mixture by dense FP32 softmax',
        note='Fixed selection validation, not test set; transient inference intervention, not retrained architecture. Dark GT luminance <0.2; highpass errors are not isolated noise.')
    atomic_json(args.output/'manifest.json', manifest)
    rows = []
    for precision in ('bf16', 'fp32'):
        for position, i in enumerate(indices):
            _, degraded, target = dataset[i]
            x, y = degraded[None].cuda(), target[None].cuda()
            for mode in ('official','native','dense'):
                with (dense_relations(layer) if mode=='dense' else nullcontext()):
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision=='bf16'):
                        restored = (official if mode=='official' else net)(x)
                rows.append(dict(precision=precision, mode=mode,
                    sample=str(dataset.sample_ids[i]['clean_id']), **errors(restored, y)))
            if (position+1)%8==0 or position+1==len(indices):
                write_rows(args.output/'per_image.csv', rows)
                print(f'{precision}: {position+1}/{len(indices)} images, 3 modes', flush=True)
    if before != state_digest(net.state_dict()) or 'attention_weights' in layer.__dict__:
        raise RuntimeError('Intervention changed persistent state or was not restored')
    summary = {}
    for precision in ('bf16','fp32'):
        grouped = {mode:[r for r in rows if r['precision']==precision and r['mode']==mode]
                   for mode in ('official','native','dense')}
        means = {mode:{key:float(np.mean([r[key] for r in rr if r[key] is not None]))
                       for key in rr[0] if key not in ('precision','mode','sample')
                       and any(r[key] is not None for r in rr)} for mode,rr in grouped.items()}
        differences = [d['psnr']-n['psnr'] for d,n in zip(grouped['dense'],grouped['native'])]
        summary[precision] = dict(means=means,
            dense_minus_native_psnr=bootstrap_mean(differences,manifest['samples'],4000,20261025),
            improved_images=sum(d>0 for d in differences), total_images=len(differences),
            state_unchanged=True)
    atomic_json(args.output/'summary.json', summary)
    manifest.update(status='complete',state_unchanged=True)
    atomic_json(args.output/'manifest.json',manifest)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
