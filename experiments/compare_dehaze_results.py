"""Paired complete500-image SOTS comparison; no inference or model updates."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from utils.evaluation_progress import atomic_json,protocol_digest


def load(directory):
    manifest=json.loads((directory/'evaluation_manifest.json').read_text())
    completion=json.loads((directory/'evaluation_complete.json').read_text())
    if completion['protocol_sha256']!=protocol_digest(manifest):
        raise RuntimeError('Evaluation completion/manifest differs')
    rows=[r for r in csv.DictReader((directory/'per_image_metrics.csv').open()) if r['dataset']=='dehaze_sots']
    if len(rows)!=500 or len({r['input'] for r in rows})!=500:
        raise RuntimeError('Require all500 unique SOTS input images, not a partial/sample result')
    def tile(m):
        tasks=m.get('tile_tasks')
        return m['tile_size'] if tasks is None or 'dehaze' in tasks else 0
    protocol={k:manifest[k] for k in ('source_sha256','amp','rgb','crop_base','cpu')}
    protocol['effective_dehaze_tile']=tile(manifest)
    return manifest,protocol,{r['input']:r for r in rows}


def run(args):
    manifest,protocol,current=load(args.current)
    results=[]
    records=[]
    for label,directory in [('source',args.source),('soft_tksa',args.soft)]:
        reference,recipe,baseline=load(directory)
        if protocol!=recipe or current.keys()!=baseline.keys():
            raise RuntimeError('Inference protocol or input inventory differs: '+label)
        keys=sorted(current)
        if any(current[k]['target']!=baseline[k]['target'] for k in keys):
            raise RuntimeError('GT pairings differ')
        deltas=np.array([float(current[k]['psnr'])-float(baseline[k]['psnr']) for k in keys])
        ssim_deltas=np.array([float(current[k]['ssim'])-float(baseline[k]['ssim']) for k in keys])
        # Cluster-bootstrap target scenes: repeated haze strengths of one GT
        # are not counted as independent scenes. Preserve per-image mean.
        scenes=sorted({current[k]['target'] for k in keys})
        groups=[[i for i,k in enumerate(keys) if current[k]['target']==s] for s in scenes]
        totals=np.array([deltas[g].sum() for g in groups]);counts=np.array([len(g) for g in groups])
        rng=np.random.default_rng(20261112)
        draws=rng.integers(len(scenes),size=(5000,len(scenes)))
        samples=totals[draws].sum(1)/counts[draws].sum(1)
        result=dict(reference=label,directory=str(directory),num_images=500,independent_targets=len(scenes),
            reference_checkpoint_sha256=reference['checkpoint_sha256'],
            reference_psnr=float(np.mean([float(baseline[k]['psnr']) for k in keys])),
            reference_ssim=float(np.mean([float(baseline[k]['ssim']) for k in keys])),
            current_psnr=float(np.mean([float(current[k]['psnr']) for k in keys])),
            current_ssim=float(np.mean([float(current[k]['ssim']) for k in keys])),
            mean_delta_psnr=float(deltas.mean()),median_delta_psnr=float(np.median(deltas)),
            mean_delta_ssim=float(ssim_deltas.mean()),wins=int((deltas>0).sum()),losses=int((deltas<0).sum()),
            wins_over_01dB=int((deltas>.1).sum()),losses_over_01dB=int((deltas<-.1).sum()),
            psnr_delta_ci95=list(map(float,np.quantile(samples,[.025,.975]))))
        results.append(result)
        records.extend(dict(reference=label,input=k,target=current[k]['target'],
            psnr=float(current[k]['psnr']),reference_psnr=float(baseline[k]['psnr']),
            delta_psnr=float(deltas[i]),ssim=float(current[k]['ssim']),
            reference_ssim=float(baseline[k]['ssim']),delta_ssim=float(ssim_deltas[i])) for i,k in enumerate(keys))
    report=dict(current_directory=str(args.current),checkpoint_sha256=manifest['checkpoint_sha256'],
        inference_protocol=protocol,comparisons=results,
        interpretation=['Complete standard SOTS test, RGB FP32, no dehaze tiling; not crop/full validation.',
            'source is the exact L2-Star epoch25 initialization; current uses15 additional L1-only epochs.',
            'Any current/source gain is continued-training gain, NOT evidence for FFT/FFL/structure loss.',
            'Bootstrap covers test-scene sampling variation, not training-seed uncertainty.'])
    atomic_json(args.current/'continuation_comparison.json',report)
    with (args.current/'paired_continuation_comparison.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    lines=['# Full SOTS500: L1 continuation','',
        '| Model | PSNR | SSIM | Delta vs current initialization |',
        '| --- | ---: | ---: | ---: |']
    source=next(r for r in results if r['reference']=='source')
    soft=next(r for r in results if r['reference']=='soft_tksa')
    lines += [f'| Soft+TKSA epoch40 | {soft["reference_psnr"]:.6f} | {soft["reference_ssim"]:.8f} | {soft["reference_psnr"]-source["reference_psnr"]:+.6f} |',
        f'| L2-Star epoch25: initialization | {source["reference_psnr"]:.6f} | {source["reference_ssim"]:.8f} | 0 |',
        f'| Same model +15 L1-only epochs | {source["current_psnr"]:.6f} | {source["current_ssim"]:.8f} | {source["mean_delta_psnr"]:+.6f} |',
        '',f'Against initialization: {source["wins"]}/500 images improve, {source["losses"]}/500 worsen; '
        f'median delta {source["median_delta_psnr"]:+.6f}dB, scene-bootstrap95% interval {source["psnr_delta_ci95"]}.','',
        *report['interpretation']]
    (args.current/'continuation_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--current',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('experiment_results/star_encoder_selected/star-transfer-selected-v1/evaluations/cart_ablation_star_encoder_transfer_l2_joint/l2_joint-best-epoch025-full-test'))
    p.add_argument('--soft',type=Path,default=Path('experiment_results/soft_tksa_epoch40_test_20261025/evaluations/cart_ablation_soft_tksa_soft/standard-full'))
    run(p.parse_args())
