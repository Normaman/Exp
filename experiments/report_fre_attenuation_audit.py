"""Read completed Fre audit, summarize preservation/removal and scale caveats."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from evaluate_experiment import clean_state_dict
from utils.evaluation_progress import atomic_json, file_digest


def run(directory):
    completed = json.loads((directory/'complete.json').read_text())
    if not completed['complete']:
        raise RuntimeError('Wait for the seven-configuration audit to finish')
    manifest = json.loads((directory/'manifest.json').read_text())
    progress = json.loads((directory/'progress.json').read_text())
    summary = json.loads((directory/'summary.json').read_text())
    rows = progress['records']
    if file_digest(manifest['checkpoint']) != manifest['checkpoint_sha256']:
        raise RuntimeError('Audit checkpoint changed')
    state = clean_state_dict(torch.load(manifest['checkpoint'],map_location='cpu',weights_only=False,mmap=True))
    scales = {}
    for name in ('fre1','fre2','fre3'):
        p1,p2 = state[name+'.para1'].float(),state[name+'.para2'].float()
        scales[name] = dict(para1_mean=float(p1.mean()),para2_mean=float(p2.mean()),
            para2_min=float(p2.min()),para2_max=float(p2.max()),
            effective_para2_mean_alpha075=float((.25+.75*p2).mean()),
            effective_para2_mean_alpha05=float((.5+.5*p2).mean()))
    comparisons = []
    for row in summary:
        task,name = row['task'],row['configuration']
        selected = [r for r in rows if r['task']==task and r['configuration']==name]
        baseline = next(r for r in summary if r['task']==task and r['configuration']=='native')
        region = 'near_clean_structure' if task=='derain' else 'texture'
        metric = region+'_gradient_l1'
        def change(key):
            return 100*(row[key]/baseline[key]-1) if baseline.get(key) else None
        item = dict(task=task,configuration=name,psnr=row['psnr'],ssim=row['ssim'],
            delta_psnr=row['delta_native_psnr'],descriptor_region=region,
            structure_error_change_percent=change(metric),
            residual_error_change_percent=change('rain_affected_mse' if task=='derain' else 'flat_mse'),
            structure_better_images=sum(r[f'delta_native_{metric}']<0 for r in selected),
            structure_and_psnr_better_images=sum(r[f'delta_native_{metric}']<0 and r['delta_native_psnr']>0 for r in selected),
            psnr_better_images=sum(r['delta_native_psnr']>0 for r in selected),count=len(selected),
            psnr_ci95=[row['ci95_low'],row['ci95_high']])
        comparisons.append(item)
    native_rain = [r for r in rows if r['task']=='derain' and r['configuration']=='native']
    damage = dict(images=len(native_rain),
        valid_images=sum(r['near_clean_structure_pixels']>0 for r in native_rain),
        introduced_gradient_error_images=sum(r['delta_input_near_clean_structure_gradient_l1']>0
            for r in native_rain if r['delta_input_near_clean_structure_gradient_l1'] is not None),
        input_gradient_l1=float(np.mean([r['near_clean_structure_gradient_l1']-r['delta_input_near_clean_structure_gradient_l1'] for r in native_rain])),
        output_gradient_l1=float(np.mean([r['near_clean_structure_gradient_l1'] for r in native_rain])),
        mask_fraction_mean=float(np.mean([r['near_clean_structure_fraction'] for r in native_rain])))
    report = dict(comparisons=comparisons,native_rain_preservation=damage,learned_scales=scales,
        interpretation=['Whole-module interpolation changes BOTH aggregation and native learned feature scaling.',
          'The effective direct feature coefficient is (1-alpha)+alpha*para2, not alpha*para2.',
          'Large PSNR drops do not identify the origin of background damage or disprove replacement/loss research.',
          'Structure error and affected/flat MSE must be interpreted jointly; masks are diagnostic proxies.',
          'These are held-out training-source images, not standard benchmark/test scores.'])
    atomic_json(directory/'interpretation.json',report)
    lines = ['# Seven-configuration Fre diagnostic','',
        f'Completed {completed["images"]} held-out images, seven configurations each. No training.',
        '', '| Task | Configuration | PSNR | SSIM | Delta PSNR | Structure error % | Residual/flat MSE % |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in comparisons:
        lines.append(f'| {r["task"]} | {r["configuration"]} | {r["psnr"]:.4f} | {r["ssim"]:.6f} | '
            f'{r["delta_psnr"]:+.4f} | {r["structure_error_change_percent"]:+.2f} | {r["residual_error_change_percent"]:+.2f} |')
    lines += ['', 'Percentages are relative to native; lower error is better. Rain structure=near-clean GT structure; '
              'noise structure=GT texture. Residual/flat MSE is a proxy, not isolated artifact energy.', '',
              '## Native rain preservation','',json.dumps(damage,indent=2),'',
              '## Feature scaling caveat','',
              'Fre output is para1*A + para2*y. Interpolation changes it to '
              'alpha*para1*A + ((1-alpha)+alpha*para2)*y. '
              'Small learned para2 therefore makes alpha0.75/0.5 a large feature-distribution intervention.', '',
              '| Scale | Native para2 mean | Effective mean at 0.75 | Effective mean at 0.5 |',
              '| --- | ---: | ---: | ---: |']
    for name,r in scales.items():
        lines.append(f'| {name} | {r["para2_mean"]:.6f} | {r["effective_para2_mean_alpha075"]:.6f} | {r["effective_para2_mean_alpha05"]:.6f} |')
    lines += ['', *report['interpretation']]
    (directory/'report.md').write_text('\n'.join(lines)+'\n')
    # Two fixed illustrative rain ROIs, all seven configurations, no manual picking.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    examples = sorted((directory/'images/derain').iterdir())
    if examples:
        names = ['input','target','native','fre1_alpha0.75','fre1_alpha0.5',
                 'fre2_alpha0.75','fre2_alpha0.5','fre3_alpha0.75','fre3_alpha0.5']
        fig,axes = plt.subplots(len(examples),len(names),figsize=(18,2.8*len(examples)),squeeze=False)
        for i,example in enumerate(examples):
            for j,name in enumerate(names):
                axes[i,j].imshow(np.array(Image.open(example/f'{name}-roi.png')))
                axes[i,j].axis('off');axes[i,j].set_title(name,fontsize=9)
            axes[i,0].set_ylabel(example.name)
        fig.suptitle('Fixed input/GT-selected rain ROIs; sensitivity interventions, not trained models',fontsize=11)
        fig.tight_layout();fig.savefig(directory/'rain_roi_comparison.png',dpi=160);plt.close(fig)
    print('\n'.join(lines))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    run(parser.parse_args().directory)
