"""CPU-only comparison of completed rain/noise tests and saved background PNGs.

Benchmark metrics remain the original FP32 evaluation CSV values. PNG region
errors are explicitly diagnostic proxies; masks/ROIs are fixed by input/GT.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from experiments.rain_background_audit import read_image,align,fields
from utils.evaluation_progress import atomic_json,protocol_digest


def read(directory):
    manifest=json.loads((directory/'evaluation_manifest.json').read_text())
    complete=json.loads((directory/'evaluation_complete.json').read_text())
    rows=list(csv.DictReader((directory/'per_image_metrics.csv').open()))
    if complete['num_images']!=len(rows) or complete['protocol_sha256']!=protocol_digest(manifest):
        raise RuntimeError('Incomplete or changed evaluation: '+str(directory))
    return manifest,{(r['dataset'],r['input']):r for r in rows}


def save_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run(args):
    current_manifest,current=read(args.current)
    datasets={'denoise_bsd68_sigma25':68,'derain_rain100l':100}
    models={};manifests={}
    for name,directory in [('source',args.source),('ffl',args.ffl),('structure',args.current)]:
        manifest,rows=read(directory)
        for key in ('source_sha256','amp','crop_base','rgb','cpu','seed'):
            if manifest[key]!=current_manifest[key]:raise RuntimeError('Common protocol differs: '+key)
        for task in ('denoise','derain'):
            tile=manifest['tile_size'] if manifest['tile_tasks'] is None or task in manifest['tile_tasks'] else 0
            if tile:raise RuntimeError('Expected whole-image rain/noise inference')
        selected={k:v for k,v in rows.items() if k[0] in datasets}
        for dataset,count in datasets.items():
            if sum(k[0]==dataset for k in selected)!=count:raise RuntimeError('Missing complete rain/noise condition')
        if models and selected.keys()!=models['source'].keys():raise RuntimeError('Input inventories differ')
        models[name]=selected;manifests[name]=manifest
    metrics=[]
    for name,rows in models.items():
        for dataset in datasets:
            keys=[k for k in rows if k[0]==dataset]
            for k in keys:
                if rows[k]['target']!=models['source'][k]['target']:raise RuntimeError('GT mismatch')
            deltas=[float(rows[k]['psnr'])-float(models['source'][k]['psnr']) for k in keys]
            metrics.append(dict(model=name,dataset=dataset,num_images=len(keys),
                psnr=float(np.mean([float(rows[k]['psnr']) for k in keys])),
                ssim=float(np.mean([float(rows[k]['ssim']) for k in keys])),
                delta_source_psnr=float(np.mean(deltas)),wins_source=int(sum(v>0 for v in deltas))))
    region_records=[];examples={}
    for key,row in models['source'].items():
        if key[0]!='derain_rain100l':continue
        image_name=Path(row['input']).name
        images={name:read_image(rows[key]['restored']) for name,rows in models.items()}
        target=align(read_image(row['target']),images['source'].shape)
        degraded=align(read_image(row['input']),target.shape)
        for threshold in (1,2,4):
            for name,image in images.items():
                values,mask=fields(degraded,target,image,threshold)
                region_records.append(dict(image=image_name,model=name,threshold_255=threshold,**values))
                if threshold==2 and image_name in ('24.png','74.png'):
                    if image_name not in examples:examples[image_name]=dict(input=degraded,target=target,mask=mask)
                    examples[image_name][name]=image
    regions=[]
    for threshold in (1,2,4):
        source={r['image']:r for r in region_records if r['model']=='source' and r['threshold_255']==threshold}
        for name in models:
            selected=[r for r in region_records if r['model']==name and r['threshold_255']==threshold
                      and r['restored_background_mse'] is not None]
            group=dict(model=name,threshold_255=threshold,num_images=len(selected))
            for key in ('restored_background_mse','background_gradient_error'):
                value=float(np.mean([r[key] for r in selected]))
                base=float(np.mean([source[r['image']][key] for r in selected]))
                group[key]=value;group[key+'_change_percent']=100*(value/base-1)
                group[key+'_improved_images']=sum(r[key]<source[r['image']][key] for r in selected)
            regions.append(group)
    cases=[]
    for filename in ('24.png','74.png'):
        for name,rows in models.items():
            row=next(v for k,v in rows.items() if k[0]=='derain_rain100l' and Path(v['input']).name==filename)
            cases.append(dict(image=filename,model=name,psnr=float(row['psnr']),ssim=float(row['ssim'])))
    output=args.current/'loss_comparison'
    output.mkdir(exist_ok=True)
    report=dict(benchmark_metrics=metrics,png_background_proxies=regions,cases=cases,
        checkpoint_hashes={k:v['checkpoint_sha256'] for k,v in manifests.items()},
        notes=['Benchmark PSNR/SSIM come from original float evaluation, not PNGs.',
            'Region metrics use saved8-bit RGB PNGs and input/GT-defined proxies; not semantic labels.',
            'Region means weight images equally; also report number of images improving.',
            'Fixed previously documented ROI24=(190,25,310,170),ROI74=(5,193,225,242).',
            'Source is native Star epoch25 initialization, NOT a same-budget L1 continuation control.',
            'No training, model changes, new inference, or checkpoint selection.'])
    atomic_json(output/'report.json',report)
    save_csv(output/'benchmark_metrics.csv',metrics)
    save_csv(output/'background_per_image.csv',region_records)
    save_csv(output/'background_summary.csv',regions)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    rois={'24.png':(190,25,310,170),'74.png':(5,193,225,242)}
    names=['input','target','source','ffl','structure']
    titles=['Rainy input','Clean GT','Star epoch25: initialization','L1 + FFL,10 new epochs','L1 + structure,10 new epochs']
    for filename,images in examples.items():
        x0,y0,x1,y1=rois[filename]
        fig,axes=plt.subplots(2,5,figsize=(16,8),gridspec_kw={'height_ratios':[1.4,1]})
        for j,(name,title) in enumerate(zip(names,titles)):
            value=images[name]
            axes[0,j].imshow(value);axes[0,j].set_title(title,fontsize=10)
            axes[0,j].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='red',linewidth=.8))
            axes[1,j].imshow(value[y0:y1,x0:x1],interpolation='nearest')
            if name in models:
                row=next(r for r in cases if r['model']==name and r['image']==filename)
                axes[1,j].set_title(f'Full-image PSNR {row["psnr"]:.4f}',fontsize=10)
            for ax in axes[:,j]:ax.axis('off')
        fig.suptitle(f'Rain100L {filename}: fixed background ROI; same full-image inference protocol')
        fig.tight_layout();fig.savefig(output/f'{Path(filename).stem}-comparison.png',dpi=180);plt.close(fig)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--current',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('experiment_results/star_encoder_selected/star-transfer-selected-v1/evaluations/cart_ablation_star_encoder_transfer_l2_joint/l2_joint-best-epoch025-full-test'))
    p.add_argument('--ffl',type=Path,default=Path('experiment_results/frequency_loss/loss-comparison-10ep-v1/evaluations/cart_ablation_star_encoder_transfer_l2_joint/focal-best-epoch010-full-test'))
    run(p.parse_args())
