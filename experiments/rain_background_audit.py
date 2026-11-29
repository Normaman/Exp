"""CPU-only audit of saved Rain100L outputs; no training or checkpoint changes.

Near-clean pixels are defined from the paired input/GT difference. Erosion
requires the whole 3x3 neighbourhood to be near-clean; GT gradient magnitude
then selects structural pixels. These are diagnostic proxies, not semantic
rain/texture labels. Metrics use saved 8-bit PNGs, not the benchmark floats.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / 'experiment_results/official_msfn/official-msfn-v1-b2/evaluations/original_exact/official--derain_rain100l/per_image_metrics.csv'
CURRENT = ROOT / 'experiment_results/soft_tksa_epoch40_test_20261025/per_image_metrics.csv'


def read_image(path):
    return np.array(Image.open(path).convert('RGB'), dtype=np.float32) / 255.


def align(image, shape):
    h, w = shape[:2]
    dh, dw = image.shape[0]-h, image.shape[1]-w
    if not (0 <= dh < 16 and 0 <= dw < 16):
        raise ValueError('Unexpected evaluation crop or mismatched image size')
    return image[dh//2:dh//2+h, dw//2:dw//2+w]


def fields(degraded, target, restored, threshold):
    if degraded.shape != target.shape or restored.shape != target.shape:
        raise ValueError('Image shapes differ')
    gy, gx = np.gradient(target.mean(-1))
    magnitude = np.hypot(gx, gy)
    near_clean = binary_erosion(np.max(np.abs(degraded-target), axis=-1) <= threshold/255.,
                               structure=np.ones((3, 3), dtype=bool), border_value=0)
    structural = magnitude > np.quantile(magnitude, .75)
    protected = near_clean & structural
    mse = np.mean((restored-target)**2, axis=-1)
    input_mse = np.mean((degraded-target)**2, axis=-1)
    error = restored-target
    gradient_error = (np.gradient(error, axis=0)**2 + np.gradient(error, axis=1)**2).mean(-1)
    def mean(values, mask):
        return float(values[mask].mean()) if mask.any() else None
    return dict(near_clean_fraction=float(near_clean.mean()),
                structural_near_clean_pixels=int(protected.sum()),
                input_background_mse=mean(input_mse, protected),
                restored_background_mse=mean(mse, protected),
                background_gradient_error=mean(gradient_error, protected),
                whole_mse=float(mse.mean())), protected


def plot_case(path, name, degraded, target, official, current, mask,current_label='Soft + TKSA epoch 40'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Fixed illustrative regions, not regions selected by model error.
    regions = {'24.png': (190, 25, 310, 170), '74.png': (5, 193, 225, 242)}
    x0, y0, x1, y1 = regions[name]
    panels = [degraded, target, official, current, mask]
    titles = ['Rainy input', 'Clean target', 'Official AdaIR', current_label, 'Near-clean structure mask']
    fig, axes = plt.subplots(2, 5, figsize=(16, 8))
    for j, (value, title) in enumerate(zip(panels, titles)):
        axes[0,j].imshow(value, cmap='gray' if j==4 else None)
        axes[0,j].set_title(title)
        axes[1,j].imshow(value[y0:y1,x0:x1], cmap='gray' if j==4 else None,
                         interpolation='nearest')
        for ax in axes[:,j]: ax.axis('off')
    fig.suptitle(f'{name}: full image and fixed background crop; mask uses paired GT (diagnosis only)')
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-csv',type=Path,default=OFFICIAL)
    parser.add_argument('--current-csv',type=Path,default=CURRENT)
    parser.add_argument('--current-name',default='epoch40')
    parser.add_argument('--current-label',default='Soft + TKSA epoch 40')
    parser.add_argument('--output',type=Path,default=ROOT/'experiment_results/rain_background_audit/official-24-74')
    args=parser.parse_args()
    official=list(csv.DictReader(args.official_csv.open()))
    current={Path(r['input']).name:r for r in csv.DictReader(args.current_csv.open())
             if r['dataset']=='derain_rain100l'}
    args.output.mkdir(parents=True,exist_ok=True)
    records=[]; examples={}
    for row in official:
        if row['dataset']!='derain_rain100l': continue
        name=Path(row['input']).name;other=current[name]
        if any(Path(row[k]).resolve()!=Path(other[k]).resolve() for k in ('input','target')):
            raise ValueError(f'Unpaired comparison: {name}')
        restored=read_image(row['restored']);changed=read_image(other['restored'])
        target=align(read_image(row['target']),restored.shape)
        degraded=align(read_image(row['input']),restored.shape)
        for threshold in (1,2,4):
            for model,image in [('official',restored),(args.current_name,changed)]:
                values,mask=fields(degraded,target,image,threshold)
                records.append(dict(image=name,model=model,threshold_255=threshold,**values))
                if name in ('24.png','74.png') and threshold==2 and model=='official':
                    plot_case(args.output/f'{Path(name).stem}-comparison.png',name,degraded,target,
                              restored,changed,mask,args.current_label)
        if name in ('24.png','74.png'):
            examples[name]={label:{k:float(r[k]) for k in ('psnr','ssim')}
                            for label,r in [('official',row),(args.current_name,other)]}
    with (args.output/'per_image_background.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    groups=[]
    for threshold in (1,2,4):
        for model in ('official',args.current_name):
            selected=[r for r in records if r['model']==model and r['threshold_255']==threshold
                      and r['restored_background_mse'] is not None]
            groups.append(dict(model=model,threshold_255=threshold,num_images=len(selected),
                background_mse_mean=float(np.mean([r['restored_background_mse'] for r in selected])),
                input_background_mse_mean=float(np.mean([r['input_background_mse'] for r in selected])),
                background_gradient_error_mean=float(np.mean([r['background_gradient_error'] for r in selected]))))
    report=dict(examples=examples,groups=groups,
        notes=['Saved PNG proxy metrics; benchmark PSNR/SSIM are read from the original CSVs.',
               'Threshold sensitivity: max RGB input/GT difference <=1,2,4 /255, full 3x3 neighbourhood.',
               'Structure: GT gradient above the per-image 75th percentile.',
               'Test images 24 and 74 are illustrative diagnostics, never training/selection samples.',
               'Output damage does not identify its causal network stage or module.'])
    (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2));print('Saved:',args.output)


if __name__=='__main__': main()
