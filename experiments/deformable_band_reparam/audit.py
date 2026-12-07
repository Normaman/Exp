"""Full fixed train-side holdout identity audit ONLY; no optimizer/fitting."""
import argparse
import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import datasets, identity
from experiments.cross_band_kernel.run import verify_recipe
from train_experiment import load_model_weights, batch_ssim
from utils.evaluation_progress import atomic_json
from utils.dataset_utils import TASK_NAMES
from .model import AdaIR
from .run import directories


@torch.no_grad()
def initial_audit(cfg, device='cuda'):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state = load_model_weights(cfg['init_ckpt'])
    torch.manual_seed(cfg['seed'])
    net = AdaIR(configuration='deformable_band_reparam_' + cfg['arm'], source_state=state).to(device).eval()
    reference = Source().to(device).eval().requires_grad_(False)
    reference.load_state_dict(state, strict=True)
    del state
    _, validation = datasets(cfg)
    loader = DataLoader(validation, batch_size=1, num_workers=cfg['num_workers'], pin_memory=device=='cuda',
                        persistent_workers=cfg['num_workers'] > 0)
    maximum, count, tasks = 0., 0, {}
    for metadata, image, target in tqdm(loader, desc='Initial identity audit (NO training)', dynamic_ncols=True):
        image, target = image.to(device).float(), target.to(device).float()
        with torch.autocast(device_type=torch.device(device).type, enabled=False):
            raw, base = net(image), reference(image)
            error = float((raw-base).abs().max())
            if not torch.isfinite(raw).all() or error > cfg['initial_atol']:
                raise RuntimeError(f'Initialization identity failed: max_error={error}; NO training started')
            def score(value):
                value=value.clamp(0,1)
                return float(-10*(value-target).square().mean().clamp_min(1e-12).log10()),float(batch_ssim(value,target)[0])
            psnr,ssim=score(raw);bp,bs=score(base)
        maximum=max(maximum,error);count+=1
        task=TASK_NAMES[int(metadata[1][0])]
        row=tasks.setdefault(task,dict(count=0,psnr=0.,ssim=0.,base_psnr=0.,base_ssim=0.))
        for k,v in dict(count=1,psnr=psnr,ssim=ssim,base_psnr=bp,base_ssim=bs).items():row[k]+=v
    if set(tasks)!=set(cfg['tasks']):
        raise RuntimeError('Incomplete five-task identity audit')
    for row in tasks.values():
        n=row['count']
        for k in ('psnr','ssim','base_psnr','base_ssim'):row[k]/=n
        row['delta_psnr']=row['psnr']-row['base_psnr']
    report=dict(status='passed',recipe_sha256=identity(cfg),images=count,max_source_abs_error=maximum,
        atol=cfg['initial_atol'],tasks=tasks,optimizer_steps=0,functional_fitting=False,
        formal_training_started=False,kind='train-side holdout FP32, not public test')
    atomic_json(directories(cfg)[0]/'initial_audit_only.json',report)
    print('INITIAL IDENTITY AUDIT: '+json.dumps(report),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True)
    args=p.parse_args()
    from pathlib import Path
    cfg=json.loads(Path(args.config).read_text());verify_recipe(cfg)
    if not torch.cuda.is_available():raise RuntimeError('Use an idle CUDA device for full audit')
    initial_audit(cfg)


if __name__=='__main__':main()
