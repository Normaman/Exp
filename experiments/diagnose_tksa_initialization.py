"""Read-only donor vs all-decoder TKSA initialization on fixed validation crops.

These are untrained replacement diagnostics, never final model performance.
The complete source donor's existing trained sparse layer is preserved.
"""
import argparse
import gc
import hashlib
from pathlib import Path
import torch
from evaluate_experiment import clean_state_dict
from train_experiment import build_parser,batch_ssim
from experiments.multiscale_tksa.data import FiveTaskDataset,TASKS,TASK_IDS
from experiments.multiscale_tksa.model import AdaIR
from experiments.multiscale_tksa.run import DEFAULT_SOURCE,inspect_source
from experiments.multiscale_tksa.runtime import source_digest
from experiments.soft_tksa.model import AdaIR as Donor
from experiments.official_msfn.run import ensure_gpu_idle
from utils.dataset_utils import TASK_NAMES,validation_group_key
from utils.evaluation_progress import atomic_json,file_digest


@torch.inference_mode()
def run(source,output,per_task,device):
    if device=='cuda':ensure_gpu_idle()
    inspect_source(source)
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    args=build_parser().parse_args([])
    args.de_type=list(TASKS);args.seed=20261013;args.validation_fraction=.1
    args.patch_size=192;args.dataset_split='validation';args.five_task_profile='uniform_five'
    dataset=FiveTaskDataset(args)
    samples=[]
    for task in TASK_IDS:
        by_scene={}
        for i,sample in enumerate(dataset.sample_ids):
            if sample['de_type']==task:by_scene.setdefault(validation_group_key(sample),[]).append(i)
        ranked=sorted(by_scene,key=lambda scene:hashlib.sha256(f'tksa-init:{task}:{scene}'.encode()).digest())
        for scene in ranked[:per_task]:
            index=sorted(by_scene[scene],key=lambda i:str(dataset.sample_ids[i]['clean_id']))[0]
            _,x,y=dataset[index]
            samples.append(dict(task=task,scene=scene,image=str(dataset.sample_ids[index]['clean_id']),x=x[None].to(device),y=y[None].to(device)))
    weights=clean_state_dict(torch.load(source,map_location='cpu',weights_only=False,mmap=True))
    donor=Donor(configuration='soft_tksa_soft').to(device).eval();donor.load_state_dict(weights)
    baseline=[donor(s['x']).float().clamp(0,1) for s in samples]
    del donor;gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    model=AdaIR(configuration='multiscale_tksa_all').to(device).eval();model.load_state_dict(weights,strict=False)
    before=[]
    for sample,prediction in zip(samples,baseline):
        initial=model(sample['x']).float().clamp(0,1)
        torch.testing.assert_close(initial,prediction,atol=0,rtol=0)
        before.append(float((initial-prediction).abs().max()))
    model.set_multiscale_progress(1.)
    records=[]
    psnr=lambda x,y:float(-10*(x-y).square().mean().clamp_min(1e-12).log10())
    for sample,reference,error in zip(samples,baseline,before):
        restored=model(sample['x']).float().clamp(0,1);target=sample['y']
        a,b=psnr(reference,target),psnr(restored,target)
        record=dict(task=TASK_NAMES[sample['task']],scene=sample['scene'],image=sample['image'],
            source_psnr=a,replacement_psnr=b,delta_psnr=b-a,source_ssim=float(batch_ssim(reference,target)[0]),
            replacement_ssim=float(batch_ssim(restored,target)[0]),initial_phase0_max_error=error,
            output_change_rms=float((restored-reference).square().mean().sqrt()))
        records.append(record)
    summaries=[]
    for task in TASK_IDS:
        name=TASK_NAMES[task];rows=[r for r in records if r['task']==name]
        summaries.append(dict(task=name,count=len(rows),source_psnr=sum(r['source_psnr'] for r in rows)/len(rows),
            replacement_psnr=sum(r['replacement_psnr'] for r in rows)/len(rows),
            delta_psnr=sum(r['delta_psnr'] for r in rows)/len(rows),
            wins=sum(r['delta_psnr']>0 for r in rows)))
    report=dict(source=str(source.resolve()),source_checkpoint_sha256=file_digest(source),
        multiscale_source_sha256=source_digest(),diagnostic_script_sha256=file_digest(Path(__file__)),
        device=device,precision='FP32',patch_size=192,requested_scenes_per_task=per_task,
        records=records,summary=summaries,training_started=False,
        note='Untrained initialization-only intervention on fixed scene-disjoint training-source validation crops. '
             'Phase0 equals donor; phase1 enables 15 newly initialized sparse mixtures plus the original trained TKSA. '
             'Not test-set performance, convergence evidence or a predicted gain after training.')
    atomic_json(output,report)
    for row in summaries:print(row,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--per-task',type=int,default=4)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=p.parse_args()
    if args.per_task<1:raise ValueError('Positive sample count required')
    run(args.source,args.output,args.per_task,args.device)


if __name__=='__main__':main()
