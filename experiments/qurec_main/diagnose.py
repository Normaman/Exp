"""Fixed real holdout patches: raw replacement damage, not restoration training."""
import gc
import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F

from evaluate_experiment import clean_state_dict
from experiments.cross_scale_encoder.model import AdaIR as Carrier
from experiments.official_msfn.run import ensure_gpu_idle
from utils.evaluation_progress import atomic_json,file_digest
from .model import AdaIR,TARGET


@torch.inference_mode()
def run(jobs,output,per_task=1,device='cuda'):
    from train_experiment import build_parser,batch_ssim
    from experiments.official_msfn.data import EpochDataset
    from utils.dataset_utils import TASK_NAMES
    if device=='cuda':ensure_gpu_idle()
    torch.set_num_threads(2)
    args=build_parser().parse_args([])
    args.seed=20261013;args.validation_fraction=.1;args.patch_size=192;args.dataset_split='validation'
    dataset=EpochDataset(args)
    samples=[]
    for task in range(4):
        indices=[i for i,s in enumerate(dataset.sample_ids) if s['de_type']==task]
        indices.sort(key=lambda i:hashlib.sha256(f"qurec-init:{dataset.sample_ids[i]['clean_id']}".encode()).digest())
        for index in indices[:per_task]:
            _,x,y=dataset[index]
            samples.append(dict(index=index,task=TASK_NAMES[task],image=str(dataset.sample_ids[index]['clean_id']),x=x[None],y=y[None]))
    cfg=jobs[0]
    if file_digest(cfg['initial_checkpoint'])!=cfg['initial_sha256']:raise RuntimeError('Initialization changed')
    weights=clean_state_dict(torch.load(cfg['initial_checkpoint'],map_location='cpu',weights_only=False,mmap=True))
    source=Carrier(configuration='cross_scale_encoder_cross').to(device).eval();source.load_state_dict(weights)
    references=[]
    def features(model,x):
        captured={}
        def hook(module,inputs,output):
            captured['input']=inputs[0].detach().float().cpu();captured['output']=output.detach().float().cpu()
        handle=model.get_submodule(TARGET).register_forward_hook(hook)
        try:prediction=model(x.to(device)).float().clamp(0,1).cpu()
        finally:handle.remove()
        return prediction,captured
    for sample in samples:
        prediction,captured=features(source,sample['x'])
        target=sample['y'];mse=(prediction-target).square().mean().clamp_min(1e-12)
        references.append(dict(prediction=prediction,psnr=float(-10*mse.log10()),ssim=float(batch_ssim(prediction,target)[0]),**captured))
    del source;gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    records=[]
    for job in jobs:
        if job['arm']=='control':continue
        torch.manual_seed(20261013)
        model=AdaIR(configuration='qurec_main_'+job['arm']).to(device).eval();model.load_state_dict(weights,strict=False)
        model.set_replacement_progress(0.)
        initial,_=features(model,samples[0]['x'])
        torch.testing.assert_close(initial,references[0]['prediction'],atol=0,rtol=0)
        model.set_replacement_progress(1.)
        for sample,reference in zip(samples,references):
            prediction,captured=features(model,sample['x']);target=sample['y']
            psnr=float(-10*(prediction-target).square().mean().clamp_min(1e-12).log10())
            old,new=reference['output'].flatten(),captured['output'].flatten()
            record=dict(arm=job['arm'],task=sample['task'],image=sample['image'],source_psnr=reference['psnr'],
                replacement_psnr=psnr,delta_psnr=psnr-reference['psnr'],source_ssim=reference['ssim'],
                replacement_ssim=float(batch_ssim(prediction,target)[0]),
                attention_output_relative_l2=float((new-old).norm()/old.norm().clamp_min(1e-8)),
                attention_rms_ratio=float(new.norm()/old.norm().clamp_min(1e-8)),
                attention_cosine=float(F.cosine_similarity(new[None],old[None])[0]),
                input_max_abs_error=float((captured['input']-reference['input']).abs().max()))
            records.append(record);print('Initial raw replacement:',record,flush=True)
        del model;gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
    summaries=[]
    for arm,task in sorted({(r['arm'],r['task']) for r in records}):
        group=[r for r in records if (r['arm'],r['task'])==(arm,task)]
        summaries.append(dict(arm=arm,task=task,count=len(group),mean_delta_psnr=sum(r['delta_psnr'] for r in group)/len(group),
            mean_attention_relative_l2=sum(r['attention_output_relative_l2'] for r in group)/len(group)))
    atomic_json(Path(output),dict(source_sha256=cfg['source_sha256'],initial_sha256=cfg['initial_sha256'],
        arms=[j['arm'] for j in jobs],device=device,precision='FP32',patch_size=192,per_task=per_task,
        no_training=True,records=records,summary=summaries,
        note='Exploratory fixed training-source validation patches; raw alpha1 before training; not independent test or a performance prediction.'))
    print('Initialization diagnosis:',summaries,flush=True)
