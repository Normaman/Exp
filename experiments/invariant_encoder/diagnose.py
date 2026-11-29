"""Read-only validation gradient and matching diagnostics; never optimizes weights."""
import argparse
import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from evaluate_experiment import clean_state_dict
from train_experiment import build_parser
from experiments.multiscale_tksa.data import TASKS,TASK_IDS
from experiments.official_msfn.run import ensure_gpu_idle
from utils.evaluation_progress import atomic_json
from .runtime import source_digest
from .model import AdaIR
from .data import PairedDataset
from .losses import relation_alignment,bounded_auxiliary_weight


def gradient_vectors(loss,groups):
    flat=[p for values in groups.values() for p in values]
    gradients=torch.autograd.grad(loss,flat,allow_unused=True)
    result={};offset=0
    for name,values in groups.items():
        if values:
            gs=gradients[offset:offset+len(values)]
            result[name]=torch.cat([(torch.zeros_like(p) if g is None else g).detach().float().flatten().cpu() for p,g in zip(values,gs)])
        offset+=len(values)
    return result


def cosine(a,b):
    norm=a.norm()*b.norm()
    return None if norm==0 else float(torch.dot(a,b)/norm)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--per-task',type=int,default=2);p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=p.parse_args()
    if args.per_task<1:raise ValueError('per-task must be positive')
    if args.device=='cuda':ensure_gpu_idle()
    cp=torch.load(args.ckpt,map_location='cpu',mmap=True,weights_only=False);hp=cp['hyper_parameters'];cfg=hp['study_configuration']
    if hp.get('invariant_encoder_version')!=1 or cfg['source_sha256']!=source_digest():raise RuntimeError('Wrong checkpoint/source')
    if float(cp['state_dict']['net._encoder_progress'])!=1.:raise RuntimeError('Diagnose fully migrated checkpoints only')
    model=AdaIR(configuration='invariant_encoder_'+cfg['arm']);model.load_state_dict(clean_state_dict(cp));model=model.to(args.device)
    # No running-stat layers in this carrier. Train mode enables its activation
    # checkpoint policy; there is no optimizer, parameter update or saved weight.
    model.train();groups={'encoder_shared':[],'matching':[],'decoder_shared':[]}
    for name,parameter in model.named_parameters():
        group=('matching' if any(name.startswith(t+'.structure') for t in model.targets) else
               'encoder_shared' if name.startswith(tuple(t+'.' for t in model.targets)) or name.startswith('patch_embed.') else
               'decoder_shared' if name.startswith('decoder_level1.2.attn.') else None)
        parameter.requires_grad_(group is not None)
        if group is not None:groups[group].append(parameter)
    a=build_parser().parse_args([]);a.de_type=list(TASKS);a.seed=20261013;a.dataset_split='validation';a.validation_fraction=.1
    a.patch_size=192;a.samples_per_epoch=3072;a.five_task_profile='uniform_five';data=PairedDataset(a)
    means={};measurements=[]
    for task in TASK_IDS:
        indices=[i for i,s in enumerate(data.sample_ids) if s['de_type']==task]
        indices.sort(key=lambda i:hashlib.sha256(f"encoder-gradient:{data.sample_ids[i]['clean_id']}".encode()).digest())
        samples=[]
        for index in indices[:args.per_task]:
            _,x,y=data[index];x=x[None].to(args.device);y=y[None].to(args.device)
            restored,features=model(x,return_features=True);loss=F.l1_loss(restored.float(),y.float())
            g=gradient_vectors(loss,groups);samples.append(g)
            row=dict(task=task,image=str(data.sample_ids[index]['clean_id']),l1=float(loss.detach()),
                     reconstruction_gradient_norms={k:float(v.norm()) for k,v in g.items()})
            if features and task in (1,3):
                aux=relation_alignment(model,features,y);ga=gradient_vectors(aux,{'matching':groups['matching']})['matching']
                weight=float(bounded_auxiliary_weight(loss,aux,cfg['relation_weight'],1.))
                row.update(relation_kl=float(aux.detach()),auxiliary_weight=weight,
                    auxiliary_gradient_norm=float(ga.norm()),
                    weighted_aux_to_reconstruction_ratio=float(ga.norm()*weight/g['matching'].norm().clamp_min(1e-12)),
                    auxiliary_vs_reconstruction_cosine=cosine(ga,g['matching']))
            measurements.append(row)
        means[task]={name:torch.stack([g[name] for g in samples]).mean(0) for name in samples[0]}
    pairs=[]
    for left,right in [(1,3),(1,4),(1,5),(1,6),(3,4),(3,5),(3,6)]:
        pairs.append(dict(tasks=[left,right],cosines={name:cosine(means[left][name],means[right][name]) for name in means[left]}))
    output=dict(measurements=measurements,task_gradient_cosines=pairs,weights_updated=False,
        note='FP32 fixed validation crop diagnostics; small samples, not evidence of persistent conflict. '
             'Auxiliary gradient is recomputed on detached encoder inputs, matching training. No optimizer or weight save.')
    atomic_json(args.output,output);print(output,flush=True)


if __name__=='__main__':main()
