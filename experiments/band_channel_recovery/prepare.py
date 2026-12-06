"""Bounded, per-arm full-Fre feature fitting; no permanent teacher/bypass."""
import fcntl
import json
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import datasets,identity
from experiments.afr_fre.resume_safe import SnapshotSampler
from train_experiment import load_model_weights,batch_ssim
from utils.evaluation_progress import atomic_json,file_digest
from utils.dataset_utils import TASK_NAMES
from experiments.fmr_fre_v2.audit import raw_statistics,assert_safe_raw_statistics
from .model import AdaIR,is_core
from .run import ROOT,directories


def save(path,net,**metadata):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    torch.save(dict(state_dict={'net.'+k:v.detach().cpu() for k,v in net.state_dict().items()},
                    preparation_only=True,**metadata),temporary)
    temporary.replace(path)


def signature(cfg):
    # Unlike CSA, preparations are arm-specific, NOT interchangeable.
    return identity(cfg)


def location(cfg):
    return directories(cfg)[0]/'preparation'


class TeacherFeatures:
    def __init__(self,teacher):
        self.pairs,self.handles={},[]
        def capture(i):
            def hook(module,inputs,output):
                image,current=inputs
                self.pairs[i]=(image.detach(),current.detach(),output.detach())
            return hook
        for i in (1,2,3):
            self.handles.append(getattr(teacher,f'fre{i}').register_forward_hook(capture(i)))

    def clear(self):
        self.pairs.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.clear()


def normalized_feature_loss(net,pairs):
    if set(pairs)!={1,2,3}:
        raise RuntimeError('Missing full-Fre teacher pairs')
    values=[]
    for i,(image,current,target) in pairs.items():
        predicted=getattr(net,f'fre{i}')(image,current)
        values.append((predicted.float()-target.float()).abs().mean()/target.float().abs().mean().clamp_min(.01))
    return torch.stack(values).mean()


@torch.no_grad()
def audit(net,teacher,capture,validation):
    scores,counts={},{}
    for index,row in enumerate(validation.base.sample_ids):
        task=row['de_type']
        if counts.get(task,0)>=2:
            continue
        _,image,_=validation[index]
        with torch.autocast('cuda',enabled=False):
            teacher(image[None].cuda().float())
            value=float(normalized_feature_loss(net,capture.pairs))
        scores.setdefault(str(task),[]).append(value)
        counts[task]=counts.get(task,0)+1
        capture.clear()
        if len(counts)==5 and min(counts.values())>=2:
            break
    if set(counts)!={1,3,4,5,6}:
        raise RuntimeError('Incomplete fitting probe')
    tasks={k:sum(v)/len(v) for k,v in scores.items()}
    return dict(task_feature_l1=tasks,mean_feature_l1=sum(tasks.values())/5)


def prepare(cfg):
    directory=location(cfg);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _prepare(cfg,directory)


@torch.no_grad()
def audit_prepared_rgb(cfg,prepared):
    """Explicit preparation-only full holdout check, WITHOUT Trainer/optimizer."""
    path=location(cfg)/'initial_rgb_audit.json'
    digest=file_digest(prepared)
    if path.exists():
        cached=json.loads(path.read_text())
        if cached.get('preparation_signature')==signature(cfg) and cached.get('prepared_sha256')==digest:
            print('PREPARED RGB AUDIT: '+json.dumps(cached),flush=True)
            return cached
        raise RuntimeError('Changed prepared RGB audit; choose a fresh tag')
    if not torch.cuda.is_available():
        raise RuntimeError('Full prepared RGB audit requires idle CUDA')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    net=AdaIR(configuration='band_channel_recovery_'+cfg['arm']).cuda().eval()
    net.load_state_dict(load_model_weights(prepared),strict=True)
    teacher=Source().cuda().eval().requires_grad_(False)
    teacher.load_state_dict(load_model_weights(cfg['init_ckpt']),strict=True)
    _,validation=datasets(cfg)
    loader=DataLoader(validation,batch_size=1,num_workers=cfg['num_workers'],pin_memory=True,
                      persistent_workers=cfg['num_workers']>0)
    stats,raw_rows={},[]
    def score(value,target):
        prediction=value.float().clamp(0,1)
        return float(-10*(prediction-target.float()).square().mean().clamp_min(1e-12).log10()),float(batch_ssim(prediction,target.float())[0])
    for metadata,image,target in tqdm(loader,desc='Prepared RGB audit (NO training)',dynamic_ncols=True):
        image,target=image.cuda(non_blocking=True).float(),target.cuda(non_blocking=True).float()
        task=int(metadata[1][0])
        with torch.autocast('cuda',enabled=False):
            raw=net(image);p,s=score(raw,target);bp,bs=score(teacher(image),target)
        raw_rows.append(raw_statistics(raw))
        row=stats.setdefault(TASK_NAMES[task],dict(count=0,psnr=0.,ssim=0.,base_psnr=0.,base_ssim=0.))
        for k,v in dict(count=1,psnr=p,ssim=s,base_psnr=bp,base_ssim=bs).items():row[k]+=v
    if set(stats)!=set(cfg['tasks']):
        raise RuntimeError('Incomplete prepared RGB audit')
    tasks={}
    for task,row in stats.items():
        count=row['count'];r={k:v/count for k,v in row.items() if k!='count'}
        tasks[task]=dict(r,count=count,delta_psnr=r['psnr']-r['base_psnr'],delta_ssim=r['ssim']-r['base_ssim'])
    raw={k:sum(row[k] for row in raw_rows)/len(raw_rows) for k in ('raw_rms','outside_01_fraction')}
    assert_safe_raw_statistics(raw)
    report=dict(preparation_signature=signature(cfg),prepared_sha256=digest,
        kind='full fixed holdout, FP32, BEFORE formal optimization; NOT public test',
        global_step=0,formal_training_started=False,tasks=tasks,raw=raw,
        macro_delta_psnr=sum(r['delta_psnr'] for r in tasks.values())/5,
        worst_delta_psnr=min(r['delta_psnr'] for r in tasks.values()))
    atomic_json(path,report);print('PREPARED RGB AUDIT: '+json.dumps(report),flush=True)
    return report


def _prepare(cfg,directory):
    path,report_path=directory/'prepared.pt',directory/'report.json'
    fingerprint=signature(cfg)
    if report_path.exists():
        recorded=json.loads(report_path.read_text())
        if recorded.get('preparation_signature')!=fingerprint:
            raise RuntimeError('Changed per-arm fitting recipe')
        if recorded.get('complete'):
            if not path.exists() or file_digest(path)!=recorded['prepared_sha256']:
                raise RuntimeError('Missing/changed prepared weights')
            return path
    elif path.exists():
        raise RuntimeError('Unrecognized preparation; refusing overwrite')
    if not torch.cuda.is_available():
        raise RuntimeError('Bounded fitting requires idle CUDA')
    state=load_model_weights(cfg['init_ckpt'])
    torch.manual_seed(cfg['seed'])
    net=AdaIR(configuration='band_channel_recovery_'+cfg['arm'],source_state=state).cuda()
    teacher=Source().cuda().eval().requires_grad_(False)
    teacher.load_state_dict(state,strict=True)
    del state
    for name,p in net.named_parameters():
        p.requires_grad_(is_core(name))
    # Original para1/para2 are FROZEN during fitting. The fit cannot merely
    # drive a retained skip/output scale to hide the new operator.
    train,validation=datasets(cfg)
    sampler=SnapshotSampler(train.base.sample_ids,max(1,cfg['fit_updates'])*8,cfg['seed']+910000)
    loader=DataLoader(train,batch_size=cfg['batch_size'],sampler=sampler,num_workers=cfg['num_workers'],
        pin_memory=True,persistent_workers=cfg['num_workers']>0)
    optimizer=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=cfg['fit_lr'],weight_decay=0.)
    capture=TeacherFeatures(teacher)
    history=[];selected=0;started=time.monotonic()
    def report(complete=False):
        atomic_json(report_path,dict(preparation_signature=fingerprint,complete=complete,
            arm=cfg['arm'],selected_fit_update=selected,fit_limit=cfg['fit_updates'],history=history,
            prepared_sha256=file_digest(path),elapsed_seconds=time.monotonic()-started,
            kind='teacher-forced full-Fre I/O migration; NOT method improvement',
            criterion='equal-task normalized feature L1 on10 fixed training-side holdout probes',
            original_output_equivalent=False,shared_preparation=False,original_scales_frozen=True))
    try:
        score=audit(net,teacher,capture,validation);history.append(dict(fit_update=0,**score))
        best=score['mean_feature_l1']
        save(path,net,preparation_signature=fingerprint,selected_fit_update=0);report()
        print('FITTING INITIAL: '+json.dumps(history[-1]),flush=True)
        optimizer.zero_grad(set_to_none=True)
        with tqdm(total=cfg['fit_updates'],desc='Bounded full-Fre migration',dynamic_ncols=True) as bar:
            for batch_index,(_,image,_) in enumerate(loader):
                if cfg['fit_updates']==0:
                    break
                image=image.cuda(non_blocking=True)
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['precision']=='bf16-mixed'):
                    teacher(image)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['precision']=='bf16-mixed'):
                    loss=normalized_feature_loss(net,capture.pairs)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite fitting loss')
                (loss/cfg['accumulate']).backward();capture.clear()
                if (batch_index+1)%cfg['accumulate']:
                    continue
                optimizer.step();optimizer.zero_grad(set_to_none=True)
                update=(batch_index+1)//cfg['accumulate'];bar.update(1);bar.set_postfix(feature_l1=float(loss.detach()))
                if update%cfg['fit_eval_interval']==0 or update==cfg['fit_updates']:
                    score=audit(net,teacher,capture,validation);history.append(dict(fit_update=update,**score))
                    if score['mean_feature_l1']<best:
                        best,selected=score['mean_feature_l1'],update
                        save(path,net,preparation_signature=fingerprint,selected_fit_update=selected)
                    report();print('FITTING AUDIT: '+json.dumps(history[-1]),flush=True)
        report(complete=True)
    finally:
        capture.close()
    print(f'Selected fitting update{selected}; full initial RGB validation follows. '
          'No automatic fit extension and no claim of exact source equivalence.',flush=True)
    return path
