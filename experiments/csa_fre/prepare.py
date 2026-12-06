"""One bounded common LINEAR calibration; no attention fitting or endless PSNR gate."""
import fcntl
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from experiments.bottleneck_afem.model import AdaIR as Source
from experiments.coherent_band_recovery.training import datasets, identity
from experiments.afr_fre.resume_safe import SnapshotSampler
from train_experiment import load_model_weights
from utils.evaluation_progress import atomic_json,file_digest
from .model import AdaIR,MARKERS,is_core
from .run import ROOT


def signature(cfg):
    return identity({k:v for k,v in cfg.items() if k != 'arm'})


def location(cfg):
    return ROOT/'experiment_results/csa_fre'/cfg['tag']/'preparation'


def save(path,net,**metadata):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(dict(state_dict={'net.'+k:v.detach().cpu() for k,v in net.state_dict().items()},
                    preparation_only=True,**metadata),tmp)
    tmp.replace(path)


class TeacherFeatures:
    def __init__(self,teacher):
        self.current,self.pairs,self.handles = {},{},[]
        def current(i):
            def hook(module,inputs):
                self.current[i] = inputs[1].detach()
            return hook
        def pair(i):
            def hook(module,inputs,output):
                self.pairs[i] = (inputs[0].detach(),inputs[1].detach(),
                                 self.current[i],output.detach())
            return hook
        for i in (1,2,3):
            fre = getattr(teacher,f'fre{i}')
            self.handles += [fre.register_forward_pre_hook(current(i)),
                             fre.frequency_refine.register_forward_hook(pair(i))]

    def clear(self):
        self.current.clear();self.pairs.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.clear()


def normalized_feature_loss(net,pairs):
    values = []
    for i,(low,high,current,target) in pairs.items():
        output = getattr(net,f'fre{i}').frequency_refine.base(low,high,current)
        values.append((output.float()-target.float()).abs().mean()/target.float().abs().mean().clamp_min(.01))
    if len(values) != 3:
        raise RuntimeError('Missing teacher interaction pairs')
    return torch.stack(values).mean()


@torch.no_grad()
def audit(net,teacher,capture,validation):
    scores={}
    # Fixed first TWO heldout samples per task, no public test data.
    counts={}
    for index,row in enumerate(validation.base.sample_ids):
        task=row['de_type']
        if counts.get(task,0)>=2:
            continue
        _,image,_=validation[index]
        with torch.autocast('cuda',enabled=False):
            teacher(image[None].cuda().float())
            value=float(normalized_feature_loss(net,capture.pairs))
        scores.setdefault(str(task),[]).append(value);counts[task]=counts.get(task,0)+1
        capture.clear()
        if len(counts)==5 and min(counts.values())>=2:
            break
    if set(counts)!={1,3,4,5,6}:
        raise RuntimeError('Incomplete feature-calibration audit')
    tasks={k:sum(v)/len(v) for k,v in scores.items()}
    return dict(task_feature_l1=tasks,mean_feature_l1=sum(tasks.values())/5)


def prepare(cfg):
    directory=location(cfg)
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _prepare(cfg,directory)


def _prepare(cfg,directory):
    path,report_path=directory/'prepared.pt',directory/'report.json'
    fingerprint=signature(cfg)
    if report_path.exists():
        recorded=json.loads(report_path.read_text())
        if recorded.get('preparation_signature')!=fingerprint:
            raise RuntimeError('Changed common preparation recipe')
        if recorded.get('complete'):
            if not path.exists() or file_digest(path)!=recorded['prepared_sha256']:
                raise RuntimeError('Missing/changed common prepared weights')
            return path
    elif path.exists():
        raise RuntimeError('Unrecognized preparation weights; refusing overwrite')
    if not torch.cuda.is_available():
        raise RuntimeError('Bounded calibration requires idle CUDA; no CPU fallback')
    state=load_model_weights(Path(cfg['init_ckpt']))
    torch.manual_seed(cfg['seed'])
    net=AdaIR(configuration='csa_fre_window',source_state=state).cuda()
    teacher=Source().cuda().eval().requires_grad_(False)
    teacher.load_state_dict(state,strict=True)
    del state
    for name,p in net.named_parameters():
        p.requires_grad_(is_core(name) and '.base_fusion.' in name)
    train,validation=datasets(cfg)
    sampler=SnapshotSampler(train.base.sample_ids,max(1,cfg['fit_updates'])*8,cfg['seed']+910000)
    loader=DataLoader(train,batch_size=cfg['batch_size'],sampler=sampler,num_workers=cfg['num_workers'],
                      pin_memory=True,persistent_workers=cfg['num_workers']>0)
    optimizer=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=cfg['fit_lr'],weight_decay=0.)
    capture=TeacherFeatures(teacher)
    history=[];selected=0;start=time.monotonic()
    def report(complete=False):
        atomic_json(report_path,dict(preparation_signature=fingerprint,complete=complete,
            selected_fit_update=selected,fit_limit=cfg['fit_updates'],history=history,
            prepared_sha256=file_digest(path),elapsed_seconds=time.monotonic()-start,
            kind='teacher-forced linear interaction I/O calibration; NOT restoration improvement',
            criterion='minimum equal-task normalized feature L1 on10 heldout training-side probes',
            attention_fitted=False,original_output_equivalent=False))
    try:
        score=audit(net,teacher,capture,validation);history.append(dict(fit_update=0,**score))
        best=score['mean_feature_l1']
        save(path,net,preparation_signature=fingerprint,selected_fit_update=0)
        report()
        print('COMMON CALIBRATION INITIAL: '+json.dumps(history[-1]),flush=True)
        optimizer.zero_grad(set_to_none=True)
        bar=tqdm(total=cfg['fit_updates'],desc='Common linear calibration',dynamic_ncols=True)
        try:
            for batch_index,(_,image,_) in enumerate(loader):
                if cfg['fit_updates']==0:
                    break
                image=image.cuda(non_blocking=True)
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['precision']=='bf16-mixed'):
                    teacher(image)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['precision']=='bf16-mixed'):
                    loss=normalized_feature_loss(net,capture.pairs)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite common calibration')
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
                    report();print('COMMON CALIBRATION AUDIT: '+json.dumps(history[-1]),flush=True)
        finally:
            bar.close()
        report(complete=True)
    finally:
        capture.close()
    print(f'Common calibration selected update{selected}; no PSNR gate, no automatic extension. '
          'Both arms load identical weights with ZERO attention write. Full initial RGB audit follows.',flush=True)
    return path
