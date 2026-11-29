"""Explicit training-root inventory, not the historical reduced/list pipeline.

Scan ALL supported images under the supplied five training folders. Original
repeat factors define a virtual epoch; no weighted replacement sampler or
fixed3072 fallback. Counts are evidence of inventory, NOT proof of dataset
completeness, source identity, or absence of content-duplicate test scenes.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler

SUFFIXES = {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}
REPEATS = {'denoise_15':3,'denoise_25':3,'denoise_50':3,
           'derain':120,'dehaze':1,'deblur':5,'enhance':20}


def images(directory):
    directory=Path(directory)
    if not directory.is_dir():raise FileNotFoundError(directory)
    result=sorted(p for p in directory.rglob('*') if p.is_file() and p.suffix.lower() in SUFFIXES)
    if not result:raise ValueError(f'No images: {directory}')
    return result


def target_index(directory):
    result=defaultdict(list)
    for path in images(directory):result[path.stem].append(path)
    return result


def paired_target(path, input_dir, target_dir, index, task):
    direct=target_dir/path.relative_to(input_dir)
    if task != 'dehaze' and direct.is_file():return direct
    stem=path.stem
    if task=='derain' and stem.startswith('rain-'):stem='norain-'+stem[5:]
    if task=='dehaze':stem=stem.split('_')[0]
    matches=index.get(stem,[])
    if len(matches)!=1:raise ValueError(f'Expected one target for {path}, found {matches}')
    return matches[0]


def inventory(root, sigmas=(15,25,50)):
    root=Path(root).resolve(strict=True)
    if not sigmas or len(set(sigmas))!=len(sigmas) or any(s not in (15,25,50) for s in sigmas):
        raise ValueError('Choose unique training noise levels from15,25,50')
    records=[]
    for path in images(root/'Denoise'):
        for sigma in sigmas:
            records.append(dict(task=f'denoise_{sigma}',input=str(path),target=str(path)))
    for task,folder,inp,tgt in (
        ('derain','Derain','rainy','gt'),('dehaze','Dehaze','synthetic','original'),
        ('deblur','Deblur','blur','sharp'),('enhance','Enhance','low','gt')):
        inputs,targets=root/folder/inp,root/folder/tgt
        index=target_index(targets)
        for path in images(inputs):
            target=paired_target(path,inputs,targets,index,task)
            if path.resolve()==target.resolve():raise ValueError(f'Paired degraded image equals target: {path}')
            records.append(dict(task=task,input=str(path),target=str(target)))
    # A training root must contain its image files, rather than silently
    # following a symlink to a different train/test tree.
    files=sorted({r[k] for r in records for k in ('input','target')})
    metadata=[]
    for name in files:
        path=Path(name)
        if not path.resolve().is_relative_to(root):raise ValueError(f'Image symlink escapes explicit training root: {path}')
        stat=path.stat();metadata.append((str(path.relative_to(root)),stat.st_size,stat.st_mtime_ns))
    digest=hashlib.sha256(repr(metadata).encode()).hexdigest()
    return records,dict(root=str(root),conditions=dict(Counter(r['task'] for r in records)),
        unique_image_files=len(files),metadata_sha256=digest,
        note='All files in supplied Train folders; completeness and train/test content overlap NOT certified')


def family(task):return 'denoise' if task.startswith('denoise_') else task


def scene_key(record):
    target=Path(record['target'])
    # All haze strengths and all noise levels for the same clean image stay
    # together. Flat GoPro files must retain a sequence prefix for grouping.
    if record['task']=='deblur' and '_' in target.stem:
        return str(target.parent/target.stem.rsplit('_',1)[0])
    return str(target)


def split_records(records, fraction, seed):
    if not 0<=fraction<1:raise ValueError('Validation fraction must be in[0,1)')
    if not fraction:return list(records),[]
    groups=defaultdict(set)
    for row in records:groups[family(row['task'])].add(scene_key(row))
    selected=set()
    for task,keys in groups.items():
        if len(keys)<2:raise ValueError(f'Cannot make disjoint train/validation scenes for {task}')
        ranked=sorted(keys,key=lambda key:hashlib.sha256(f'{seed}:{key}'.encode()).digest())
        count=min(len(keys)-1,max(1,round(len(keys)*fraction)))
        selected.update((task,key) for key in ranked[:count])
    train,val=[],[]
    for row in records:
        (val if (family(row['task']),scene_key(row)) in selected else train).append(row)
    return train,val


def load_pair(record, patch):
    def read(path):
        with Image.open(path) as image:return np.array(image.convert('RGB'),copy=True)
    target=read(record['target'])
    source=target.copy() if record['task'].startswith('denoise_') else read(record['input'])
    if source.shape!=target.shape:raise ValueError(f'Misaligned input/target dimensions: {record}')
    h,w=target.shape[:2]
    if min(h,w)<1:raise ValueError('Empty image')
    # Same symmetric multiple16 crop convention as this project's evaluator.
    if h>=16 and w>=16:
        top,left=(h%16)//2,(w%16)//2
        source=source[top:top+h-h%16,left:left+w-w%16]
        target=target[top:top+h-h%16,left:left+w-w%16]
    h,w=target.shape[:2]
    padding=((0,max(0,patch-h)),(0,max(0,patch-w)),(0,0))
    return np.pad(source,padding,mode='edge'),np.pad(target,padding,mode='edge')


class RestorationDataset(Dataset):
    def __init__(self, records, patch=128, seed=0, training=True):
        if patch<8 or patch%8:raise ValueError('Patch must be a positive multiple8')
        self.records,self.patch,self.seed,self.training=list(records),patch,seed,training
        if not self.records:raise ValueError('Empty dataset')
        grouped=defaultdict(list)
        for record in self.records:grouped[record['task']].append(record)
        self.groups,self.ends=[],[]
        end=0
        for task in sorted(grouped):
            rows=grouped[task];self.groups.append(rows)
            end+=len(rows)*(REPEATS[task] if training else 1);self.ends.append(end)

    def __len__(self):return self.ends[-1]

    def __getitem__(self, item):
        index,epoch=item if isinstance(item,tuple) else (item,0)
        if not 0<=index<len(self):raise IndexError(index)
        group=bisect_right(self.ends,index)
        start=self.ends[group-1] if group else 0
        record=self.groups[group][(index-start)%len(self.groups[group])]
        token=f'{self.seed}:{epoch}:{index}' if self.training else f'{self.seed}:validation:{record["task"]}:{record["target"]}'
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(token.encode()).digest()[:8],'little'))
        source,target=load_pair(record,self.patch)
        h,w=target.shape[:2];p=self.patch
        top,left=(int(rng.integers(h-p+1)),int(rng.integers(w-p+1))) if self.training else ((h-p)//2,(w-p)//2)
        source,target=source[top:top+p,left:left+p],target[top:top+p,left:left+p]
        if self.training:
            if rng.random()<.5:source,target=source[::-1],target[::-1]
            if rng.random()<.5:source,target=source[:,::-1],target[:,::-1]
        if record['task'].startswith('denoise_'):
            sigma=int(record['task'].split('_')[1])
            source=np.clip(target.astype(np.float64)+rng.standard_normal(target.shape)*sigma,0,255).astype(np.uint8)
        tensor=lambda array:torch.from_numpy(np.ascontiguousarray(array.transpose(2,0,1))).float()/255
        return record['task'],tensor(source),tensor(target)


class EpochSampler(Sampler):
    """Without-replacement full virtual epoch; epoch travels to worker copies."""
    def __init__(self, dataset, seed, max_samples=0):
        if max_samples<0:raise ValueError('Nonnegative sample cap required')
        self.dataset,self.seed,self.epoch=dataset,seed,0
        self.count=min(len(dataset),max_samples) if max_samples else len(dataset)
    def __len__(self):return self.count
    def __iter__(self):
        indices=torch.randperm(len(self.dataset),generator=torch.Generator().manual_seed(self.seed+self.epoch))[:self.count]
        return iter((int(index),self.epoch) for index in indices)
