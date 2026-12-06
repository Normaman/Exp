"""Lossless inference-only export; original checkpoints are never rewritten."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from experiments.coherent_band_recovery.training import datasets,identity
from experiments.local_band_transfer_v2.cached_validation import content_identity
from utils.dataset_utils import TASK_NAMES,validation_group_key
from utils.evaluation_progress import atomic_json,file_digest
from .diagnose_inference import select_samples


def state_identity(state):
    digest=hashlib.sha256()
    for name,value in state.items():
        digest.update(name.removeprefix("net.").encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def lossless_uint8(value):
    encoded=value.mul(255).round().to(torch.uint8)
    if not torch.equal(encoded.float().div(255),value):
        raise RuntimeError("Input is not exactly uint8/255; refusing a lossy export")
    return encoded


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=20261203)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError("Use a fresh export directory")
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    before=file_digest(args.ckpt)
    saved=torch.load(args.ckpt,map_location="cpu",weights_only=False,mmap=True)
    cfg=saved["hyper_parameters"]["cfg"]
    if cfg.get("arm")!="decoupled_local" or saved.get("decoupled_recipe_sha256")!=identity(cfg):
        raise RuntimeError("Wrong snapshot/recipe")
    args.output.mkdir(parents=True)
    model_digest=state_identity(saved["state_dict"])
    export={key:saved[key] for key in ("state_dict","hyper_parameters","decoupled_recipe_sha256","epoch","global_step")}
    export["inference_export"]=dict(source_checkpoint=str(args.ckpt.resolve()),source_checkpoint_sha256=before,
                                    model_state_sha256=model_digest,optimizer_removed=True,precision_unchanged=True)
    torch.save(export,args.output/"model.ckpt")
    _,validation=datasets(cfg)
    samples=[];pairs=[]
    for i in select_samples(validation,args.seed):
        metadata,x,y=validation[i];record=validation.base.sample_ids[i]
        encoded=torch.stack((lossless_uint8(x),lossless_uint8(y)))
        samples.append(dict(dataset_index=i,task=TASK_NAMES[record["de_type"]],image=str(record["clean_id"]),
                            scene=validation_group_key(record),content_sha256=content_identity(x,y)))
        pairs.append(encoded)
    torch.save(dict(version=1,seed=args.seed,training_recipe_sha256=identity(cfg),samples=samples,
                    pairs=torch.stack(pairs),encoding="lossless_uint8_div255"),args.output/"samples.pt")
    if before!=file_digest(args.ckpt):raise RuntimeError("Original checkpoint changed")
    report=dict(status="complete",source_checkpoint_sha256=before,model_state_sha256=model_digest,
                optimizer_steps=0,original_unchanged=True,precision_unchanged=True,
                source_phase_epoch=int(saved["epoch"])+1,samples=len(samples),
                files={n:dict(sha256=file_digest(args.output/n),bytes=(args.output/n).stat().st_size)
                       for n in ("model.ckpt","samples.pt")})
    atomic_json(args.output/"export.json",report)
    print("EXPORT "+json.dumps(report),flush=True)


if __name__=="__main__":main()
