"""Strict migration from the pinned, inspected V3 source; no optimizer import."""
from pathlib import Path

import torch

from experiments.coherent_band_recovery.training import load_arm as load_v3, identity
from utils.evaluation_progress import file_digest
from .model import AdaIR


def load_source(path, source_backbone=None):
    saved=torch.load(path,map_location="cpu",weights_only=False)
    cfg=saved["hyper_parameters"]["cfg"]
    if cfg.get("arm")!="haar" or saved.get("coherent_recipe_sha256")!=identity(cfg):
        raise RuntimeError("Expected a verified Haar V3 checkpoint, not V2/official/new arms")
    # Check the original recipe BEFORE relocating a path. Never rewrite the
    # source checkpoint/recipe or weaken its content and implementation checks.
    backbone=Path(source_backbone) if source_backbone is not None else Path(cfg["init_ckpt"])
    if file_digest(backbone)!=cfg["source_sha256"]:raise RuntimeError("V3's original source checkpoint changed")
    for name,expected in cfg["code_sha256"].items():
        root=Path(__file__).resolve().parents[2]
        if file_digest(root/name)!=expected:raise RuntimeError(f"Historical V3 source changed: {name}")
    relocated=dict(cfg,init_ckpt=str(backbone.resolve(strict=True)))
    source,reference,original_meta=load_v3(relocated)
    source.load_state_dict({k.removeprefix("net."):v for k,v in saved["state_dict"].items()},strict=True)
    meta=dict(epoch=int(saved["epoch"])+1,global_step=int(saved["global_step"]),original_source_epoch=original_meta["epoch"],
              initialization="V3 carrier/backbone with old spatial innovation REMOVED; not native V3",
              original_backbone=str(backbone.resolve()),original_backbone_sha256=cfg["source_sha256"])
    del reference,saved
    return source,meta


def load_arm(cfg):
    source,meta=load_source(cfg["init_ckpt"],cfg.get("source_backbone"))
    torch.manual_seed(cfg["seed"])
    net=AdaIR(source,arm=cfg["arm"],row_chunk=cfg["row_chunk"])
    reference=AdaIR(source,arm="base",row_chunk=cfg["row_chunk"])
    return net,reference,meta
