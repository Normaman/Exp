import json
from pathlib import Path
import torch

from evaluate_experiment import clean_state_dict
from experiments.bottleneck_afem_continue import runtime as continuation
from experiments.bottleneck_afem import runtime as afem
from experiments.star_encoder.runtime import training_data_digest
from experiments.adaptive_kernel.runtime import data_args
from utils.evaluation_progress import atomic_json, file_digest, protocol_digest
from .model import ARMS, PREFIX, VERSION

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "experiment_checkpoints/bottleneck-afem-high-lr-20ep-v1-rfem_afem-plus20-seed20261013/best-balanced-025-0.2854.ckpt"
MODEL_KEYS = ("groups", "descriptor_dim", "kernel_size", "row_chunk", "center_bias", "compatibility_weight")


def source_digest():
    files = [*sorted(Path(__file__).parent.glob("*.py")), ROOT / "scripts/run_adair_skip_matching.sh",
             ROOT / "scripts/evaluate_adair_skip_matching.sh"]
    return protocol_digest(dict(parent=continuation.source_digest(),
        files=[(str(p.relative_to(ROOT)), file_digest(p)) for p in files]))


def load_payload(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def inspect_source(path):
    digest = file_digest(path)
    payload = load_payload(path)
    hp = payload.get("hyper_parameters", {})
    cfg = hp.get("study_configuration", {})
    if hp.get("bottleneck_afem_continue_version") == 1:
        continuation.validate_configuration(cfg)
        _, epoch = continuation.native_checkpoint(path, cfg)
    else:
        afem.validate_configuration(cfg)
        _, epoch = afem.native_checkpoint(path, cfg)
    if cfg.get("arm") != "rfem_afem" or hp.get("model_variant") != "cart_ablation_bottleneck_afem_rfem_afem":
        raise RuntimeError("Source must be the native AdaIR RFEM+AFEM insertion, NOT StarIR/official/reconstruction")
    if file_digest(path) != digest:
        raise RuntimeError("Source checkpoint changed during inspection")
    return cfg, epoch, digest


def hparams(cfg):
    return dict(model_variant=cfg["model_variant"], study_configuration=cfg,
                adair_skip_version=VERSION, all_active_backbone_unfrozen=True)


def configuration(args, arm, inspection):
    old, epoch, digest = inspection
    cfg = dict(version=VERSION, arm=arm, model_variant="cart_ablation_"+PREFIX+arm,
        seed=old["seed"], source_checkpoint=str(args.source.resolve()), source_checkpoint_sha256=digest,
        source_afem_epoch=epoch, source_epoch=old["source_epoch"]+epoch, source_configuration=old,
        official_checkpoint=old["official_checkpoint"], official_sha256=old["official_sha256"],
        source_sha256=source_digest(), training_data_sha256=training_data_digest(), epochs=args.epochs,
        lr=args.lr, backbone_lr=args.backbone_lr, new_module_lr=args.new_module_lr, skip_lr=args.skip_lr,
        precision=args.precision, num_workers=args.num_workers, samples_per_epoch=3072, batch_size=2,
        accumulate_grad_batches=4, patch_size=192, full_validation_every=5, audit_per_task=2,
        migration_updates=args.migration_updates, **{k:getattr(args,k) for k in MODEL_KEYS},
        run_name=f"{args.tag}-{arm}-{args.epochs}-seed{old['seed']}",
        report_directory=str(ROOT / "experiment_results/adair_skip_matching" / args.tag / arm),
        optimizer="Fresh AdamW in each selected arm; native within-arm resume restores optimizer and loops",
        initialization="Identical complete trained AdaIR+RFEM+AFEM; progress0 reproduces source; NO fitting",
        sampling="uniform_five; sigma25 only; deterministic per-draw crops/noise; SAME source-aligned epoch across arms",
        loss="Final RGB L1 only for all five tasks; no structure/FFT/teacher/matching auxiliary loss",
        scope="Only select encoder values before ALL three existing skip joins; original projections/order and all other modules retained",
        selection="Equal-five mean FP32 full-image validation gain vs SAME AFEM source; only fully migrated models eligible",
        schedule="Constant grouped learning rates; fixed transient skip migration; report every5, no automatic stop/decay")
    cfg["study_fingerprint"] = protocol_digest(cfg)
    return cfg


def check(cfg, training=True):
    if (cfg.get("version") != VERSION or cfg.get("arm") not in ARMS
        or cfg.get("model_variant") != "cart_ablation_"+PREFIX+cfg["arm"]
        or cfg.get("study_fingerprint") != protocol_digest({k:v for k,v in cfg.items() if k != "study_fingerprint"})):
        raise RuntimeError("Changed AdaIR skip configuration")
    if cfg["source_sha256"] != source_digest():
        raise RuntimeError("AdaIR skip source changed; use a new tag")
    if training:
        if cfg["training_data_sha256"] != training_data_digest():
            raise RuntimeError("Training data changed")
        for name, digest in (("source_checkpoint", "source_checkpoint_sha256"), ("official_checkpoint", "official_sha256")):
            if file_digest(cfg[name]) != cfg[digest]:
                raise RuntimeError("Frozen reference changed: "+name)


def native_checkpoint(path, cfg):
    payload = load_payload(path)
    if payload.get("hyper_parameters") != hparams(cfg):
        raise RuntimeError("Expected native checkpoint of THIS AdaIR skip arm/recipe")
    epoch = int(payload.get("epoch", -1))+1
    updates = cfg["samples_per_epoch"] // (cfg["batch_size"]*cfg["accumulate_grad_batches"])
    if (not 1 <= epoch <= cfg["epochs"] or payload.get("global_step") != epoch*updates
        or payload.get("successful_updates") != epoch*updates or payload.get("validated_epoch") != epoch):
        raise RuntimeError("Only completed, finite-update, validated epochs may resume/evaluate")
    return payload, epoch


def require_full_migration(payload, cfg):
    if cfg["arm"] != "control":
        state = clean_state_dict(payload)
        if any(float(state.get("skip_selectors."+k+".fusion_progress", -1)) != 1.
               for k in ("level3", "level2", "level1")):
            raise RuntimeError("Incomplete skip migration; do not evaluate a transient bridge as the final method")


def save_configuration(path, cfg):
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise RuntimeError("Changed recipe; use a new tag: "+str(path))
    if not path.exists():
        atomic_json(path, cfg)
