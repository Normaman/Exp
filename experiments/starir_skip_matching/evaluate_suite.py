"""Evaluate validation-best/last, never select checkpoints using test scores."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from .model import ARMS, AUDIT_MODES, DEFAULT_ARMS
from .runtime import ROOT, file_digest, ensure_idle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="starir-skip-v1")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(DEFAULT_ARMS))
    p.add_argument("--which", nargs="+", choices=["best", "last"], default=["best", "last"])
    p.add_argument("--intervention", choices=AUDIT_MODES, default="native")
    p.add_argument("--data-root", type=Path, default=Path("/home/ecust/project/data/test"))
    p.add_argument("--max-images", type=int, default=0, help="0: complete test; first-N is smoke only")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.max_images < 0:
        raise ValueError("Nonnegative image limit required")
    if "baseline" in args.arms and args.intervention != "native":
        raise ValueError("Baseline has no conditional response to intervene on")
    for arm in args.arms:
        folder = ROOT / "experiment_results/starir_skip_matching" / args.tag / arm
        cfg = json.loads((folder / "configuration.json").read_text())
        directory = Path(cfg["checkpoint_dir"])
        for which in args.which:
            paths = list(directory.glob("best-*.ckpt")) if which == "best" else [directory / "last.ckpt"]
            if len(paths) != 1 or not paths[0].is_file():
                raise RuntimeError(f"Missing or ambiguous {which}: {directory}")
            checkpoint = paths[0]
            suffix = "full" if not args.max_images else f"SMOKE-first{args.max_images}"
            name = f"{which}-{checkpoint.stem}-{file_digest(checkpoint)[:10]}-{args.intervention}-{suffix}"
            command = [sys.executable, "-u", "-m", "experiments.starir_skip_matching.evaluate",
                "--ckpt", str(checkpoint), "--data-root", str(args.data_root.resolve()),
                "--output-root", str(folder / "evaluations"), "--result-name", name,
                "--intervention", args.intervention, "--tasks", "enhance", "denoise", "derain", "dehaze", "deblur",
                "--denoise-sigmas", "25", "--seed", "0", "--max-images", str(args.max_images),
                "--save-images", "--resume-evaluation", "--tile-size", "256", "--tile-overlap", "32", "--tile-tasks", "deblur"]
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                ensure_idle()
                subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
