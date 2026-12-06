"""Explicit manual-only foreground resume with prefetch-safe sampling."""
import argparse
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys

from .foreground import terminal_command
from .run import ROOT, check_existing
from experiments.local_band_transfer_v2.run import check_gpu_idle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--runtime", choices=("lean", "grouped"), default="lean")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    path = check_existing(cfg, True)
    if path.resolve() != args.config.resolve():
        raise RuntimeError("Configuration must be the existing run's canonical file")
    command = [sys.executable, "-u", "-m", "experiments.afr_fre.resume_safe",
               "--config", str(path), "--runtime", args.runtime, "--resume"]
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError("Run directly in an interactive terminal, without nohup/tee/&")
    with (ROOT / ".afr_fre.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_gpu_idle()
        print(f"Verified resume: SAME total {cfg['epochs']} epochs, batch{cfg['batch_size']} x "
              f"accumulate{cfg['accumulate']}, SAME optimizer/LRs; sampler primed before prefetch", flush=True)
        try:
            subprocess.run(terminal_command(command, path.parent / "console.log"), cwd=ROOT, check=True)
        except subprocess.CalledProcessError as error:
            raise SystemExit(error.returncode) from None
        except KeyboardInterrupt:
            raise SystemExit(130) from None


if __name__ == "__main__":
    main()
