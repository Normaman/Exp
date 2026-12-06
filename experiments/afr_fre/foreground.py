"""Interactive launcher: native progress bars plus an appended terminal log.

The existing model, training entry, recipe hashes and optimizer resume policy
are unchanged. Only process I/O changes; do not use this entry via nohup/tee.
"""
from __future__ import annotations

import fcntl
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from utils.evaluation_progress import atomic_json
from . import run


def terminal_command(command, log_path):
    utility = shutil.which("script")
    if utility is None:
        return command
    # util-linux script gives the TRAINER a real PTY. Unlike tee/PIPE, this
    # preserves isatty(), terminal width and interactive progress rendering.
    return [utility, "--quiet", "--flush", "--return", "--append",
            "--command", shlex.join(command), str(log_path)]


def main():
    # Strip display/runtime-only flags before the immutable recipe parser.
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--runtime", choices=("native", "lean", "grouped"), default="native")
    execution, remaining = extra.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    args = run.parser().parse_args()
    if args.preflight_only or (args.dry_run and execution.runtime == "native"):
        run.main()
        return
    if not args.dry_run and (not sys.stdout.isatty() or not sys.stdin.isatty()):
        raise RuntimeError("Foreground display requires an interactive terminal. "
                           "Run bash scripts/run_afr_fre_server.sh directly, without nohup, &, pipes or output redirection.")
    os.chdir(run.ROOT)
    jobs = []
    for arm in args.arms:
        cfg = run.recipe(args, arm)
        path = run.check_existing(cfg, args.resume)
        command = [sys.executable, "-u", "-m", "experiments.afr_fre.train", "--config", str(path)]
        if execution.runtime != "native":
            command[3] = "experiments.afr_fre.fast_train"
            command.extend(["--runtime", execution.runtime])
        if args.resume:
            command.append("--resume")
        jobs.append((cfg, path, command))
    if args.dry_run:
        for cfg, path, command in jobs:
            print(shlex.join(command), flush=True)
            print(f"Unchanged recipe: {path}; training runtime={execution.runtime}", flush=True)
        return
    from experiments.local_band_transfer_v2.run import check_gpu_idle
    with (run.ROOT / ".afr_fre.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for cfg, path, command in jobs:
            check_gpu_idle()
            run.check_existing(cfg, args.resume)
            if not path.exists():
                atomic_json(path, cfg)
            log_path = path.parent / "console.log"
            print(f"FOREGROUND: arm={cfg['arm']}; total epochs={cfg['epochs']}; "
                  f"batch{cfg['batch_size']} x accumulate{cfg['accumulate']}; "
                  f"constant LRs={cfg['backbone_lr']:g}/{cfg['new_lr']:g}; resume={args.resume}; "
                  f"runtime={execution.runtime}", flush=True)
            print(f"Terminal log: {log_path}", flush=True)
            interactive = terminal_command(command, log_path)
            if interactive == command:
                print("WARNING: script utility unavailable; live terminal works, but console.log is not captured. "
                      "CSV/history/checkpoints remain enabled.", flush=True)
            try:
                subprocess.run(interactive, cwd=run.ROOT, check=True)
            except subprocess.CalledProcessError as error:
                raise SystemExit(error.returncode) from None
            except KeyboardInterrupt:
                raise SystemExit(130) from None


if __name__ == "__main__":
    main()
