"""Compare candidate AdaIR summary metrics against a baseline."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_summary(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["dataset"]: row for row in csv.DictReader(handle)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()

    baseline = read_summary(args.baseline)
    candidate = read_summary(args.candidate)
    common = [name for name in baseline if name in candidate]
    print(f"{'dataset':30s} {'base_psnr':>10s} {'new_psnr':>10s} {'delta':>9s} {'base_ssim':>10s} {'new_ssim':>10s} {'delta':>9s}")
    for name in common:
        base_psnr, new_psnr = float(baseline[name]["psnr"]), float(candidate[name]["psnr"])
        base_ssim, new_ssim = float(baseline[name]["ssim"]), float(candidate[name]["ssim"])
        print(
            f"{name:30s} {base_psnr:10.4f} {new_psnr:10.4f} {new_psnr-base_psnr:+9.4f} "
            f"{base_ssim:10.6f} {new_ssim:10.6f} {new_ssim-base_ssim:+9.6f}"
        )


if __name__ == "__main__":
    main()

