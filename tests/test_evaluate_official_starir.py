import csv
import json
import sys

import numpy as np
from PIL import Image
import torch

from experiments import evaluate_official_starir as entry
from experiments.starir_local_frequency.model import StarIR
from experiments.starir_local_frequency.runtime import source_digest


def test_raw_official_checkpoint_cpu_evaluation_and_resume(tmp_path, monkeypatch):
    """Synthetic images only; no real dataset, training, or GPU usage."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    digest_before = source_digest()
    try:
        root = tmp_path / "data"
        image = np.random.default_rng(7).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        for folder in ("denoise/bsd68", "derain/Rain100L/input", "derain/Rain100L/target",
                       "enhance/lol/input", "enhance/lol/target", "dehaze/input", "dehaze/target",
                       "deblur/gopro/input", "deblur/gopro/target"):
            path = root / folder
            path.mkdir(parents=True)
            Image.fromarray(image).save(path / "1.png")
        checkpoint = tmp_path / "official.ckpt"
        torch.save({"state_dict": {"net." + k: v for k, v in StarIR("baseline").state_dict().items()}},
                   checkpoint)
        monkeypatch.setattr(sys, "argv", ["evaluate", "--ckpt", str(checkpoint), "--cpu",
            "--data-root", str(root), "--output-root", str(tmp_path / "results"),
            "--denoise-sigmas", "25", "--save-images", "--resume-evaluation"])
        original_builder = entry.shared.build_model
        entry.main()
        entry.main()
        assert entry.shared.build_model is original_builder
        assert entry.VARIANT not in entry.shared.MODEL_MODULES
        directory = tmp_path / "results" / entry.VARIANT / "official"
        with (directory / "per_image_metrics.csv").open() as handle:
            assert len(list(csv.DictReader(handle))) == 5
        assert json.loads((directory / "evaluation_complete.json").read_text())["num_images"] == 5
        manifest = json.loads((directory / "evaluation_manifest.json").read_text())
        assert manifest["variant"] == entry.VARIANT
        assert manifest["official_starir_sources"]
        assert source_digest() == digest_before
    finally:
        torch.set_num_threads(previous_threads)
