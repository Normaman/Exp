"""Native training with an explicit, independently fingerprinted runtime adapter."""
from __future__ import annotations

import argparse
import json
import sys
import time

from utils.evaluation_progress import atomic_json, file_digest
from . import train
from .fast_runtime import BACKENDS, install, validate_resume


def experiment_class(backend):
    class EquivalentStudyExperiment(train.StudyExperiment):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.fast_runtime = dict(install(self.net, backend), entry_sha256=file_digest(__file__))
            self.runtime_transition = "new_run"

        def on_save_checkpoint(self, checkpoint):
            super().on_save_checkpoint(checkpoint)
            checkpoint["afr_fre_fast_runtime"] = self.fast_runtime

        def on_load_checkpoint(self, checkpoint):
            super().on_load_checkpoint(checkpoint)
            self.runtime_transition = validate_resume(checkpoint, self.fast_runtime)

        def on_fit_start(self):
            super().on_fit_start()
            path = self.results / "runtime_transitions.json"
            records = json.loads(path.read_text()) if path.exists() else []
            records.append(dict(time_unix=time.time(), runtime=self.fast_runtime,
                transition=self.runtime_transition, global_step=int(self.global_step),
                note="Original recipe/model/optimizer state preserved; eval uses original forwards"))
            atomic_json(path, records)
            print("EQUIVALENT TRAINING RUNTIME: " + json.dumps(records[-1]), flush=True)

    return EquivalentStudyExperiment


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--runtime", choices=BACKENDS, required=True)
    runtime, remaining = parser.parse_known_args()

    train.StudyExperiment = experiment_class(runtime.runtime)
    sys.argv = [sys.argv[0], *remaining]
    train.main()


if __name__ == "__main__":
    main()
