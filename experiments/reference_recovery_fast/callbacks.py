"""Resume balanced-best bookkeeping without the legacy best-macro scan."""
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback


class BalancedCheckpointResume(Callback):
    def __init__(self,best_callback):self.best_callback=best_callback

    def on_load_checkpoint(self,trainer,pl_module,checkpoint):
        states=checkpoint.setdefault('callbacks',{})
        active={callback.state_key for callback in trainer.callbacks}
        for key in list(states):
            if key.startswith('ModelCheckpoint{') and key not in active:del states[key]
        best=self.best_callback
        if best is None:return
        directory=Path(best.dirpath).resolve()
        files=list(directory.glob('best-balanced-*.ckpt'))
        saved=states.get(best.state_key,{})
        if not saved.get('best_model_path'):
            if files:raise RuntimeError('Balanced-best file exists but resume metadata is missing')
            return
        expected=Path(saved['best_model_path']).resolve()
        if (not expected.is_file() or expected.parent!=directory
                or len(files)!=1 or files[0].resolve()!=expected):
            raise RuntimeError(f'Saved balanced best is missing or ambiguous: {expected}')
        models=saved.get('best_k_models',{})
        if {Path(path).resolve() for path in models}!={expected}:
            raise RuntimeError('Balanced best_k_models disagrees with the saved path')
        score=saved.get('best_model_score')
        if score is None or not bool(torch.isfinite(torch.as_tensor(score))):
            raise RuntimeError('Invalid saved balanced-best score')
        if float(next(iter(models.values())))!=float(score):
            raise RuntimeError('Balanced-best score bookkeeping disagrees')
        # The rolling checkpoint is authoritative here. Initial copied best
        # weights retain their original header paths; never reload its callback
        # header over the deliberately rebased continuation metadata.
        print(f'Resuming balanced best: {expected.name}; score={float(score):.7f}',flush=True)
