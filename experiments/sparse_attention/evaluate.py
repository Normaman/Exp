"""Resumable paired evaluation; PNGs are enabled by the study queue."""

from .runtime import setup


def require_full_sparse_checkpoint(path):
    """Never evaluate a partial mask schedule as the final sparse architecture."""
    import math
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    variant = payload.get("hyper_parameters", {}).get("model_variant", "")
    if variant == "cart_ablation_sparse_attention_tksa":
        progress = payload.get("state_dict", {}).get("net.decoder_level1.2.attn.sparse_progress")
        if progress is None or not math.isclose(float(progress), 1., abs_tol=1e-7):
            raise RuntimeError("Checkpoint has not reached full sparse masking; finish the sparse warmup first")


def main():
    setup()
    import evaluate_experiment
    from utils import evaluation_progress
    args = evaluate_experiment.build_parser().parse_args()
    if not args.identity_baseline and args.ckpt is not None:
        require_full_sparse_checkpoint(args.ckpt)
    evaluate_experiment.evaluation_protocol = evaluation_progress.evaluation_protocol
    evaluate_experiment.main()


if __name__ == "__main__":
    main()
