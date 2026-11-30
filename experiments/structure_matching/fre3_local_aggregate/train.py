"""Training adapter: reuse the validated L1/validation trainer, isolate provenance."""

from .runtime import VARIANTS,register,source_digest,training_data_digest


def main():
    # The shared trainer provides deterministic sampling, checkpoint checks,
    # optimizer grouping, and the five-family validation score. Its implementation
    # is left untouched; only its registry/provenance hooks are scoped to this study.
    from experiments.structure_matching import train as shared
    shared.VARIANTS=VARIANTS
    shared.register=register
    shared.source_digest=source_digest
    shared.training_data_digest=training_data_digest
    shared.main()


if __name__=='__main__':main()
