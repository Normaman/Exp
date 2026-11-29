"""Evaluate new KBA arms (or their RGB carrier), saving resumable PNG results."""

from .runtime import setup


def main():
    setup()
    import evaluate_experiment
    from utils import evaluation_progress
    # The evaluator may already have been imported by a caller. Refresh its
    # bound function so it records the same provenance as the queue reader.
    evaluate_experiment.evaluation_protocol = evaluation_progress.evaluation_protocol
    evaluate_experiment.main()


if __name__ == "__main__":
    main()
