"""Resumable native RGB-metric evaluation with PNG output, without RGB heads."""

from .runtime import setup


def main():
    setup()
    import evaluate_experiment
    from utils import evaluation_progress
    evaluate_experiment.evaluation_protocol = evaluation_progress.evaluation_protocol
    evaluate_experiment.main()


if __name__ == "__main__":
    main()
