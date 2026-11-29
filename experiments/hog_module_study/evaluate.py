"""Dedicated evaluator: registers new variants and fingerprints their sources."""

from .runtime import setup


def main():
    setup()
    from evaluate_experiment import main as evaluate
    evaluate()


if __name__ == "__main__":
    main()
