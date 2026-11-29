"""Dedicated evaluator for restoration-state checkpoints."""

from .runtime import setup


def main():
    setup()
    from evaluate_experiment import main as evaluate
    evaluate()


if __name__ == "__main__":
    main()
