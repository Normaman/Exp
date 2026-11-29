"""Native evaluation CLI with band-residual checkpoint registration."""

from .runtime import setup


def main():
    setup()
    from evaluate_experiment import main as evaluate
    evaluate()


if __name__ == "__main__":
    main()
