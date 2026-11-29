"""python -m experiments.hog_module_study.train [train_experiment options]."""

from .runtime import register


def main():
    register()
    from train_experiment import main as train
    train()


if __name__ == "__main__":
    main()
