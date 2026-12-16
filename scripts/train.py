"""Entry point for training. Usage: python scripts/train.py --config configs/default.yaml"""
import argparse

from rav.utils.config import load_config
from rav.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    print(f"Loaded config: {cfg}")
    # TODO: build dataset, model, and training loop


if __name__ == "__main__":
    main()
