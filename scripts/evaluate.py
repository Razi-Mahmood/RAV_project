"""Entry point for evaluation. Usage: python scripts/evaluate.py --config configs/default.yaml"""
import argparse

from rav.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(f"Loaded config: {cfg}")
    # TODO: load checkpoint and compute metrics


if __name__ == "__main__":
    main()
