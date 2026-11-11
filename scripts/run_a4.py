"""A4 augmentation: none, and standard + random grayscale (B0 = standard).
Grouped split, 2 seeds. Owner: Evaluation lead.

Usage: python scripts/run_a4.py --augmentation none [--seed 42]
"""

import argparse

import _path  # noqa: F401
from src.config import ABLATION_SEEDS, ablation
from src.train import run_experiment


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--augmentation", choices=["none", "grayscale"], required=True)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    seeds = [args.seed] if args.seed is not None else ABLATION_SEEDS
    for seed in seeds:
        run_experiment(ablation(experiment="A4", setting=f"aug={args.augmentation}",
                                augmentation=args.augmentation, seed=seed))


if __name__ == "__main__":
    main()
