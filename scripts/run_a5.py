"""A5 loss: class-weighted cross-entropy. Grouped split, 2 seeds.
Owner: Evaluation lead.

Usage: python scripts/run_a5.py [--seed 42]
"""

import argparse

import _path  # noqa: F401
from src.config import ABLATION_SEEDS, ablation
from src.train import run_experiment


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    seeds = [args.seed] if args.seed is not None else ABLATION_SEEDS
    for seed in seeds:
        run_experiment(ablation(experiment="A5", setting="class_weighted",
                                class_weighted=True, seed=seed))


if __name__ == "__main__":
    main()
