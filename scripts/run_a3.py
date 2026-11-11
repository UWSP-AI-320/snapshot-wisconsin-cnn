"""A3 input resolution: 64 and 96 px (B0 = 128). Grouped split, 2 seeds.
Owner: Evaluation lead.

Usage: python scripts/run_a3.py --resolution 64 [--seed 42]
"""

import argparse

import _path  # noqa: F401
from src.config import ABLATION_SEEDS, ablation
from src.train import run_experiment


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--resolution", type=int, choices=[64, 96], required=True)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    seeds = [args.seed] if args.seed is not None else ABLATION_SEEDS
    for seed in seeds:
        run_experiment(ablation(experiment="A3", setting=f"res={args.resolution}",
                                resolution=args.resolution, seed=seed))


if __name__ == "__main__":
    main()
