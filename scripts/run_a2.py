"""A2 residual: 6 blocks with skip connections (compare with A1 blocks=6).
Grouped split, 2 seeds. Owner: Model lead.

Usage: python scripts/run_a2.py [--seed 42]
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
        run_experiment(ablation(experiment="A2", setting="blocks=6,residual",
                                blocks=6, residual=True, seed=seed))


if __name__ == "__main__":
    main()
