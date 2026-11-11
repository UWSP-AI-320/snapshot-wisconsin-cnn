"""B0 baseline. 3 seeds on each split. Owner: Model lead.

Usage:
  python scripts/run_b0.py --split grouped            # all 3 seeds
  python scripts/run_b0.py --split random --seed 42   # one seed
"""

import argparse

import _path  # noqa: F401
from src.config import B0, B0_SEEDS, ablation
from src.train import run_experiment


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["grouped", "random"], default="grouped")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    seeds = [args.seed] if args.seed is not None else B0_SEEDS
    for seed in seeds:
        run_experiment(ablation(split=args.split, seed=seed))


if __name__ == "__main__":
    main()
