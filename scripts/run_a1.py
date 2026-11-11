"""A1 depth: 3 and 6 blocks (B0 = 4). Grouped split, 2 seeds. Owner: Model lead.

Usage: python scripts/run_a1.py --blocks 6 [--seed 42]
"""

import argparse

import _path  # noqa: F401
from src.config import ABLATION_SEEDS, ablation
from src.train import run_experiment


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", type=int, choices=[3, 6], required=True)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    seeds = [args.seed] if args.seed is not None else ABLATION_SEEDS
    for seed in seeds:
        run_experiment(ablation(experiment="A1", setting=f"blocks={args.blocks}",
                                blocks=args.blocks, seed=seed))


if __name__ == "__main__":
    main()
