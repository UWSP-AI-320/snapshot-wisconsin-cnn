"""Analyse saved test predictions (no retraining). Owner: Evaluation lead.

Reads results/predictions/*.csv and data/processed/index.csv, then writes:
  results/summary.csv     mean +/- std per experiment/setting/split (RQ1, RQ3)
  results/rq2.csv         day vs. night macro-F1, common vs. uncommon recall
  results/per_class.csv   precision/recall per class for B0 grouped
  results/audit_results.csv  disagreement per class, Fleiss' kappa,
                             B0 macro-F1 under volunteer vs. team labels

All numbers come from src/metrics.py.

Usage: python scripts/evaluate.py
"""

import _path  # noqa: F401


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
