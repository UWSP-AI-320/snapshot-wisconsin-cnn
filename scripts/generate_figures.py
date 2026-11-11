"""Make every paper figure from saved results. Owner: Evaluation lead.

  figures/fig1_random_vs_grouped.png   B0 bar chart with error bars
  figures/fig2_confusion_b0.png        B0 grouped confusion matrix
  figures/table3_rq2.csv / .tex        day/night macro-F1, common/uncommon recall
  figures/table4_ablations.csv / .tex  every setting, mean +/- std, B0 marked
  figures/loss_curves.png              train loss and val macro-F1 per epoch
  figures/error_gallery/               candidate misclassified test images

Run scripts/evaluate.py first.

Usage: python scripts/generate_figures.py
"""

import _path  # noqa: F401


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
