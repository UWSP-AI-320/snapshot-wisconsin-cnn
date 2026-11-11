"""Week 3 smoke test: train B0 end to end and plot the loss curve.

Trains B0 on the grouped split for --epochs epochs, optionally stopping each
epoch after --max-batches batches (for a quick check on CPU). Writes:
  results/smoke/...                 history and runs row (never the real runs.csv)
  figures/b0_smoke_loss.png         per-batch training loss with a moving average

The test set is never used.

Usage:
  python scripts/smoke_test.py                       # 1 full epoch
  python scripts/smoke_test.py --max-batches 40      # quick CPU check
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import _path  # noqa: F401
from src.config import FIGURES_DIR, RESULTS_DIR, ablation
from src.train import run_experiment


def plot(run_name: str, out) -> None:
    b = pd.read_csv(RESULTS_DIR / "smoke" / "history" / f"{run_name}_batches.csv")
    h = pd.read_csv(RESULTS_DIR / "smoke" / "history" / f"{run_name}.csv")
    step = range(1, len(b) + 1)
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.plot(step, b["loss"], color="#9db4d0", lw=1, label="batch loss")
    ax.plot(step, b["loss"].rolling(10, min_periods=1).mean(), color="#1f4e8c", lw=2,
            label="10-batch moving average")
    ax.set_xlabel("training batch")
    ax.set_ylabel("cross-entropy loss")
    val = ", ".join(f"epoch {r.epoch}: {r.val_macro_f1:.3f}" for r in h.itertuples())
    ax.set_title(f"B0 smoke test (val macro-F1 {val})", fontsize=10)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-batches", type=int, default=None)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    # max_batches must be set for results to go to results/smoke/; a full epoch
    # uses a number larger than the number of batches.
    cfg = ablation(experiment="SMOKE", setting="b0", max_epochs=args.epochs,
                   max_batches=args.max_batches or 10**9, num_workers=args.workers)
    run_experiment(cfg)
    FIGURES_DIR.mkdir(exist_ok=True)
    out = FIGURES_DIR / "b0_smoke_loss.png"
    plot(cfg.run_name(), out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
