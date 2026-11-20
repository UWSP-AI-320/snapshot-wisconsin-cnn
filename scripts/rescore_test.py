"""Re-score the test set from saved best checkpoints (no retraining).

For every finished run in checkpoints/, rebuild its config from last.pt, load
best.pt (the checkpoint the run was tested with) and rewrite
results/predictions/<run>.csv in the current format, which includes the
top-3 classes and their softmax probabilities for each test image.

It checks each run against what was recorded: the predicted classes must
match the old predictions file (except exact ties between the top two
classes, which fp16 rounding can order either way) and the test macro-F1
must match runs.csv. It does not change runs.csv.

Usage:
  python scripts/rescore_test.py                 # every run
  python scripts/rescore_test.py --runs B0_baseline_grouped_s42 A2_blocks=6,residual_grouped_s43
"""

import argparse

import pandas as pd
import torch

import _path  # noqa: F401
from src import metrics
from src.config import CHECKPOINT_DIR, RESULTS_DIR, Config
from src.data import build_dataloaders
from src.models import build_model
from src.train import predict, save_test_predictions
from src.utils import get_device, set_seed

TIE = 1e-3  # top-1 and top-2 probabilities closer than this count as a tie


def rescore(run_dir, device, recorded: pd.DataFrame) -> dict:
    cfg = Config(**torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)["config"])
    name = cfg.run_name()
    set_seed(cfg.seed)
    data = build_dataloaders(cfg)
    model = build_model(cfg, len(data.class_names)).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    yt, pt, top_p, top_i, rows, _ = predict(model, data.test, device)

    old_file = RESULTS_DIR / "predictions" / f"{name}.csv"
    old = pd.read_csv(old_file).set_index("row").loc[rows] if old_file.exists() else None
    save_test_predictions(cfg, data.test_index, data.class_names, yt, pt, top_p, top_i, rows)

    f1 = metrics.macro_f1(yt, pt)
    rec = recorded.loc[name, "test_macro_f1"] if name in recorded.index else float("nan")
    changed = old["y_pred"].to_numpy() != pt if old is not None else None
    # fp16 autocast can flip the order of two classes whose probabilities tie
    tie = (top_p[:, 0] - top_p[:, 1]) < TIE
    return {"run": name, "n_test": len(yt), "test_macro_f1": round(f1, 4),
            "runs_csv_macro_f1": round(rec, 4),
            "pred_changed": int(changed.sum()) if old is not None else None,
            "changed_not_tie": int((changed & ~tie).sum()) if old is not None else None,
            "max_conf_diff": float((old["confidence"].to_numpy() - top_p[:, 0]).__abs__().max())
            if old is not None else None}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", help="run names (default: every run in checkpoints/)")
    args = p.parse_args()

    device = get_device()
    recorded = (pd.read_csv(RESULTS_DIR / "runs.csv").drop_duplicates("run_name", keep="last")
                .set_index("run_name"))
    dirs = sorted(d for d in CHECKPOINT_DIR.iterdir()
                  if d.is_dir() and (d / "best.pt").exists() and (d / "last.pt").exists())
    if args.runs:
        dirs = [d for d in dirs if d.name in set(args.runs)]
    out = []
    for d in dirs:
        r = rescore(d, device, recorded)
        out.append(r)
        print(f"{r['run']:40s} test macro-F1 {r['test_macro_f1']:.4f} (runs.csv {r['runs_csv_macro_f1']:.4f}) "
              f"| predictions changed {r['pred_changed']} ({r['changed_not_tie']} not ties) "
              f"| max confidence diff {r['max_conf_diff']:.4f}", flush=True)
    s = pd.DataFrame(out)
    bad = s[(s.changed_not_tie != 0) | ((s.test_macro_f1 - s.runs_csv_macro_f1).abs() > 5e-4)]
    print(f"\n{len(s)} runs re-scored; {len(bad)} differ from the recorded results")
    if len(bad):
        print(bad.to_string(index=False))


if __name__ == "__main__":
    main()
