"""Stage 4: combine detector + classifiers and score them like B0.

Every method predicts one label per image for the same 7,704 grouped-split
test images B0 was scored on, using src/metrics.py, so the numbers are
directly comparable with B0.

Methods
  full / frame        whole-frame classifier, each frame alone
  full / trigger      whole-frame classifier, probabilities averaged over the trigger
  md+crop / frame     blank if no animal box >= thr, else the crop classifier
  md+crop / trigger   blank if no frame in the trigger has a box >= thr, else
                      crop probabilities averaged over the detected frames
  hybrid / trigger    md+crop / trigger, but triggers with no detection fall
                      back to the whole-frame model instead of "blank"
  blend / trigger     like hybrid, but detected triggers use
                      w * crop + (1 - w) * whole-frame probabilities

Chosen on the validation split: the detector threshold (thr), the
logit-adjustment strength (tau: subtract tau * log(train prior) from the
log-probabilities, which helps rare classes) and the blend weight (w). The
test split is scored once per method.

Several runs per model (e.g. seeds) are averaged into an ensemble; --tta also
averages each run's prediction with its prediction on the flipped image.

Usage:
  python pretrained/evaluate.py --name round0 --full full_s42_224_e10 --crop crop_s42_224_e10
  python pretrained/evaluate.py --name round1 --tta \
      --full full_s42_288_e15 full_s43_288_e15 --crop crop_s42_224_e15 crop_s43_224_e15
"""

import argparse
import itertools

import numpy as np
import pandas as pd

from common import BLANK, BOXES, OUT_DIR, RESULTS_DIR, ROOT, load_class_names, load_index
from src import metrics

THRESHOLDS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
TAUS = (0.0, 0.25, 0.5, 0.75, 1.0)
WEIGHTS = (0.25, 0.5, 0.75)
CLASSES = load_class_names()
BLANK_IDX = CLASSES.index(BLANK)
METHODS = ["full / frame", "full / trigger", "md+crop / frame", "md+crop / trigger",
           "hybrid / trigger", "blend / trigger"]


def load_probs(tags, ids, tta):
    """Average probabilities over runs (and flips); NaN rows where a run has no score."""
    total, prior = None, None
    for tag in tags:
        z = np.load(OUT_DIR / f"probs_{tag}.npz", allow_pickle=True)
        p = z["probs"]
        if tta:
            if "probs_flip" not in z:
                raise SystemExit(f"{tag} has no flipped predictions; re-run without --tta")
            p = (p + z["probs_flip"]) / 2
        lookup = dict(zip(z["image_id"], range(len(z["image_id"]))))
        out = np.full((len(ids), len(CLASSES)), np.nan, dtype=np.float64)
        rows = [lookup.get(i) for i in ids]
        have = np.array([r is not None for r in rows])
        out[have] = p[[r for r in rows if r is not None]]
        total = out if total is None else total + out
        prior = z["train_prior"] if prior is None else prior
    return total / len(tags), prior


def adjust(probs, prior, tau):
    """Logit adjustment; returns adjusted log-scores."""
    with np.errstate(divide="ignore"):
        logp = np.log(probs)
        shift = np.where(prior > 0, np.log(np.maximum(prior, 1e-12)), 0.0)
    return logp - tau * shift


def softmax(s):
    s = np.nan_to_num(s, nan=-1e9, neginf=-1e9)
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def trigger_mean(df, scores, use):
    """Mean of softmax(scores) over the rows of each trigger where `use` is true."""
    p = np.where(use[:, None], softmax(scores), 0.0)
    cap = df["capture_id"].to_numpy()
    g = pd.DataFrame(p).groupby(cap).transform("sum").to_numpy()
    n = pd.Series(use.astype(int)).groupby(cap).transform("sum").to_numpy()
    return g / np.maximum(n, 1)[:, None], n > 0


def predict(df, method, thr, tau, w, P):
    full = adjust(P["full"], P["prior_full"], tau)
    crop = adjust(P["crop"], P["prior_crop"], tau)
    det = (df["md_conf"].to_numpy() >= thr) & ~np.isnan(P["crop"]).any(1)
    if method == "full / frame":
        return full.argmax(1)
    gf, _ = trigger_mean(df, full, np.ones(len(df), bool))
    if method == "full / trigger":
        return gf.argmax(1)
    if method == "md+crop / frame":
        return np.where(det, np.nan_to_num(crop, nan=-1e9).argmax(1), BLANK_IDX)
    gc, any_det = trigger_mean(df, crop, det)
    if method == "md+crop / trigger":
        return np.where(any_det, gc.argmax(1), BLANK_IDX)
    if method == "hybrid / trigger":
        return np.where(any_det, gc.argmax(1), gf.argmax(1))
    if method == "blend / trigger":
        return np.where(any_det, (w * gc + (1 - w) * gf).argmax(1), gf.argmax(1))
    raise ValueError(method)


def grid(method):
    thr = THRESHOLDS if method.startswith(("md", "hybrid", "blend")) else (None,)
    w = WEIGHTS if method.startswith("blend") else (None,)
    return itertools.product(thr, TAUS, w)


def describe(df, y_pred) -> dict:
    y = df["class_idx"].to_numpy()
    animal = df["label"] != BLANK
    com = sorted(df[animal & df.is_common].class_idx.unique())
    unc = sorted(df[animal & ~df.is_common].class_idx.unique())
    night = df["is_night"].to_numpy(bool)
    return {"macro_f1": metrics.macro_f1(y, y_pred), "accuracy": metrics.accuracy(y, y_pred),
            "common_recall": metrics.group_recall(y, y_pred, com),
            "uncommon_recall": metrics.group_recall(y, y_pred, unc),
            "day_macro_f1": metrics.subgroup_macro_f1(y, y_pred, ~night),
            "night_macro_f1": metrics.subgroup_macro_f1(y, y_pred, night)}


def b0_reference(test):
    rows, per_class = [], []
    for s in (42, 43, 44):
        p = pd.read_csv(ROOT / "results" / "predictions" / f"B0_baseline_grouped_s{s}.csv",
                        dtype={"image_id": str}).set_index("image_id").loc[test.image_id]
        rows.append(describe(test, p["y_pred"].to_numpy()))
        per_class.append(metrics.per_class_report(test.class_idx, p["y_pred"], CLASSES)["f1"].to_numpy())
    return pd.DataFrame(rows).mean().to_dict(), np.mean(per_class, axis=0)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True, help="suffix for the output files")
    a.add_argument("--full", nargs="+", required=True, help="whole-frame run tags")
    a.add_argument("--crop", nargs="+", required=True, help="crop run tags")
    a.add_argument("--tta", action="store_true", help="also average flipped predictions")
    args = a.parse_args()

    df = load_index().merge(pd.read_csv(BOXES, dtype={"image_id": str}), on="image_id")
    df = df.sort_values(["capture_id", "frame"]).reset_index(drop=True)
    parts = {s: df[df.split == s].reset_index(drop=True) for s in ("val", "test")}
    P = {}
    for s, d in parts.items():
        P[s] = {}
        for mode in ("full", "crop"):
            P[s][mode], P[s][f"prior_{mode}"] = load_probs(getattr(args, mode), d.image_id.to_numpy(),
                                                           args.tta)
        assert not np.isnan(P[s]["full"]).any(), "whole-frame probabilities missing"

    summary, best_preds = [], {}
    for m in METHODS:
        scored = [(metrics.macro_f1(parts["val"].class_idx,
                                    predict(parts["val"], m, t or 0, tau, w, P["val"])), t, tau, w)
                  for t, tau, w in grid(m)]
        val_f1, thr, tau, w = max(scored, key=lambda r: r[0])
        pred = predict(parts["test"], m, thr or 0, tau, w, P["test"])
        best_preds[m] = pred
        summary.append({"method": m, "thr": thr, "tau": tau, "w": w, "val_macro_f1": val_f1,
                        **describe(parts["test"], pred)})
        print(f"{m:18s} thr={thr} tau={tau} w={w} | val {val_f1:.4f} | "
              f"test {summary[-1]['macro_f1']:.4f}", flush=True)

    b0, b0_f1 = b0_reference(parts["test"])
    summary.insert(0, {"method": "B0 (from scratch, 3 seeds)", **b0})
    out = pd.DataFrame(summary).assign(full_runs=" ".join(args.full), crop_runs=" ".join(args.crop),
                                       tta=args.tta)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS_DIR / f"summary_{args.name}.csv", index=False)
    cols = ["method", "macro_f1", "accuracy", "common_recall", "uncommon_recall",
            "day_macro_f1", "night_macro_f1", "val_macro_f1"]
    print(out[cols].round(3).to_string(index=False))

    best = out.iloc[1:].sort_values("val_macro_f1").iloc[-1]["method"]
    test = parts["test"]
    pc = metrics.per_class_report(test.class_idx, best_preds[best], CLASSES).set_index("class")
    pc.insert(0, "b0_f1", b0_f1)
    pc.to_csv(RESULTS_DIR / f"per_class_{args.name}.csv")
    print(f"\nPer-class F1, B0 vs best-on-val method ({best})")
    print(pc[["b0_f1", "f1", "recall", "support"]].round(3).to_string())
    test.assign(y_pred=best_preds[best], pred_label=[CLASSES[i] for i in best_preds[best]],
                correct=best_preds[best] == test.class_idx, method=best)[
        ["image_id", "label", "capture_id", "is_common", "is_night", "md_conf", "y_pred",
         "pred_label", "correct", "method"]].to_csv(RESULTS_DIR / f"predictions_test_{args.name}.csv",
                                                    index=False)


if __name__ == "__main__":
    main()
