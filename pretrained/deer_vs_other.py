"""Deer vs. other, with the DNR's 95% confidence rule.

The DNR will only use a classification made with at least 95% confidence. Each
photo is therefore either
  auto-labelled "deer" or "other" (calibrated confidence >= 0.95), or
  sent to "review" (below 0.95), where a person decides.

Pipeline:
 1. P(deer) per photo from the pretrained models, averaged over the photos of
    the trigger, as in evaluate.py's blend method: on triggers where the
    detector finds an animal, w * crop + (1 - w) * whole-frame probabilities;
    otherwise the whole-frame model alone. The crop runs may be the 15-class
    species models (deer column) or the binary deer models from
    train_deer.py; likewise the whole-frame runs.
 2. Calibration on the validation split: logistic (Platt) scaling of
    logit(P(deer)), so that "95% confident" means right about 95% of the time.
 3. Decision: "deer" if calibrated P(deer) >= t_deer, "other" if <= 0.05,
    else review. False positives (non-deer called deer) are the costly error,
    so t_deer is the lowest cutoff, never below 0.95 (the DNR's floor), that
    keeps deer PRECISION >= 99% on validation. The detector threshold and
    blend weight are chosen on validation to maximise deer recall (deer
    auto-labelled) under that constraint.
    By default a "deer" call also needs the detector to have found an animal
    in the trigger: in the first test, every false positive was an empty night
    trigger that the whole-frame model alone called deer.

Scored on the grouped test split (7,704 photos, 753 deer):
  coverage           share of photos auto-labelled
  accepted accuracy  share of auto-labelled photos that are right (target >= 0.95)
  deer precision     of photos auto-labelled deer, share that are deer
  deer recall (auto) share of all deer photos auto-labelled deer
  plus the same split by day/night, and a reliability table (calibration).

Writes results/deer/summary_{name}.csv, reliability_{name}.csv and
predictions_test_{name}.csv.

Usage:
  python pretrained/deer_vs_other.py --name species_models \
      --full full_s42_288_e15 full_s43_288_e15 --crop crop_s42_224_e15 crop_s43_224_e15
"""

import argparse
import itertools

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import BLANK, BOXES, OUT_DIR, RESULTS_DIR, load_class_names, load_index
from evaluate import trigger_mean

CLASSES = load_class_names()
DEER = CLASSES.index("DEER")
CONF = 0.95        # DNR: no call below 95% confidence
PRECISION = 0.99   # deer calls: at most 1% false positives (chosen with the team)
THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
OUT = RESULTS_DIR.parent / "deer"
EPS = 1e-6


def load_p_deer(tags, ids, tta=True):
    """P(deer) per photo, averaged over runs (and flips); NaN where a run has no score.

    Works for 15-class runs (takes the DEER column) and binary deer runs
    (probs has 2 columns: other, deer)."""
    total = None
    for tag in tags:
        z = np.load(OUT_DIR / f"probs_{tag}.npz", allow_pickle=True)
        p = z["probs"]
        if tta and "probs_flip" in z:
            p = (p + z["probs_flip"]) / 2
        p = p[:, 1] if p.shape[1] == 2 else p[:, DEER]
        look = dict(zip(z["image_id"], range(len(z["image_id"]))))
        rows = [look.get(i) for i in ids]
        out = np.full(len(ids), np.nan)
        have = np.array([r is not None for r in rows])
        out[have] = p[[r for r in rows if r is not None]]
        total = out if total is None else total + out
    return total / len(tags)


def as2(p):
    """Two-column (other, deer) probabilities for trigger_mean."""
    return np.log(np.clip(np.stack([1 - p, p], axis=1), EPS, 1))


def blend_p(df, full, crop, thr, w):
    """Trigger-level P(deer), and whether the detector found an animal in the trigger."""
    gf, _ = trigger_mean(df, as2(full), np.ones(len(df), bool))
    det = (df["md_conf"].to_numpy() >= thr) & ~np.isnan(crop)
    gc, any_det = trigger_mean(df, as2(np.nan_to_num(crop, nan=0.5)), det)
    p = np.where(any_det, w * gc[:, 1] + (1 - w) * gf[:, 1], gf[:, 1])
    return np.clip(p, EPS, 1 - EPS), any_det


def logit(p):
    return np.log(p / (1 - p))


def calibrate(p_val, y_val):
    lr = LogisticRegression(C=1e6).fit(logit(p_val)[:, None], y_val)
    return lambda p: lr.predict_proba(logit(p)[:, None])[:, 1]


def decide(q, t_deer=CONF, detected=None):
    """deer / other / review. With `detected`, a trigger where the detector found no
    animal is never called deer (it goes to review instead if P(deer) is high)."""
    deer = q >= t_deer
    if detected is not None:
        deer &= detected
    return np.where(deer, "deer", np.where(q <= 1 - CONF, "other", "review"))


def deer_cutoff(q, y, detected=None):
    """Lowest cutoff >= CONF whose deer precision on (q, y) is >= PRECISION (None if none)."""
    ok = np.ones(len(q), bool) if detected is None else detected
    for t in sorted(set(np.round(q[(q >= CONF) & ok], 6))):
        pick = (q >= t) & ok
        if pick.any() and y[pick].mean() >= PRECISION:
            return float(t)
    return None


def wilson_low(k, n, z=1.96):
    """95% lower confidence bound on a proportion k/n."""
    if n == 0:
        return np.nan
    p = k / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


def score(y, dec, night=None) -> dict:
    acc = dec != "review"
    right = ((dec == "deer") & (y == 1)) | ((dec == "other") & (y == 0))
    out = {"photos": len(y), "coverage": acc.mean(),
           "accepted_accuracy": right[acc].mean() if acc.any() else np.nan,
           "auto_deer": int((dec == "deer").sum()),
           "deer_precision": (y[dec == "deer"] == 1).mean() if (dec == "deer").any() else np.nan,
           "deer_precision_low95": wilson_low(int(((dec == "deer") & (y == 1)).sum()),
                                              int((dec == "deer").sum())),
           "deer_recall_auto": ((dec == "deer") & (y == 1)).sum() / max((y == 1).sum(), 1),
           "deer_to_review": int(((dec == "review") & (y == 1)).sum()),
           "deer_missed_as_other": int(((dec == "other") & (y == 1)).sum()),
           "other_wrongly_deer": int(((dec == "deer") & (y == 0)).sum()),
           "review": int((dec == "review").sum())}
    return out


def reliability(q, y, bins=(0, 0.05, 0.2, 0.5, 0.8, 0.95, 1.0001)):
    b = pd.cut(q, bins, right=False)
    return pd.DataFrame({"calibrated_p_deer": b, "deer": y}).groupby("calibrated_p_deer", observed=True) \
        .agg(photos=("deer", "size"), share_deer=("deer", "mean")).reset_index()


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True)
    a.add_argument("--full", nargs="+", required=True)
    a.add_argument("--crop", nargs="+", required=True)
    a.add_argument("--no-require-detection", dest="require_detection", action="store_false",
                   help="allow a deer call on triggers where the detector found no animal")
    args = a.parse_args()

    df = load_index().merge(pd.read_csv(BOXES, dtype={"image_id": str}), on="image_id")
    df = df.sort_values(["capture_id", "frame"]).reset_index(drop=True)
    parts = {s: df[df.split == s].reset_index(drop=True) for s in ("val", "test")}
    P = {s: (load_p_deer(args.full, d.image_id.to_numpy()), load_p_deer(args.crop, d.image_id.to_numpy()))
         for s, d in parts.items()}
    yv = (parts["val"].label == "DEER").to_numpy().astype(int)
    yt = (parts["test"].label == "DEER").to_numpy().astype(int)

    # choose detector threshold and blend weight on validation: most deer caught
    # with deer precision >= 99% (calibration and cutoff fitted on the same val photos)
    best = None
    for thr, w in itertools.product(THRESHOLDS, WEIGHTS):
        pv, dv = blend_p(parts["val"], *P["val"], thr, w)
        dv = dv if args.require_detection else None
        cal = calibrate(pv, yv)
        qv = cal(pv)
        t = deer_cutoff(qv, yv, dv)
        if t is None:
            continue
        s = score(yv, decide(qv, t, dv))
        key = (s["deer_recall_auto"], s["coverage"])
        if best is None or key > best[0]:
            best = (key, thr, w, cal, t, s)
    if best is None:
        raise SystemExit("no setting reaches 99% deer precision on validation")
    _, thr, w, cal, t_deer, sv = best

    pt, dt = blend_p(parts["test"], *P["test"], thr, w)
    qt = cal(pt)
    dec = decide(qt, t_deer, dt if args.require_detection else None)
    test = parts["test"]
    night = test.is_night.to_numpy(bool)
    rows = [{"split": "val", "subset": "all", **sv},
            {"split": "test", "subset": "all", **score(yt, dec)},
            {"split": "test", "subset": "day", **score(yt[~night], dec[~night])},
            {"split": "test", "subset": "night", **score(yt[night], dec[night])}]
    summ = pd.DataFrame(rows).assign(detector_thr=thr, blend_w=w, deer_cutoff=t_deer,
                                      full_runs=" ".join(args.full),
                                      crop_runs=" ".join(args.crop))
    OUT.mkdir(parents=True, exist_ok=True)
    summ.to_csv(OUT / f"summary_{args.name}.csv", index=False, float_format="%.4f")
    rel = reliability(qt, yt)
    rel.to_csv(OUT / f"reliability_{args.name}.csv", index=False, float_format="%.4f")
    test.assign(true=np.where(yt == 1, "deer", "other"), p_deer_raw=pt.round(4), p_deer=qt.round(4),
                decision=dec, correct=np.where(dec == "review", "",
                                               np.where((dec == "deer") == (yt == 1), "yes", "no")))[
        ["image_id", "capture_id", "label", "true", "is_night", "md_conf", "p_deer_raw", "p_deer",
         "decision", "correct"]].to_csv(OUT / f"predictions_test_{args.name}.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["split", "subset", "photos", "coverage", "accepted_accuracy", "auto_deer", "deer_precision",
            "deer_precision_low95", "deer_recall_auto", "deer_to_review", "deer_missed_as_other",
            "other_wrongly_deer", "review"]
    print(f"{args.name}: detector thr {thr}, blend w {w}, deer cutoff {t_deer:.4f} (calibrated P(deer))")
    print(summ[cols].round(3).to_string(index=False))
    print("\nReliability on test (calibrated P(deer) bin -> actual share of deer)")
    print(rel.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
