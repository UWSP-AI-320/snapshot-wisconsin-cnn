"""Analyse saved test predictions (no retraining). Owner: Evaluation lead.

Reads results/runs.csv and results/predictions/*.csv (one file per run, with
is_night, is_common and the top-3 classes), then writes:

  results/eval_runs.csv     one row per run: every metric below, per seed
  results/summary.csv       mean and std over seeds per experiment/setting/split
                            (RQ1: B0 grouped vs. random; RQ3: ablations)
  results/rq2.csv           RQ2 per setting: common vs. uncommon recall,
                            day vs. night macro-F1 and accuracy (mean, std)
  results/rq2_daynight_by_class.csv
                            day vs. night recall per class, per setting
                            (mean over seeds), with the test counts; classes
                            seen fewer than MIN_FRAMES times by day or by night
                            are marked unreliable. usual_time is when the class
                            is mostly photographed; recall_usual_time and
                            recall_unusual_time compare the two
  results/per_class.csv     precision / recall / F1 per class, per setting
                            (mean over seeds)
  results/confusion/<experiment>_<setting>_<split>.csv
                            confusion matrix, rows = true, columns = predicted,
                            counts averaged over seeds

Metrics per run: macro-F1, accuracy, top-3 accuracy, common and uncommon
recall (blank excluded from both), day and night macro-F1 and accuracy, mean
top-1 probability on correct and on wrong predictions. Night = IR frame
(see docs/pipeline.md). All metrics come from src/metrics.py.

Label audit (once results/audit/audit_<student>.csv files are filled in; see
scripts/make_audit_sample.py). Skipped while no labels are filled in.
  results/audit_results.csv one row per volunteer class (+ ALL): photos
                            audited, "unknown" answers, disagreements with the
                            volunteer label and the disagreement rate
  results/audit_summary.csv Fleiss' kappa on the shared photos, overall
                            disagreement, and B0 grouped macro-F1 on the audited
                            photos under volunteer vs. team labels (3 seeds)
The team label of a shared photo is the majority of the three students
(unknown if all three differ); "unknown" photos are left out of the
disagreement and macro-F1 numbers.

Usage: python scripts/evaluate.py
"""

import re

import numpy as np
import pandas as pd

import _path  # noqa: F401
from src import metrics
from src.config import RESULTS_DIR
from src.data import load_class_names, load_index, parse_animal_label

PRED_DIR = RESULTS_DIR / "predictions"
AUDIT_DIR = RESULTS_DIR / "audit"
CONF_DIR = RESULTS_DIR / "confusion"
BLANK = "blank"
MIN_FRAMES = 30  # per test set, for a class's day or night recall to count
KEYS = ["experiment", "setting", "split"]
RUN_RE = re.compile(r"^(?P<experiment>[^_]+)_(?P<setting>.+)_(?P<split>grouped|random)_s(?P<seed>\d+)$")


def load_runs(class_names) -> list[dict]:
    """Every run in runs.csv that has a predictions file."""
    runs = pd.read_csv(RESULTS_DIR / "runs.csv").drop_duplicates("run_name", keep="last")
    out = []
    for r in runs.itertuples(index=False):
        f = PRED_DIR / f"{r.run_name}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, dtype={"image_id": str})
        top3 = d[["top1_label", "top2_label", "top3_label"]].eq(d["label"], axis=0).any(axis=1)
        out.append({"run_name": r.run_name, "experiment": r.experiment, "setting": r.setting,
                    "split": r.split, "seed": int(r.seed), "val_macro_f1": r.val_macro_f1,
                    "pred": d.assign(in_top3=top3)})
    missing = set(runs.run_name) - {o["run_name"] for o in out}
    if missing:
        print(f"note: no predictions file for {sorted(missing)}")
    return out


def run_metrics(d: pd.DataFrame, class_names) -> dict:
    y, p = d["y_true"].to_numpy(), d["y_pred"].to_numpy()
    animal = d["label"] != BLANK
    common = sorted(d.loc[animal & d["is_common"], "y_true"].unique())
    uncommon = sorted(d.loc[animal & ~d["is_common"], "y_true"].unique())
    night = d["is_night"].to_numpy(bool)
    ok = d["correct"].to_numpy(bool)
    return {
        "macro_f1": metrics.macro_f1(y, p),
        "accuracy": metrics.accuracy(y, p),
        "top3_accuracy": float(d["in_top3"].mean()),
        "common_recall": metrics.group_recall(y, p, common),
        "uncommon_recall": metrics.group_recall(y, p, uncommon),
        "day_macro_f1": metrics.subgroup_macro_f1(y, p, ~night),
        "night_macro_f1": metrics.subgroup_macro_f1(y, p, night),
        "day_accuracy": metrics.accuracy(y[~night], p[~night]),
        "night_accuracy": metrics.accuracy(y[night], p[night]),
        "conf_correct": float(d.loc[ok, "top1_prob"].mean()),
        "conf_wrong": float(d.loc[~ok, "top1_prob"].mean()),
        "n_test": len(d),
    }


def mean_std(df: pd.DataFrame, cols) -> pd.DataFrame:
    g = df.groupby(KEYS, sort=False)
    out = g.agg(n_seeds=("seed", "nunique"))
    for c in cols:
        out[f"{c}_mean"] = g[c].mean()
        out[f"{c}_std"] = g[c].std()
    return out.reset_index()


def daynight_by_class(runs, class_names) -> pd.DataFrame:
    rows = []
    for r in runs:
        d = r["pred"]
        for ci, name in enumerate(class_names):
            for when, mask in (("day", ~d["is_night"]), ("night", d["is_night"])):
                sub = d[mask & (d["y_true"] == ci)]
                rows.append({**{k: r[k] for k in KEYS}, "seed": r["seed"], "class": name,
                             "when": when, "n": len(sub),
                             "recall": sub["correct"].mean() if len(sub) else np.nan})
    long = pd.DataFrame(rows)
    wide = long.pivot_table(index=KEYS + ["class"], columns="when", values=["recall", "n"],
                            aggfunc="mean", sort=False)
    wide.columns = [f"{v}_{w}" for v, w in wide.columns]
    wide = wide.reset_index()
    wide["n_day"] = wide["n_day"].round().astype(int)
    wide["n_night"] = wide["n_night"].round().astype(int)
    wide["night_minus_day"] = wide["recall_night"] - wide["recall_day"]
    wide["reliable"] = (wide["n_day"] >= MIN_FRAMES) & (wide["n_night"] >= MIN_FRAMES)
    # When is this class usually photographed? (from the test counts)
    wide["usual_time"] = np.where(wide["n_night"] >= wide["n_day"], "night", "day")
    usual_night = wide["usual_time"] == "night"
    wide["recall_usual_time"] = np.where(usual_night, wide["recall_night"], wide["recall_day"])
    wide["recall_unusual_time"] = np.where(usual_night, wide["recall_day"], wide["recall_night"])
    order = {c: i for i, c in enumerate(class_names)}
    return wide.sort_values(KEYS + ["class"], key=lambda s: s.map(order) if s.name == "class" else s,
                            kind="stable")[KEYS + ["class", "n_day", "n_night", "recall_day",
                                                   "recall_night", "night_minus_day", "usual_time",
                                                   "recall_usual_time", "recall_unusual_time",
                                                   "reliable"]]


def per_class(runs, class_names) -> pd.DataFrame:
    parts = []
    for r in runs:
        d = r["pred"]
        rep = metrics.per_class_report(d["y_true"], d["y_pred"], class_names)
        parts.append(rep.assign(**{k: r[k] for k in KEYS}, seed=r["seed"]))
    df = pd.concat(parts)
    out = (df.groupby(KEYS + ["class"], sort=False)[["precision", "recall", "f1", "support"]]
           .mean().reset_index())
    out["support"] = out["support"].round().astype(int)
    return out


def write_confusions(runs, class_names) -> int:
    CONF_DIR.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple, list] = {}
    for r in runs:
        d = r["pred"]
        cm = metrics.confusion(d["y_true"], d["y_pred"], len(class_names))
        groups.setdefault(tuple(r[k] for k in KEYS), []).append(cm)
    for (exp, setting, split), cms in groups.items():
        m = pd.DataFrame(np.mean(cms, axis=0).round(1), index=class_names, columns=class_names)
        m.index.name = "true \\ predicted"
        m.to_csv(CONF_DIR / f"{exp}_{setting}_{split}.csv")
    return len(groups)


def load_audit(audit_dir=AUDIT_DIR) -> pd.DataFrame | None:
    """Filled-in audit rows from audit_<student>.csv, labels parsed to class codes."""
    files = [f for f in sorted(audit_dir.glob("audit_*.csv")) if f.name != "audit_template.csv"]
    if not files:
        return None
    a = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files])
    bad = []

    def parse(v):
        try:
            return parse_animal_label(v)
        except ValueError:
            bad.append(v)
            return None

    a["team"] = a["your_label"].map(parse)
    if bad:
        raise SystemExit(f"audit: unrecognised labels {sorted(set(bad))}; see results/audit/HOW_TO_LABEL.md")
    a = a[a["team"].notna()]
    return a if len(a) else None


def score_audit(a: pd.DataFrame, runs, class_names, audit_dir=AUDIT_DIR):
    shared = a[a["item"].str.startswith("S")]
    # Fleiss' kappa over the shared photos that every student labelled
    wide = shared.pivot_table(index="image_id", columns="assigned_to", values="team", aggfunc="first")
    kappa = metrics.fleiss_kappa(wide) if wide.shape[1] >= 2 else float("nan")

    def majority(labels):
        counts = labels.value_counts()
        return counts.index[0] if counts.iloc[0] >= 2 else "unknown"

    team = pd.concat([a[~a["item"].str.startswith("S")].set_index("image_id")["team"],
                      shared.groupby("image_id")["team"].agg(majority)])
    vol = load_index().set_index("image_id")["label"]
    t = pd.DataFrame({"team": team, "volunteer": vol.reindex(team.index)})
    t["unknown"] = t["team"] == "unknown"
    known = t[~t["unknown"]]
    known = known.assign(disagree=known["team"] != known["volunteer"])

    per = (t.groupby("volunteer").agg(audited=("team", "size"), unknown=("unknown", "sum"))
           .join(known.groupby("volunteer")["disagree"].sum().rename("disagree")).fillna(0))
    per.loc["ALL"] = per.sum()
    per = per.astype(int)
    per["disagree_rate"] = per["disagree"] / (per["audited"] - per["unknown"]).replace(0, np.nan)
    order = [c for c in class_names if c in per.index] + ["ALL"]
    per = per.loc[order].reset_index().rename(columns={"index": "volunteer_label",
                                                       "volunteer": "volunteer_label"})

    # B0 on the audited photos: volunteer labels vs. team labels
    code = {c: i for i, c in enumerate(class_names)}
    f1_vol, f1_team = [], []
    for r in runs:
        if r["experiment"] != "B0" or r["split"] != "grouped":
            continue
        d = r["pred"].set_index("image_id").reindex(known.index)
        y_pred = d["y_pred"].to_numpy()
        f1_vol.append(metrics.macro_f1(known["volunteer"].map(code).to_numpy(), y_pred))
        f1_team.append(metrics.macro_f1(known["team"].map(code).to_numpy(), y_pred))
    summary = pd.DataFrame([
        {"metric": "photos_audited", "value": len(t)},
        {"metric": "photos_unknown", "value": int(t["unknown"].sum())},
        {"metric": "disagreement_rate", "value": known["disagree"].mean()},
        {"metric": "shared_photos_with_all_raters", "value": int(wide.dropna().shape[0])},
        {"metric": "fleiss_kappa_shared", "value": kappa},
        {"metric": "b0_macro_f1_volunteer_labels", "value": np.mean(f1_vol) if f1_vol else np.nan},
        {"metric": "b0_macro_f1_team_labels", "value": np.mean(f1_team) if f1_team else np.nan},
    ])
    return per, summary


def main() -> None:
    class_names = load_class_names()
    runs = load_runs(class_names)
    print(f"{len(runs)} runs with predictions")

    per_run = pd.DataFrame([{**{k: r[k] for k in ("run_name", *KEYS, "seed", "val_macro_f1")},
                             **run_metrics(r["pred"], class_names)} for r in runs])
    per_run.to_csv(RESULTS_DIR / "eval_runs.csv", index=False, float_format="%.4f")

    main_cols = ["val_macro_f1", "macro_f1", "accuracy", "top3_accuracy", "conf_correct", "conf_wrong"]
    summary = mean_std(per_run, main_cols)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False, float_format="%.4f")

    rq2_cols = ["common_recall", "uncommon_recall", "day_macro_f1", "night_macro_f1",
                "day_accuracy", "night_accuracy"]
    rq2 = mean_std(per_run, rq2_cols)
    rq2.to_csv(RESULTS_DIR / "rq2.csv", index=False, float_format="%.4f")

    dn = daynight_by_class(runs, class_names)
    dn.to_csv(RESULTS_DIR / "rq2_daynight_by_class.csv", index=False, float_format="%.4f")
    pc = per_class(runs, class_names)
    pc.to_csv(RESULTS_DIR / "per_class.csv", index=False, float_format="%.4f")
    n_cm = write_confusions(runs, class_names)

    pd.set_option("display.width", 200)
    show = summary[KEYS + ["n_seeds"]].copy()
    for c in ("val_macro_f1", "macro_f1", "accuracy", "top3_accuracy"):
        show[c] = summary[f"{c}_mean"].map("{:.3f}".format) + " +/- " + summary[f"{c}_std"].map("{:.3f}".format)
    print("\nSummary (mean +/- std over seeds)\n" + show.to_string(index=False))
    r2 = rq2[KEYS].copy()
    for c in rq2_cols:
        r2[c] = rq2[f"{c}_mean"].round(3)
    print("\nRQ2\n" + r2.to_string(index=False))
    b0 = dn[(dn.experiment == "B0") & (dn.split == "grouped")]
    rel = b0[b0.reliable]
    print(f"\nB0 grouped, recall by class and time of day (reliable = >= {MIN_FRAMES} test frames each)\n"
          + b0.drop(columns=KEYS).round(3).to_string(index=False))
    print(f"Within-class mean over {len(rel)} reliable classes: day {rel.recall_day.mean():.3f}, "
          f"night {rel.recall_night.mean():.3f}; at the class's usual time "
          f"{rel.recall_usual_time.mean():.3f}, at its unusual time {rel.recall_unusual_time.mean():.3f}")
    allrel = dn[dn.reliable]
    usual = allrel.groupby(KEYS, sort=False)[["recall_usual_time", "recall_unusual_time"]].mean()
    print("\nRecall at each class's usual vs. unusual time of day (reliable classes)\n"
          + usual.round(3).to_string())
    print(f"\nWrote eval_runs.csv, summary.csv, rq2.csv, rq2_daynight_by_class.csv, per_class.csv "
          f"and {n_cm} confusion matrices to {RESULTS_DIR}")

    audit = load_audit()
    if audit is None:
        print("\nLabel audit: no labels filled in yet in results/audit/audit_<student>.csv; skipped")
        return
    per, s = score_audit(audit, runs, class_names)
    per.to_csv(RESULTS_DIR / "audit_results.csv", index=False, float_format="%.4f")
    s.to_csv(RESULTS_DIR / "audit_summary.csv", index=False, float_format="%.4f")
    print("\nLabel audit\n" + per.round(3).to_string(index=False) + "\n" + s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
