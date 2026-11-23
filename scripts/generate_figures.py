"""Make every paper figure and table from saved results. Owner: Evaluation lead.

  figures/fig1_random_vs_grouped.png   RQ1: B0 macro-F1 and accuracy, grouped vs. random
  figures/fig2_confusion_b0.png        B0 grouped confusion matrix (row %, mean of 3 seeds)
  figures/fig3_ablations.png           RQ3: test macro-F1 per setting, mean +/- std, seeds
  figures/fig4_rq2_classes.png         RQ2: B0 recall per animal, common vs. uncommon
  figures/fig5_rq2_daynight.png        RQ2: B0 recall by day and by night, per animal
  figures/loss_curves.png              B0 grouped: train/val loss and val macro-F1 per epoch
  figures/val_curves_all.png           val macro-F1 per epoch for every setting vs. B0
  figures/table3_rq2.csv / .tex        RQ2 per setting: common/uncommon recall, day/night
  figures/table4_ablations.csv / .tex  every setting, mean +/- std, change vs. B0
  figures/error_gallery/<true>_as_<pred>.png
                                       most confident B0 mistakes for the top confusions

Run scripts/evaluate.py first; this script only reads its outputs, the
training histories and (for the gallery) the processed image array.

Usage: python scripts/generate_figures.py
"""

import matplotlib
import numpy as np
import pandas as pd

import _path  # noqa: F401
from src.config import DATA_DIR, FIGURES_DIR, RESULTS_DIR
from src.data import load_class_names

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference palette (dataviz skill), light mode.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, INK, INK2, GRID = "#8a8985", "#0b0b0b", "#52514e", "#e4e3df"
SURFACE = "#ffffff"

NAMES = {  # dataset label -> animal name (same as reports/B0_test_predictions.xlsx)
    "DEER": "White-tailed deer", "SQUIRRELSANDCHIPMUNKS": "Squirrels & chipmunks",
    "RACCOON": "Raccoon", "TURKEY": "Wild turkey", "COTTONTAIL": "Eastern cottontail",
    "COYOTE": "Coyote", "ELK": "Elk", "blank": "No animal (blank)", "BEAR": "Black bear",
    "SNOWSHOEHARE": "Snowshoe hare", "FOXRED": "Red fox", "OPOSSUM": "Virginia opossum",
    "PORCUPINE": "Porcupine", "FOXGRAY": "Gray fox", "BOBCAT": "Bobcat",
}
SETTING_LABELS = {
    ("B0", "baseline"): "B0 baseline (4 blocks, 128 px)",
    ("A1", "blocks=3"): "A1: 3 blocks", ("A1", "blocks=6"): "A1: 6 blocks",
    ("A2", "blocks=6,residual"): "A2: 6 blocks + residual",
    ("A3", "res=64"): "A3: 64 px input", ("A3", "res=96"): "A3: 96 px input",
    ("A4", "aug=none"): "A4: no augmentation", ("A4", "aug=grayscale"): "A4: + random grayscale",
    ("A5", "class_weighted"): "A5: class-weighted loss",
}
EXP_ORDER = ["B0", "A1", "A2", "A3", "A4", "A5"]
B0_SEEDS = (42, 43, 44)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 200,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
})


def label(exp, setting):
    return SETTING_LABELS.get((exp, setting), f"{exp}: {setting}")


def save(fig, name):
    fig.savefig(FIGURES_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}")


def bar_ends(ax, bars):
    """Round the data end of each bar a little (thin marks, quiet ends)."""
    for b in bars:
        b.set_linewidth(0)


# ----------------------------------------------------------------- figure 1 (RQ1)
def fig1(runs):
    b0 = runs[runs.experiment == "B0"]
    metrics = [("macro_f1", "Test macro-F1"), ("accuracy", "Test accuracy"),
               ("top3_accuracy", "Top-3 accuracy")]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    w, gap = 0.36, 0.04
    for j, (split, color, name) in enumerate([("grouped", BLUE, "Grouped split (by capture event)"),
                                              ("random", ORANGE, "Random image-level split")]):
        s = b0[b0.split == split]
        x = np.arange(len(metrics)) + (j - 0.5) * (w + gap)
        means = [s[m].mean() for m, _ in metrics]
        sds = [s[m].std() for m, _ in metrics]
        bars = ax.bar(x, means, w, color=color, label=name, yerr=sds, capsize=3,
                      error_kw={"elinewidth": 1, "ecolor": INK2})
        bar_ends(ax, bars)
        for xi, (m, _) in zip(x, metrics):
            ax.scatter(np.full(len(s), xi), s[m], s=10, color=INK, zorder=3, linewidths=0)
        for xi, v, sd in zip(x, means, sds):
            ax.text(xi, v + sd + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(np.arange(len(metrics)), [t for _, t in metrics])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score (mean of 3 seeds)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("RQ1: a random split overstates B0's performance")
    fig.text(0.01, -0.03, "Bars: mean of seeds 42-44; error bars: ±1 std; dots: individual seeds. "
             "Same 15 classes and model in both splits.", fontsize=7, color=INK2)
    save(fig, "fig1_random_vs_grouped.png")


# ----------------------------------------------------------------- figure 2 (confusion)
def fig2(classes):
    cm = pd.read_csv(RESULTS_DIR / "confusion" / "B0_baseline_grouped.csv", index_col=0)
    pct = cm.div(cm.sum(axis=1), axis=0) * 100
    names = [NAMES[c] for c in classes]
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    im = ax.imshow(pct.to_numpy(), cmap="Blues", vmin=0, vmax=100)
    ax.grid(False)
    for i in range(len(classes)):
        for k in range(len(classes)):
            v = pct.iat[i, k]
            if v >= 0.5:
                ax.text(k, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v >= 55 else INK)
    ax.set_xticks(range(len(classes)), names, rotation=50, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(classes)), names, fontsize=7.5)
    ax.set_xlabel("Predicted animal")
    ax.set_ylabel("True animal")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(7.5, color=INK2, lw=0.8)  # common (incl. blank) above, uncommon below
    ax.axvline(7.5, color=INK2, lw=0.8)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("% of the true animal's test photos", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("B0 confusion matrix, grouped test split (row %, mean of 3 seeds)")
    ax.text(0, -0.30, "Lines separate the 7 common species and blank (top/left) from the "
            "7 uncommon species. Cells under 0.5% are left empty.", fontsize=7, color=INK2,
            transform=ax.transAxes)
    save(fig, "fig2_confusion_b0.png")


# ----------------------------------------------------------------- figure 3 (RQ3)
def fig3(runs, summary):
    s = summary[summary.split == "grouped"].copy()
    s["label"] = [label(e, st) for e, st in zip(s.experiment, s.setting)]
    s = s.sort_values("macro_f1_mean")
    b0 = s[s.experiment == "B0"].macro_f1_mean.iloc[0]
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    y = np.arange(len(s))
    colors = [GRAY if e == "B0" else BLUE for e in s.experiment]
    bars = ax.barh(y, s.macro_f1_mean, 0.62, color=colors, xerr=s.macro_f1_std, capsize=2.5,
                   error_kw={"elinewidth": 1, "ecolor": INK2})
    bar_ends(ax, bars)
    g = runs[runs.split == "grouped"]
    for yi, (e, st) in zip(y, zip(s.experiment, s.setting)):
        v = g[(g.experiment == e) & (g.setting == st)].macro_f1
        ax.scatter(v, np.full(len(v), yi), s=10, color=INK, zorder=3, linewidths=0)
    for yi, m, sd in zip(y, s.macro_f1_mean, s.macro_f1_std.fillna(0)):
        d = m - b0
        txt = f"{m:.3f}" + ("" if abs(d) < 1e-9 else f"  ({d:+.3f})")
        ax.text(m + sd + 0.008, yi, txt, va="center", fontsize=7.5, color=INK)
    ax.axvline(b0, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_yticks(y, s.label)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Test macro-F1, grouped split")
    ax.grid(axis="y", visible=False)
    ax.set_title("RQ3: effect of each design change on test macro-F1")
    fig.text(0.01, -0.03, "Bars: mean over seeds (B0: 3, ablations: 2); error bars ±1 std; dots: seeds; "
             "dashed line and (±): change vs. B0.", fontsize=7, color=INK2)
    save(fig, "fig3_ablations.png")


# ----------------------------------------------------------------- figure 4 (RQ2 classes)
def fig4(classes):
    pc = pd.read_csv(RESULTS_DIR / "per_class.csv")
    b0 = pc[(pc.experiment == "B0") & (pc.split == "grouped")].set_index("class").loc[classes]
    common = classes[:8]
    groups = [("Common species and blank", [c for c in common], BLUE),
              ("Uncommon species", [c for c in classes if c not in common], ORANGE)]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ypos, labels, y = [], [], 0
    for gname, cl, color in groups:
        cl = sorted(cl, key=lambda c: -b0.loc[c, "recall"])  # best first (axis is inverted)
        ys = np.arange(y, y + len(cl))
        bars = ax.barh(ys, b0.loc[cl, "recall"], 0.66, color=color, label=gname)
        bar_ends(ax, bars)
        for yi, c in zip(ys, cl):
            r, n = b0.loc[c, "recall"], b0.loc[c, "support"]
            ax.text(r + 0.01, yi, f"{r:.0%}  (n={n})", va="center", fontsize=7.5, color=INK)
        mean = b0.loc[[c for c in cl if c != "blank"], "recall"].mean()  # as in rq2.csv
        ax.plot([mean, mean], [ys[0] - 0.45, ys[-1] + 0.45], color=INK2, lw=1, ls=(0, (3, 2)))
        ax.text(mean, ys[0] - 0.55, f"species mean {mean:.0%}", ha="center", va="bottom",
                fontsize=7, color=INK2)
        ypos += list(ys)
        labels += [NAMES[c] for c in cl]
        y += len(cl) + 1.2
    ax.set_yticks(ypos, labels)
    ax.invert_yaxis()  # common species on top
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_xlabel("Recall (share of the animal's test photos classified correctly)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("RQ2: B0 recall by animal, grouped split (mean of 3 seeds)")
    fig.text(0.01, -0.02, "n = test photos per animal. Dashed lines: unweighted mean recall over the "
             "species in each group, blank excluded (as in rq2.csv).", fontsize=7, color=INK2)
    save(fig, "fig4_rq2_classes.png")


# ----------------------------------------------------------------- figure 5 (RQ2 day/night)
def fig5(classes):
    dn = pd.read_csv(RESULTS_DIR / "rq2_daynight_by_class.csv")
    b0 = dn[(dn.experiment == "B0") & (dn.split == "grouped") & dn.reliable].copy()
    b0 = b0.sort_values("night_minus_day")
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    y = np.arange(len(b0))
    for yi, r in zip(y, b0.itertuples()):
        ax.plot([r.recall_day, r.recall_night], [yi, yi], color=GRID, lw=2.5, zorder=1,
                solid_capstyle="round")
    ax.scatter(b0.recall_day, y, s=46, color=ORANGE, label="Day (colour) photos", zorder=3,
               edgecolors=SURFACE, linewidths=1.5)
    ax.scatter(b0.recall_night, y, s=46, color=BLUE, label="Night (infrared) photos", zorder=3,
               edgecolors=SURFACE, linewidths=1.5)
    labels = [f"{NAMES[c]}  ({nd} day / {nn} night)" for c, nd, nn in
              zip(b0["class"], b0.n_day, b0.n_night)]
    ax.set_yticks(y, labels, fontsize=7.5)
    for yi, r in zip(y, b0.itertuples()):
        tag = "mostly night" if r.usual_time == "night" else "mostly day"
        ax.text(1.02, yi, tag, va="center", fontsize=7, color=INK2, transform=ax.get_yaxis_transform())
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_xlabel("Recall")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", fontsize=8, bbox_to_anchor=(0, 1.0), ncol=2)
    u, un = b0.recall_usual_time.mean(), b0.recall_unusual_time.mean()
    ax.set_title(f"RQ2: B0 recall is higher at each animal's usual time of day "
                 f"({u:.0%} vs {un:.0%})", pad=22)
    fig.text(0.01, -0.03, "Animals with at least 30 test photos both by day and by night; mean of 3 "
             "seeds. Night = infrared frame (tags 97% correct on a 100-frame check).",
             fontsize=7, color=INK2)
    save(fig, "fig5_rq2_daynight.png")


# ----------------------------------------------------------------- loss curves
def history(run):
    return pd.read_csv(RESULTS_DIR / "history" / f"{run}.csv")


def band(ax, frames, col, color, name):
    m = pd.concat([f.set_index("epoch")[col] for f in frames], axis=1)
    ax.fill_between(m.index, m.min(axis=1), m.max(axis=1), color=color, alpha=0.18, linewidth=0)
    ax.plot(m.index, m.mean(axis=1), color=color, lw=2, label=name)
    return m


def loss_curves():
    hs = [history(f"B0_baseline_grouped_s{s}") for s in B0_SEEDS]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 3.2))
    band(a, hs, "train_loss", BLUE, "Training loss")
    band(a, hs, "val_loss", ORANGE, "Validation loss")
    a.set_xlabel("Epoch")
    a.set_ylabel("Cross-entropy loss")
    a.legend(fontsize=8)
    a.set_title("Loss")
    m = band(b, hs, "val_macro_f1", AQUA, "Validation macro-F1")
    best = [h.val_macro_f1.idxmax() + 1 for h in hs]
    for e in best:
        b.axvline(e, color=INK2, lw=0.7, ls=(0, (2, 2)))
    b.text(min(best) - 0.5, m.mean(axis=1).min(), "best epoch\nper seed", ha="right", va="bottom",
           fontsize=7, color=INK2)
    b.set_xlabel("Epoch")
    b.set_ylabel("Validation macro-F1")
    b.set_title("Validation macro-F1")
    fig.suptitle("B0 training curves, grouped split (line: mean of 3 seeds; band: min-max)",
                 fontsize=10, fontweight="bold", color=INK, y=1.03)
    fig.tight_layout()
    save(fig, "loss_curves.png")


def val_curves_all(runs):
    settings = [(e, st) for e, st in runs[runs.split == "grouped"][["experiment", "setting"]]
                .drop_duplicates().itertuples(index=False) if e != "B0"]
    settings.sort(key=lambda t: (EXP_ORDER.index(t[0]), t[1]))
    b0 = pd.concat([history(f"B0_baseline_grouped_s{s}").set_index("epoch").val_macro_f1
                    for s in B0_SEEDS], axis=1).mean(axis=1)
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 4.6), sharex=True, sharey=True)
    for ax, (e, st) in zip(axes.flat, settings):
        names = runs[(runs.experiment == e) & (runs.setting == st) & (runs.split == "grouped")].run_name
        hs = [history(n) for n in names]
        ax.plot(b0.index, b0, color=GRAY, lw=1.5, label="B0 (mean)")
        band(ax, hs, "val_macro_f1", BLUE, "This setting")
        ax.set_title(label(e, st), fontsize=8.5)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("Val macro-F1")
    axes.flat[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Validation macro-F1 per epoch, each ablation vs. B0 (band: min-max over 2 seeds)",
                 fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "val_curves_all.png")


# ----------------------------------------------------------------- tables
def fmt(m, s):
    return f"{m:.3f}" if pd.isna(s) else f"{m:.3f} ± {s:.3f}"


def to_tex(df, path, caption, labelname):
    cols = "l" + "c" * (len(df.columns) - 1)
    esc = lambda v: (str(v).replace("±", r"$\pm$").replace("—", "--").replace("%", r"\%")
                     .replace("&", r"\&").replace("_", r"\_"))
    lines = ["% Generated by scripts/generate_figures.py; needs \\usepackage{booktabs}",
             r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{labelname}}}",
             r"\small", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(esc(c) for c in df.columns) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(v) for v in row) + r" \\" for row in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def tables(summary, rq2):
    order = {k: i for i, k in enumerate(SETTING_LABELS)}
    s = summary.copy()
    s["_o"] = [order.get((e, st), 99) + (0.5 if sp == "random" else 0)
               for e, st, sp in zip(s.experiment, s.setting, s.split)]
    s = s.sort_values("_o")
    b0 = s[(s.experiment == "B0") & (s.split == "grouped")].macro_f1_mean.iloc[0]
    t4 = pd.DataFrame({
        "Setting": [label(e, st) + (" (random split)" if sp == "random" else "")
                    for e, st, sp in zip(s.experiment, s.setting, s.split)],
        "Seeds": s.n_seeds,
        "Val macro-F1": [fmt(m, sd) for m, sd in zip(s.val_macro_f1_mean, s.val_macro_f1_std)],
        "Test macro-F1": [fmt(m, sd) for m, sd in zip(s.macro_f1_mean, s.macro_f1_std)],
        "Change vs B0": ["—" if (e == "B0" and sp == "grouped") else f"{m - b0:+.3f}"
                         for e, sp, m in zip(s.experiment, s.split, s.macro_f1_mean)],
        "Test accuracy": [fmt(m, sd) for m, sd in zip(s.accuracy_mean, s.accuracy_std)],
        "Top-3 accuracy": [f"{m:.3f}" for m in s.top3_accuracy_mean],
    })
    t4.to_csv(FIGURES_DIR / "table4_ablations.csv", index=False)
    to_tex(t4, FIGURES_DIR / "table4_ablations.tex",
           "Test results per setting (mean $\\pm$ std over seeds). Grouped split unless noted.",
           "tab:ablations")
    print("  table4_ablations.csv / .tex")

    r = rq2.copy()
    r["_o"] = [order.get((e, st), 99) + (0.5 if sp == "random" else 0)
               for e, st, sp in zip(r.experiment, r.setting, r.split)]
    r = r.sort_values("_o")
    dn = pd.read_csv(RESULTS_DIR / "rq2_daynight_by_class.csv")
    dn = dn[dn.reliable].groupby(["experiment", "setting", "split"])[
        ["recall_usual_time", "recall_unusual_time"]].mean()
    t3 = pd.DataFrame({
        "Setting": [label(e, st) + (" (random split)" if sp == "random" else "")
                    for e, st, sp in zip(r.experiment, r.setting, r.split)],
        "Common recall": [fmt(m, sd) for m, sd in zip(r.common_recall_mean, r.common_recall_std)],
        "Uncommon recall": [fmt(m, sd) for m, sd in zip(r.uncommon_recall_mean, r.uncommon_recall_std)],
        "Day accuracy": [f"{m:.3f}" for m in r.day_accuracy_mean],
        "Night accuracy": [f"{m:.3f}" for m in r.night_accuracy_mean],
        "Day macro-F1": [f"{m:.3f}" for m in r.day_macro_f1_mean],
        "Night macro-F1": [f"{m:.3f}" for m in r.night_macro_f1_mean],
        "Recall, usual time": [f"{dn.loc[(e, st, sp), 'recall_usual_time']:.3f}"
                               for e, st, sp in zip(r.experiment, r.setting, r.split)],
        "Recall, unusual time": [f"{dn.loc[(e, st, sp), 'recall_unusual_time']:.3f}"
                                 for e, st, sp in zip(r.experiment, r.setting, r.split)],
    })
    t3.to_csv(FIGURES_DIR / "table3_rq2.csv", index=False)
    to_tex(t3, FIGURES_DIR / "table3_rq2.tex",
           "RQ2 per setting (mean over seeds). Usual/unusual time: mean recall over classes with "
           "$\\geq$30 test photos both by day and by night, at the time each class is mostly photographed "
           "and at the other time.", "tab:rq2")
    print("  table3_rq2.csv / .tex")


# ----------------------------------------------------------------- error gallery
def error_gallery(classes, top=6, per_pair=8):
    images = np.load(DATA_DIR / "processed" / "images_128.npy", mmap_mode="r")
    d = pd.read_csv(RESULTS_DIR / "predictions" / "B0_baseline_grouped_s42.csv", dtype={"image_id": str})
    wrong = d[~d.correct]
    pairs = wrong.groupby(["label", "pred_label"]).size().sort_values(ascending=False).head(top)
    out = FIGURES_DIR / "error_gallery"
    out.mkdir(parents=True, exist_ok=True)
    for (t, p), n in pairs.items():
        sel = wrong[(wrong.label == t) & (wrong.pred_label == p)].sort_values("top1_prob", ascending=False)
        sel = sel.drop_duplicates("capture_id").head(per_pair)
        fig, axes = plt.subplots(1, len(sel), figsize=(1.55 * len(sel), 2.0))
        for ax, r in zip(np.atleast_1d(axes), sel.itertuples()):
            ax.imshow(images[r.row])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(f"{r.image_id}\n{NAMES[r.top1_label]} {r.top1_prob:.0%}\n"
                         f"{NAMES[r.top2_label]} {r.top2_prob:.0%}", fontsize=6, color=INK, pad=3)
        fig.suptitle(f"True: {NAMES[t]}  ->  predicted: {NAMES[p]}  ({n} test photos, seed 42; "
                     f"most confident mistakes, one per capture)", fontsize=8, fontweight="bold",
                     color=INK, y=1.08)
        fig.savefig(out / f"{t}_as_{p}.png", bbox_inches="tight")
        plt.close(fig)
    print(f"  error_gallery/ ({len(pairs)} confusions)")


def main() -> None:
    for f in ("eval_runs.csv", "summary.csv", "rq2.csv", "per_class.csv", "rq2_daynight_by_class.csv"):
        if not (RESULTS_DIR / f).exists():
            raise SystemExit(f"results/{f} is missing: run scripts/evaluate.py first")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    classes = load_class_names()
    runs = pd.read_csv(RESULTS_DIR / "eval_runs.csv")
    summary = pd.read_csv(RESULTS_DIR / "summary.csv")
    rq2 = pd.read_csv(RESULTS_DIR / "rq2.csv")
    print(f"Writing to {FIGURES_DIR}")
    fig1(runs)
    fig2(classes)
    fig3(runs, summary)
    fig4(classes)
    fig5(classes)
    loss_curves()
    val_curves_all(runs)
    tables(summary, rq2)
    error_gallery(classes)


if __name__ == "__main__":
    main()
