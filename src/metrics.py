"""The single shared metrics module. Owner: Evaluation lead.

Spec: "Use the single shared metrics module; do not compute metrics your
own way." Every number in the paper must come through these functions.

Macro-F1 convention: averaged over the classes that appear in y_true
(sklearn's default labels), with zero_division=0. When scoring a subset
(e.g. night images only), classes absent from that subset are left out
rather than counted as 0.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, recall_score)


def _labels(y_true) -> np.ndarray:
    return np.unique(np.asarray(y_true))


def macro_f1(y_true, y_pred) -> float:
    """Main metric: unweighted mean of per-class F1."""
    return float(f1_score(y_true, y_pred, labels=_labels(y_true),
                          average="macro", zero_division=0))


def accuracy(y_true, y_pred) -> float:
    return float(accuracy_score(y_true, y_pred))


def per_class_report(y_true, y_pred, class_names) -> pd.DataFrame:
    """One row per class: precision, recall, f1, support."""
    labels = np.arange(len(class_names))
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"class": class_names, "precision": p, "recall": r,
                         "f1": f, "support": s})


def confusion(y_true, y_pred, num_classes) -> np.ndarray:
    """Confusion matrix, rows = true class, columns = predicted (Figure 2)."""
    return confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))


def subgroup_macro_f1(y_true, y_pred, mask) -> float:
    """Macro-F1 on a subset, e.g. mask = is_night (RQ2 day vs. night)."""
    mask = np.asarray(mask, dtype=bool)
    return macro_f1(np.asarray(y_true)[mask], np.asarray(y_pred)[mask])


def group_recall(y_true, y_pred, class_ids) -> float:
    """Mean per-class recall over a set of classes (RQ2 common vs. uncommon).

    Averaging per class (not pooling images) keeps one large class from
    dominating the group.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    present = [c for c in class_ids if (y_true == c).any()]
    if not present:
        return float("nan")
    return float(recall_score(y_true, y_pred, labels=present,
                              average="macro", zero_division=0))


def fleiss_kappa(ratings: pd.DataFrame) -> float:
    """Agreement between raters on the shared audit images.

    ratings: one row per image, one column per rater, values = labels
    ("unknown" counts as a category). Rows with a missing rating are dropped.
    """
    r = ratings.dropna()
    n_raters = r.shape[1]
    if len(r) == 0 or n_raters < 2:
        return float("nan")
    cats = pd.unique(r.values.ravel())
    counts = np.stack([(r.values == c).sum(axis=1) for c in cats], axis=1)  # items x cats
    p_item = ((counts * (counts - 1)).sum(axis=1)) / (n_raters * (n_raters - 1))
    p_bar = p_item.mean()
    p_cat = counts.sum(axis=0) / counts.sum()
    p_e = (p_cat ** 2).sum()
    if np.isclose(p_e, 1.0):
        return 1.0
    return float((p_bar - p_e) / (1 - p_e))


def summarise_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over seeds per experiment/setting/split (RQ3 table, Fig. 1)."""
    g = runs.groupby(["experiment", "setting", "split"], sort=False)
    out = g.agg(
        n_seeds=("seed", "nunique"),
        macro_f1_mean=("test_macro_f1", "mean"),
        macro_f1_std=("test_macro_f1", "std"),
        accuracy_mean=("test_accuracy", "mean"),
        accuracy_std=("test_accuracy", "std"),
    )
    return out.reset_index()
