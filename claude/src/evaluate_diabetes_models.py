#!/usr/bin/env python3
"""
Comprehensive, assumption-free evaluation of the trained Random Forest and XGBoost models.

Usage:
    python evaluate_diabetes_models.py [--out DIR] [--n-boot 1000] [--n-repeats 40]

Requires the artifacts written by train_diabetes_models.py (models + data file).

What this script does
---------------------
 1. Reloads the four saved pipelines, rebuilds the SAME stratified test sets (same seed)
    and checks that the new predictions match the saved ones exactly.
 2. Computes accuracy, precision, recall, F1, specificity, balanced accuracy, ROC-AUC and
    PR-AUC (average precision) at the default 0.5 threshold, each with a 95% bootstrap CI.
 3. Compares RF vs XGBoost on the SAME test rows with paired bootstrap differences and an
    exact McNemar test on their errors.
 4. Isolates the effect of the split proportion: the 80/20 and 70/30 test sets contain
    different patients, so raw numbers are confounded. Rows that are test rows in BOTH splits
    are used as a common benchmark that neither model trained on.
 5. Repeats random 80/20 and 70/30 splits (fixed hyperparameters) to measure how much of a
    metric difference is split-to-split noise.
 6. Studies false negatives: thresholds are chosen from out-of-fold TRAINING predictions to
    reach a target sensitivity, then applied once to the test set.
 7. Draws confusion matrices, ROC and PR curves, and feature-importance plots
    (built-in importance and test-set permutation importance).

Nothing here is used to re-tune the models; the test sets are used for reporting only.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch, Rectangle
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from train_diabetes_models import FEATURES, MODELS, SEED, SPLITS, THRESHOLD, load_data, make_split

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path("/mnt/user-data/outputs")
DEFAULT_DATA = ROOT / "diabetes_cleaned.csv"
DEFAULT_EXP = ROOT / "ml_experiments"
DEFAULT_OUT = ROOT / "evaluation"

METRICS = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall (sensitivity)"),
           ("f1", "F1-score"), ("specificity", "Specificity"), ("balanced_accuracy", "Balanced accuracy"),
           ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]
METRIC_KEYS = [k for k, _ in METRICS]
MODEL_LABEL = {"random_forest": "Random Forest", "xgboost": "XGBoost"}
MODEL_COLOR = {"random_forest": "#4C78A8", "xgboost": "#E4572E"}
SPLIT_LABEL = {"80_20": "80/20 split", "70_30": "70/30 split"}
SPLIT_STYLE = {"80_20": "-", "70_30": "--"}
SPLIT_HATCH = {"80_20": "", "70_30": "//"}
FEATURE_LABEL = {"pregnancies": "Pregnancies", "glucose": "Glucose", "blood_pressure": "Blood pressure",
                 "skin_thickness": "Skin thickness", "insulin": "Insulin", "bmi": "BMI",
                 "diabetes_pedigree": "Pedigree func.", "age": "Age"}

sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)
plt.rcParams.update({"axes.titleweight": "bold", "axes.titlesize": 11,
                     "figure.titlesize": 15, "figure.titleweight": "bold"})


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def counts(y, prob, thr=THRESHOLD) -> dict:
    y = np.asarray(y)
    pred = np.asarray(prob) >= thr
    return {"tp": int((pred & (y == 1)).sum()), "fp": int((pred & (y == 0)).sum()),
            "fn": int((~pred & (y == 1)).sum()), "tn": int((~pred & (y == 0)).sum())}


def metrics_at(y, prob, thr=THRESHOLD) -> dict:
    """The eight requested metrics. PR-AUC is average precision (step-wise, no interpolation)."""
    c = counts(y, prob, thr)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": (tp + tn) / len(y), "precision": precision, "recall": recall, "f1": f1,
            "specificity": spec, "balanced_accuracy": (recall + spec) / 2,
            "roc_auc": roc_auc_score(y, prob), "pr_auc": average_precision_score(y, prob)}


def bootstrap(y, probs: dict, n_boot: int, seed: int, thr=THRESHOLD) -> dict[str, pd.DataFrame]:
    """Paired bootstrap: every model is scored on the SAME resampled rows each iteration."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    n = len(y)
    out = {k: [] for k in probs}
    while len(next(iter(out.values()))) < n_boot:
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        for k, p in probs.items():
            out[k].append(metrics_at(y[idx], np.asarray(p)[idx], thr))
    return {k: pd.DataFrame(v) for k, v in out.items()}


def diff_summary(est_a: float, est_b: float, boot_a: pd.Series, boot_b: pd.Series) -> dict:
    d = (boot_a - boot_b).to_numpy()
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return {"difference": est_a - est_b, "ci95_low": float(lo), "ci95_high": float(hi), "p_bootstrap": float(p)}


def mcnemar_exact(y, pred_a, pred_b) -> dict:
    a_ok, b_ok = pred_a == y, pred_b == y
    only_a, only_b = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    n = only_a + only_b
    return {"only_first_correct": only_a, "only_second_correct": only_b,
            "p_mcnemar_exact": float(binomtest(min(only_a, only_b), n, 0.5).pvalue) if n else 1.0}


# --------------------------------------------------------------------------- #
# Loading and consistency check
# --------------------------------------------------------------------------- #
def load_runs(X, y, exp_dir: Path, seed: int) -> dict:
    runs = {}
    for split, test_size in SPLITS.items():
        X_tr, X_te, y_tr, y_te = make_split(X, y, test_size, seed)
        for m in MODELS:
            model = joblib.load(exp_dir / "models" / f"{split}_{m}.joblib")
            prob = model.predict_proba(X_te)[:, 1]
            saved = pd.read_csv(exp_dir / "results" / f"predictions_{split}_{m}.csv", index_col=0)
            same_rows = np.array_equal(saved.index.values, X_te.index.values)
            gap = float(np.abs(saved["y_prob"].values - prob).max())
            print(f"  consistency {split}_{m:<14} same test rows: {same_rows} | max |prob diff| = {gap:.1e}")
            if not same_rows or gap > 1e-6:      # XGBoost emits float32 probabilities
                raise RuntimeError("Reloaded model/test set does not match the saved experiment")
            runs[(split, m)] = {"model": model, "X_tr": X_tr, "y_tr": y_tr, "X_te": X_te,
                                "y_te": y_te, "prob": prob}
    return runs


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def metrics_table(runs, n_boot, seed):
    rows, boots = [], {}
    for split in SPLITS:
        y_te = runs[(split, MODELS[0])]["y_te"]
        b = bootstrap(y_te, {m: runs[(split, m)]["prob"] for m in MODELS}, n_boot, seed)
        for m in MODELS:
            boots[(split, m)] = b[m]
            est = metrics_at(y_te, runs[(split, m)]["prob"])
            for k in METRIC_KEYS:
                lo, hi = np.percentile(b[m][k], [2.5, 97.5])
                rows.append({"split": split, "model": m, "n_test": len(y_te), "metric": k,
                             "estimate": est[k], "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows), boots


def model_comparison_table(runs, boots):
    rows = []
    for split in SPLITS:
        y = runs[(split, MODELS[0])]["y_te"].to_numpy()
        est = {m: metrics_at(y, runs[(split, m)]["prob"]) for m in MODELS}
        a, b = MODELS
        for k in METRIC_KEYS:
            rows.append({"split": split, "metric": k, f"{a}": est[a][k], f"{b}": est[b][k],
                         **diff_summary(est[a][k], est[b][k], boots[(split, a)][k], boots[(split, b)][k])})
        pa = (runs[(split, a)]["prob"] >= THRESHOLD).astype(int)
        pb = (runs[(split, b)]["prob"] >= THRESHOLD).astype(int)
        mc = mcnemar_exact(y, pa, pb)
        rows.append({"split": split, "metric": "McNemar (errors)", a: mc["only_first_correct"],
                     b: mc["only_second_correct"], "difference": np.nan, "ci95_low": np.nan,
                     "ci95_high": np.nan, "p_bootstrap": mc["p_mcnemar_exact"]})
    return pd.DataFrame(rows)


def split_effect_common_rows(runs, n_boot, seed):
    """Both proportions scored on rows that are test rows in BOTH splits, so no model has seen them."""
    idx = {s: runs[(s, MODELS[0])]["X_te"].index for s in SPLITS}
    common = idx["80_20"].intersection(idx["70_30"])
    nested = len(common) == min(len(i) for i in idx.values())
    print(f"  common test rows: {len(common)} (smaller test set fully contained in the larger: {nested})")
    y_all = runs[("80_20", MODELS[0])]["y_te"]
    y_c = y_all.loc[common].to_numpy()
    probs = {key: pd.Series(r["prob"], index=r["X_te"].index).loc[common].to_numpy()
             for key, r in runs.items()}
    b = bootstrap(y_c, probs, n_boot, seed + 1)
    est = {key: metrics_at(y_c, p) for key, p in probs.items()}
    rows = []
    for m in MODELS:
        for k in METRIC_KEYS:
            rows.append({"comparison": f"{MODEL_LABEL[m]}: 80/20 minus 70/30", "metric": k,
                         "n_common_rows": len(common), "estimate_a": est[("80_20", m)][k],
                         "estimate_b": est[("70_30", m)][k],
                         **diff_summary(est[("80_20", m)][k], est[("70_30", m)][k],
                                        b[("80_20", m)][k], b[("70_30", m)][k])})
    for s in SPLITS:
        for k in METRIC_KEYS:
            a_, b_ = MODELS
            rows.append({"comparison": f"{SPLIT_LABEL[s]}: RF minus XGBoost (common rows)", "metric": k,
                         "n_common_rows": len(common), "estimate_a": est[(s, a_)][k],
                         "estimate_b": est[(s, b_)][k],
                         **diff_summary(est[(s, a_)][k], est[(s, b_)][k], b[(s, a_)][k], b[(s, b_)][k])})
    return pd.DataFrame(rows), common


def repeated_splits(X, y, runs, n_repeats, seed):
    """Fixed (already tuned) hyperparameters on many random splits.
    CAVEAT: those hyperparameters were tuned on the original 80/20 training rows, so absolute
    scores are slightly optimistic; the comparison between proportions/models is what matters."""
    base = {m: runs[("80_20", m)]["model"] for m in MODELS}
    rows = []
    for i in range(n_repeats):
        for s, ts in SPLITS.items():
            X_tr, X_te, y_tr, y_te = make_split(X, y, ts, seed + 1 + i)
            for m in MODELS:
                prob = clone(base[m]).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
                rows.append({"repeat": i, "split": s, "model": m, **metrics_at(y_te, prob)})
    return pd.DataFrame(rows)


def repeated_summaries(rep: pd.DataFrame):
    summ = rep.groupby(["model", "split"])[METRIC_KEYS].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    effects = []
    for m in MODELS:
        a = rep[(rep.model == m) & (rep.split == "80_20")].set_index("repeat")[METRIC_KEYS]
        b = rep[(rep.model == m) & (rep.split == "70_30")].set_index("repeat")[METRIC_KEYS]
        d = a - b
        for k in METRIC_KEYS:
            effects.append({"comparison": f"{MODEL_LABEL[m]}: 80/20 minus 70/30", "metric": k,
                            "mean_difference": d[k].mean(), "sd_of_difference": d[k].std(),
                            "se": d[k].std() / np.sqrt(len(d)), "share_of_repeats_80_20_higher": (d[k] > 0).mean()})
    a_, b_ = MODELS
    for s in SPLITS:
        x = rep[(rep.model == a_) & (rep.split == s)].set_index("repeat")[METRIC_KEYS]
        z = rep[(rep.model == b_) & (rep.split == s)].set_index("repeat")[METRIC_KEYS]
        d = x - z
        for k in METRIC_KEYS:
            effects.append({"comparison": f"{SPLIT_LABEL[s]}: RF minus XGBoost", "metric": k,
                            "mean_difference": d[k].mean(), "sd_of_difference": d[k].std(),
                            "se": d[k].std() / np.sqrt(len(d)), "share_of_repeats_80_20_higher": (d[k] > 0).mean()})
    effects = pd.DataFrame(effects).rename(columns={"share_of_repeats_80_20_higher": "share_of_repeats_first_higher"})
    return summ.reset_index(), effects


def threshold_analysis(runs, seed, targets=(0.80, 0.90)):
    """Choose thresholds on OUT-OF-FOLD TRAINING predictions only, then score the test set once."""
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    rows, chosen = [], {}
    for (split, m), r in runs.items():
        oof = cross_val_predict(clone(r["model"]), r["X_tr"], r["y_tr"], cv=cv, method="predict_proba")[:, 1]
        _, tpr, thr = roc_curve(r["y_tr"], oof)
        options = [("default 0.50", THRESHOLD)]
        for tg in targets:
            options.append((f"OOF sensitivity >= {int(tg * 100)}%", float(thr[np.where(tpr >= tg)[0][0]])))
        chosen[(split, m)] = options[-1][1]
        for label, t in options:
            mt, c = metrics_at(r["y_te"], r["prob"], t), counts(r["y_te"], r["prob"], t)
            rows.append({"split": split, "model": m, "operating_point": label, "threshold": t,
                         "sensitivity": mt["recall"], "specificity": mt["specificity"],
                         "precision": mt["precision"], "f1": mt["f1"],
                         "balanced_accuracy": mt["balanced_accuracy"],
                         "false_negatives": c["fn"], "false_positives": c["fp"],
                         "true_positives": c["tp"], "true_negatives": c["tn"]})
    return pd.DataFrame(rows), chosen


def permutation_table(runs, seed, n_repeats=30):
    rows = []
    for (split, m), r in runs.items():
        res = permutation_importance(r["model"], r["X_te"], r["y_te"], scoring="roc_auc",
                                     n_repeats=n_repeats, random_state=seed, n_jobs=1)
        for f, mu, sd in zip(FEATURES, res.importances_mean, res.importances_std):
            rows.append({"split": split, "model": m, "feature": f, "auc_drop_mean": mu, "auc_drop_std": sd})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def save(fig, out: Path, name: str):
    fig.savefig(out / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {name}")


def fig_confusion(runs, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), layout="constrained")
    names = {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}
    for i, split in enumerate(SPLITS):
        for j, m in enumerate(MODELS):
            r, ax = runs[(split, m)], axes[i, j]
            c = counts(r["y_te"], r["prob"])
            cm = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
            rate = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
            for (a, b), v in np.ndenumerate(cm):
                ax.text(b, a, f"{names[(a, b)]}\n{v}\n({rate[a, b] * 100:.0f}% of true class)", ha="center",
                        va="center", fontsize=11, fontweight="bold",
                        color="white" if rate[a, b] > 0.40 else "#1f2937")
            ax.add_patch(Rectangle((-0.5, 0.5), 1, 1, fill=False, ec="crimson", lw=3.5))   # false negatives
            ax.set_xticks([0, 1], ["Non-diabetic", "Diabetic"])
            ax.set_yticks([0, 1], ["Non-diabetic", "Diabetic"])
            ax.set_xlabel("Predicted class")
            ax.set_ylabel("True class")
            ax.grid(False)
            m_ = metrics_at(r["y_te"], r["prob"])
            ax.set_title(f"{MODEL_LABEL[m]} - {SPLIT_LABEL[split]} (n = {len(r['y_te'])})\n"
                         f"Sensitivity {m_['recall']:.2f} | Specificity {m_['specificity']:.2f}")
    fig.suptitle(f"Confusion matrices on held-out test sets (threshold {THRESHOLD}; red box = false negatives)")
    save(fig, out, "fig1_confusion_matrices.png")


def fig_roc(runs, tbl, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), layout="constrained")
    for ax, split in zip(axes, SPLITS):
        for m in MODELS:
            r = runs[(split, m)]
            fpr, tpr, _ = roc_curve(r["y_te"], r["prob"])
            row = tbl[(tbl.split == split) & (tbl.model == m) & (tbl.metric == "roc_auc")].iloc[0]
            ax.plot(fpr, tpr, color=MODEL_COLOR[m], lw=2.2,
                    label=f"{MODEL_LABEL[m]}  AUC {row.estimate:.3f} [{row.ci95_low:.3f}-{row.ci95_high:.3f}]")
            mt = metrics_at(r["y_te"], r["prob"])
            ax.scatter(1 - mt["specificity"], mt["recall"], color=MODEL_COLOR[m], s=90, zorder=5,
                       edgecolor="black", label=f"{MODEL_LABEL[m]} at threshold 0.5")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance (AUC 0.5)")
        ax.set_xlabel("False positive rate (1 - specificity)")
        ax.set_ylabel("True positive rate (sensitivity)")
        ax.set_title(f"{SPLIT_LABEL[split]} (n = {len(runs[(split, MODELS[0])]['y_te'])})")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
        ax.legend(loc="lower right", fontsize=8.5, title="95% bootstrap CI in brackets")
    fig.suptitle("ROC curves on held-out test sets")
    save(fig, out, "fig2_roc_curves.png")


def fig_pr(runs, tbl, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), layout="constrained")
    for ax, split in zip(axes, SPLITS):
        y_te = runs[(split, MODELS[0])]["y_te"]
        for m in MODELS:
            r = runs[(split, m)]
            p, rec, _ = precision_recall_curve(r["y_te"], r["prob"])
            row = tbl[(tbl.split == split) & (tbl.model == m) & (tbl.metric == "pr_auc")].iloc[0]
            ax.plot(rec, p, color=MODEL_COLOR[m], lw=2.2,
                    label=f"{MODEL_LABEL[m]}  PR-AUC {row.estimate:.3f} [{row.ci95_low:.3f}-{row.ci95_high:.3f}]")
            mt = metrics_at(r["y_te"], r["prob"])
            ax.scatter(mt["recall"], mt["precision"], color=MODEL_COLOR[m], s=90, zorder=5,
                       edgecolor="black", label=f"{MODEL_LABEL[m]} at threshold 0.5")
        prev = float(y_te.mean())
        ax.axhline(prev, color="k", ls="--", lw=1, label=f"No-skill baseline (prevalence {prev:.2f})")
        ax.set_xlabel("Recall (sensitivity)")
        ax.set_ylabel("Precision (positive predictive value)")
        ax.set_title(f"{SPLIT_LABEL[split]} (n = {len(y_te)})")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower left", fontsize=8.5, title="95% bootstrap CI in brackets")
    fig.suptitle("Precision-recall curves on held-out test sets")
    save(fig, out, "fig3_precision_recall_curves.png")


def fig_metrics(tbl, out):
    fig, ax = plt.subplots(figsize=(16, 6.8), layout="constrained")
    combos = [(s, m) for m in MODELS for s in SPLITS]
    width = 0.2
    for i, (s, m) in enumerate(combos):
        sub = tbl[(tbl.split == s) & (tbl.model == m)].set_index("metric").loc[METRIC_KEYS]
        x = np.arange(len(METRIC_KEYS)) + (i - 1.5) * width
        ax.bar(x, sub.estimate, width, color=MODEL_COLOR[m], hatch=SPLIT_HATCH[s], edgecolor="white" if not SPLIT_HATCH[s] else "#ffffff",
               alpha=0.95 if s == "80_20" else 0.65, yerr=[sub.estimate - sub.ci95_low, sub.ci95_high - sub.estimate],
               error_kw=dict(lw=1.2, capsize=2.5, ecolor="#333333"))
    ax.set_xticks(np.arange(len(METRIC_KEYS)), [lbl for _, lbl in METRICS])
    ax.set_ylim(0, 1.05)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Score on held-out test set")
    ax.set_xlabel("Metric (threshold 0.5 for all except ROC-AUC and PR-AUC)")
    handles = [Patch(facecolor=MODEL_COLOR[m], hatch=SPLIT_HATCH[s], alpha=0.95 if s == "80_20" else 0.65,
                     edgecolor="white", label=f"{MODEL_LABEL[m]} - {SPLIT_LABEL[s]}") for m in MODELS for s in SPLITS]
    ax.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("All requested metrics with 95% bootstrap confidence intervals")
    save(fig, out, "fig4_metric_comparison.png")


def _grouped_barh(ax, df, value_col, err_col=None):
    labels = df["label"].unique()
    pos = np.arange(len(labels))
    h = 0.38
    for k, m in enumerate(MODELS):
        sub = df[df.model == m].set_index("label").reindex(labels)
        ax.barh(pos + (k - 0.5) * h, sub[value_col].fillna(0), h, color=MODEL_COLOR[m], label=MODEL_LABEL[m],
                xerr=sub[err_col] if err_col else None, error_kw=dict(lw=1, capsize=2))
    ax.set_yticks(pos, labels)
    ax.invert_yaxis()


def fig_importance(perm, exp_dir, out):
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), layout="constrained")
    for i, split in enumerate(SPLITS):
        built = []
        for m in MODELS:
            d = pd.read_csv(exp_dir / "results" / f"feature_importance_{split}_{m}.csv")
            d["label"] = d.feature.map(lambda f: f"{FEATURE_LABEL.get(f.replace('missingindicator_', ''), f)} missing-flag"
                                       if f.startswith("missingindicator_") else FEATURE_LABEL.get(f, f))
            d["model"] = m
            built.append(d)
        built = pd.concat(built)
        order = built.groupby("label").importance.mean().sort_values(ascending=False).index[:10]
        built = built[built.label.isin(order)].assign(label=lambda d: pd.Categorical(d.label, order, ordered=True)).sort_values("label")
        _grouped_barh(axes[i, 0], built.astype({"label": str}), "importance")
        axes[i, 0].set_xlabel("Built-in importance (RF: Gini decrease, XGBoost: gain; each sums to 1)")
        axes[i, 0].set_title(f"{SPLIT_LABEL[split]} - built-in feature importance (top 10)")
        axes[i, 0].legend(title="Model", loc="lower right")

        p = perm[perm.split == split].copy()
        p["label"] = p.feature.map(FEATURE_LABEL)
        order = p.groupby("label").auc_drop_mean.mean().sort_values(ascending=False).index
        p = p.assign(label=lambda d: pd.Categorical(d.label, order, ordered=True)).sort_values("label").astype({"label": str})
        _grouped_barh(axes[i, 1], p, "auc_drop_mean", "auc_drop_std")
        axes[i, 1].axvline(0, color="k", lw=0.8)
        axes[i, 1].set_xlabel("Drop in test ROC-AUC when the feature is shuffled (mean +/- SD, 30 repeats)")
        axes[i, 1].set_title(f"{SPLIT_LABEL[split]} - permutation importance on test set")
        axes[i, 1].legend(title="Model", loc="lower right")
    fig.suptitle("Feature importance: built-in (training-based) vs permutation (test-based)")
    save(fig, out, "fig5_feature_importance.png")


def fig_threshold(runs, chosen, out):
    fig, axes = plt.subplots(2, 2, figsize=(14, 11.5), layout="constrained")
    grid = np.linspace(0.02, 0.98, 97)
    for i, split in enumerate(SPLITS):
        for j, m in enumerate(MODELS):
            r, ax = runs[(split, m)], axes[i, j]
            sens, spec, prec = [], [], []
            for t in grid:
                mt, c = metrics_at(r["y_te"], r["prob"], t), counts(r["y_te"], r["prob"], t)
                sens.append(mt["recall"])
                spec.append(mt["specificity"])
                prec.append(mt["precision"] if c["tp"] + c["fp"] else np.nan)   # undefined when nothing is flagged
            ax.plot(grid, sens, color="#C0392B", lw=2.2, label="Sensitivity (recall)")
            ax.plot(grid, spec, color="#2471A3", lw=2.2, label="Specificity")
            ax.plot(grid, prec, color="#7D3C98", lw=1.8, ls=":", label="Precision")
            t90 = chosen[(split, m)]
            for t, lab, col in [(THRESHOLD, "Default threshold 0.50", "grey"),
                                (t90, f"Threshold {t90:.2f} (training-CV sensitivity >= 90%)", "crimson")]:
                c = counts(r["y_te"], r["prob"], t)
                ax.axvline(t, color=col, ls="--", lw=1.5, label=f"{lab}: FN = {c['fn']}, FP = {c['fp']}")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel("Decision threshold on predicted probability")
            ax.set_ylabel("Metric value (test set)")
            ax.set_title(f"{MODEL_LABEL[m]} - {SPLIT_LABEL[split]}")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.5)
    fig.suptitle("Sensitivity / specificity trade-off across thresholds (red line chosen from training-set CV only)")
    save(fig, out, "fig6_threshold_tradeoff.png")


def fig_split_noise(rep, out):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5), layout="constrained")
    rep = rep.assign(Model=rep.model.map(MODEL_LABEL), Split=rep.split.map(SPLIT_LABEL))
    pal = {MODEL_LABEL[m]: MODEL_COLOR[m] for m in MODELS}
    labels = dict(METRICS)
    for ax, k in zip(axes.ravel(), ["roc_auc", "pr_auc", "recall", "balanced_accuracy"]):
        sns.boxplot(data=rep, x="Split", y=k, hue="Model", palette=pal, order=list(SPLIT_LABEL.values()),
                    width=0.6, fliersize=3, ax=ax, linewidth=1.1)
        ax.get_legend().remove()
        ax.set_xlabel("")
        ax.set_ylabel(labels[k])
        ax.set_title(labels[k])
    fig.legend(handles=[Patch(facecolor=MODEL_COLOR[m], label=MODEL_LABEL[m]) for m in MODELS],
               loc="outside lower center", ncol=2, title="Model", frameon=True)
    n = rep.repeat.nunique()
    fig.suptitle(f"Split-to-split variability: {n} random stratified splits per proportion (fixed hyperparameters)")
    save(fig, out, "fig7_split_variability.png")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--experiments", type=Path, default=DEFAULT_EXP)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-repeats", type=int, default=40)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)

    X, y, _ = load_data(a.data)
    print("Verifying that reloaded models reproduce the saved predictions:")
    runs = load_runs(X, y, a.experiments, a.seed)

    print("\nComputing metrics with bootstrap CIs ...")
    tbl, boots = metrics_table(runs, a.n_boot, a.seed)
    tbl.to_csv(a.out / "metrics_with_ci.csv", index=False)
    comp = model_comparison_table(runs, boots)
    comp.to_csv(a.out / "model_comparison_paired.csv", index=False)

    print("Isolating the split-proportion effect on common test rows ...")
    common_tbl, _ = split_effect_common_rows(runs, a.n_boot, a.seed)
    common_tbl.to_csv(a.out / "split_effect_common_rows.csv", index=False)

    print(f"Repeated random splits ({a.n_repeats} per proportion) ...")
    rep = repeated_splits(X, y, runs, a.n_repeats, a.seed)
    rep.to_csv(a.out / "repeated_splits_raw.csv", index=False)
    rep_summary, rep_effects = repeated_summaries(rep)
    rep_summary.to_csv(a.out / "repeated_splits_summary.csv", index=False)
    rep_effects.to_csv(a.out / "repeated_splits_differences.csv", index=False)

    print("Threshold analysis for false negatives ...")
    thr_tbl, chosen = threshold_analysis(runs, a.seed)
    thr_tbl.to_csv(a.out / "threshold_analysis.csv", index=False)

    print("Permutation importance ...")
    perm = permutation_table(runs, a.seed)
    perm.to_csv(a.out / "permutation_importance.csv", index=False)

    print("Drawing figures:")
    fig_confusion(runs, a.out)
    fig_roc(runs, tbl, a.out)
    fig_pr(runs, tbl, a.out)
    fig_metrics(tbl, a.out)
    fig_importance(perm, a.experiments, a.out)
    fig_threshold(runs, chosen, a.out)
    fig_split_noise(rep, a.out)

    # ------------------------------ console report --------------------------- #
    wide = tbl.assign(cell=lambda d: d.estimate.map("{:.3f}".format) + " [" + d.ci95_low.map("{:.3f}".format)
                      + "-" + d.ci95_high.map("{:.3f}".format) + "]")
    print("\n=== TEST METRICS (95% bootstrap CI) ===")
    print(wide.pivot_table(index="metric", columns=["split", "model"], values="cell", aggfunc="first").loc[METRIC_KEYS].to_string())
    print("\n=== RF vs XGBoost, paired, same test rows (difference = RF - XGBoost) ===")
    print(comp.round(4).to_string(index=False))
    print("\n=== SPLIT EFFECT on common test rows ===")
    print(common_tbl.round(4).to_string(index=False))
    print("\n=== REPEATED SPLITS: mean (sd) ===")
    print(rep_summary.round(3).to_string(index=False))
    print("\n=== REPEATED SPLITS: paired differences ===")
    print(rep_effects.round(4).to_string(index=False))
    print("\n=== THRESHOLD ANALYSIS (thresholds fixed from training CV) ===")
    print(thr_tbl.round(3).to_string(index=False))
    print("\n=== PERMUTATION IMPORTANCE (mean AUC drop) ===")
    print(perm.pivot_table(index="feature", columns=["split", "model"], values="auc_drop_mean").round(3).to_string())
    print(f"\nAll outputs in {a.out}")


if __name__ == "__main__":
    main()
