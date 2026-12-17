#!/usr/bin/env python3
"""
Exploratory data analysis of the cleaned diabetes dataset.

Usage:
    python eda_diabetes.py [diabetes_cleaned.csv] [output_dir]

The analysis uses the cleaned file WITH missing values left as NaN (not the
imputed copy), so that distributions and correlations are not distorted by
thousands of identical median fills.

Figures (PNG, 150 dpi)
    fig1_target_distribution.png    class balance
    fig2_feature_distributions.png  histograms + KDE of each feature, by class
    fig3_boxplots_by_class.png      spread, outliers and class separation
    fig4_correlation_heatmaps.png   Pearson and Spearman correlations
    fig5_missing_value_patterns.png missingness rates, matrix, co-missingness, by class
    fig6_pairplot_key_features.png  pairwise relationships of the main features
    fig7_prevalence_by_feature.png  diabetes rate across quantile bins of each feature

Tables (CSV)
    eda_feature_statistics.csv      descriptive stats, outliers, effect sizes, VIF
    eda_missingness_by_class.csv    does missingness depend on the target?
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

DEFAULT_DATA = Path("/mnt/user-data/outputs/diabetes_cleaned.csv")
DEFAULT_OUT = Path("/mnt/user-data/outputs/eda_figures")

FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "diabetes_pedigree", "age"]
LABELS = {
    "pregnancies": "Pregnancies (count)",
    "glucose": "Plasma glucose (mg/dL)",
    "blood_pressure": "Diastolic blood pressure (mmHg)",
    "skin_thickness": "Triceps skin-fold (mm)",
    "insulin": "2-h serum insulin (\u00b5U/mL)",
    "bmi": "BMI (kg/m\u00b2)",
    "diabetes_pedigree": "Diabetes pedigree function",
    "age": "Age (years)",
}
SHORT = {"pregnancies": "Pregnancies", "glucose": "Glucose", "blood_pressure": "Blood pressure",
         "skin_thickness": "Skin thickness", "insulin": "Insulin", "bmi": "BMI",
         "diabetes_pedigree": "Pedigree func.", "age": "Age", "outcome": "Outcome"}

NEG, POS = "Non-diabetic (0)", "Diabetic (1)"
ORDER = [NEG, POS]
PALETTE = {NEG: "#4C78A8", POS: "#E4572E"}
LEGEND = [Patch(facecolor=PALETTE[k], label=k, alpha=0.85) for k in ORDER]

sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)
plt.rcParams.update({"axes.titleweight": "bold", "axes.titlesize": 11,
                     "figure.titlesize": 15, "figure.titleweight": "bold"})


def fmt_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def save(fig, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {name}")


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path).drop(columns=["source_row"], errors="ignore")
    df["class"] = df["outcome"].map({0: NEG, 1: POS})
    return df


# --------------------------------------------------------------------------- #
# Figure 1: target distribution
# --------------------------------------------------------------------------- #
def fig_target(df, out_dir):
    counts = df["class"].value_counts().reindex(ORDER)
    pct = counts / counts.sum() * 100
    fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
    bars = ax.bar(ORDER, counts.values, color=[PALETTE[k] for k in ORDER], width=0.55, edgecolor="white")
    for bar, n, p in zip(bars, counts, pct):
        ax.text(bar.get_x() + bar.get_width() / 2, n + 8, f"{n}\n({p:.1f}%)",
                ha="center", va="bottom", fontweight="bold")
    ratio = counts[NEG] / counts[POS]
    ax.text(0.53, 0.78, f"Imbalance ratio {ratio:.2f} : 1", transform=ax.transAxes,
            ha="center", fontsize=10, style="italic",
            bbox=dict(boxstyle="round,pad=0.35", fc="#f5f5f5", ec="#bbbbbb"))
    ax.set_ylim(0, counts.max() * 1.22)
    ax.set_title("Target class distribution")
    ax.set_xlabel("Diagnosis class")
    ax.set_ylabel("Number of patients")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=LEGEND, title="Class", loc="upper right")
    save(fig, out_dir, "fig1_target_distribution.png")


# --------------------------------------------------------------------------- #
# Figure 2: feature distributions by class
# --------------------------------------------------------------------------- #
def fig_distributions(df, out_dir):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), layout="constrained")
    for ax, f in zip(axes.ravel(), FEATURES):
        sns.histplot(data=df, x=f, hue="class", hue_order=ORDER, palette=PALETTE,
                     stat="density", common_norm=False, element="step", kde=True,
                     bins=28, alpha=0.35, ax=ax, legend=False)
        s = df[f].dropna()
        ax.set_title(f"{SHORT[f]}  (n = {len(s)}, skew = {s.skew():.2f})")
        ax.set_xlabel(LABELS[f])
        ax.set_ylabel("Density")
        ax.axvline(s.median(), color="black", ls=":", lw=1)
    fig.suptitle("Feature distributions by diagnosis class (dotted line = overall median)")
    fig.legend(handles=LEGEND, loc="outside lower center", ncol=2, title="Class", frameon=True)
    save(fig, out_dir, "fig2_feature_distributions.png")


# --------------------------------------------------------------------------- #
# Figure 3: boxplots by class
# --------------------------------------------------------------------------- #
def fig_boxplots(df, out_dir, stat_table):
    fig, axes = plt.subplots(2, 4, figsize=(17, 9), layout="constrained")
    for ax, f in zip(axes.ravel(), FEATURES):
        sns.boxplot(data=df, x="class", y=f, hue="class", order=ORDER, hue_order=ORDER,
                    palette=PALETTE, legend=False, width=0.55, fliersize=3.5, linewidth=1.1, ax=ax)
        row = stat_table.loc[f]
        ax.set_title(f"{SHORT[f]}\n{fmt_p(row['mannwhitney_p'])}  |  AUC = {row['auc_vs_outcome']:.2f}", fontsize=10.5)
        ax.set_xlabel("")
        ax.set_xticks([0, 1], ["Non-diabetic", "Diabetic"])
        ax.set_ylabel(LABELS[f])
    fig.suptitle("Feature spread and class separation (Mann\u2013Whitney U test; AUC = P(diabetic value > non-diabetic value))")
    fig.legend(handles=LEGEND, loc="outside lower center", ncol=2, title="Class", frameon=True)
    save(fig, out_dir, "fig3_boxplots_by_class.png")


# --------------------------------------------------------------------------- #
# Figure 4: correlation heatmaps
# --------------------------------------------------------------------------- #
def fig_correlations(df, out_dir):
    cols = FEATURES + ["outcome"]
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5), layout="constrained")
    for ax, method in zip(axes, ["pearson", "spearman"]):
        corr = df[cols].corr(method=method).rename(index=SHORT, columns=SHORT)
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                    center=0, square=True, linewidths=0.6, linecolor="white",
                    cbar_kws={"label": f"{method.capitalize()} correlation (r)", "shrink": 0.8}, ax=ax)
        ax.grid(False)
        ax.set_title(f"{method.capitalize()} correlation (pairwise-complete observations)")
        ax.tick_params(axis="x", rotation=40)
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Correlation structure of features and target")
    save(fig, out_dir, "fig4_correlation_heatmaps.png")


# --------------------------------------------------------------------------- #
# Figure 5: missing-value patterns
# --------------------------------------------------------------------------- #
def fig_missing(df, out_dir):
    miss = df[FEATURES].isna()
    fig, axes = plt.subplots(2, 2, figsize=(15, 11.5), layout="constrained")

    # (a) percentage missing
    ax = axes[0, 0]
    pct = (miss.mean() * 100).rename(index=SHORT).sort_values(ascending=True)
    colors = ["#c44e52" if v > 10 else "#dd8452" if v > 3 else "#8da0cb" for v in pct]
    ax.barh(pct.index, pct.values, color=colors, edgecolor="white")
    for y, v in enumerate(pct.values):
        ax.text(v + 0.8, y, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, max(pct.max() * 1.15, 5))
    ax.set_title("(a) Share of values missing per feature")
    ax.set_xlabel("Missing values (% of 768 patients)")
    ax.set_ylabel("Feature")
    ax.legend(handles=[Patch(color="#c44e52", label="> 10%"), Patch(color="#dd8452", label="3\u201310%"),
                       Patch(color="#8da0cb", label="< 3%")], title="Severity", loc="lower right")

    # (b) missingness matrix, rows sorted by pattern
    ax = axes[0, 1]
    pattern_order = miss.astype(int).astype(str).agg("".join, axis=1).sort_values().index
    mat = miss.loc[pattern_order, FEATURES].T.values.astype(int)
    ax.imshow(mat, aspect="auto", cmap=ListedColormap(["#dfe6ee", "#1f2937"]), interpolation="nearest")
    ax.set_yticks(range(len(FEATURES)), [SHORT[f] for f in FEATURES])
    ax.set_xlabel("Patients (sorted by missingness pattern)")
    ax.set_ylabel("Feature")
    ax.set_title("(b) Missingness matrix")
    ax.grid(False)
    ax.legend(handles=[Patch(facecolor="#dfe6ee", edgecolor="grey", label="Observed"),
                       Patch(facecolor="#1f2937", label="Missing")], loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=2)

    # (c) co-missingness
    ax = axes[1, 0]
    has_missing = [f for f in FEATURES if miss[f].any()]
    co = miss[has_missing].astype(int).corr().rename(index=SHORT, columns=SHORT)
    sns.heatmap(co, annot=True, fmt=".2f", cmap="Purples", vmin=0, vmax=max(0.4, co.where(co < 1).max().max()),
                square=True, linewidths=0.6, linecolor="white",
                cbar_kws={"label": "Phi coefficient between missing flags", "shrink": 0.8}, ax=ax)
    ax.grid(False)
    ax.set_title("(c) Do features go missing together?")
    ax.tick_params(axis="x", rotation=40)

    # (d) missing rate by class
    ax = axes[1, 1]
    rate = (miss[has_missing].groupby(df["class"]).mean().T * 100).rename(index=SHORT)[ORDER]
    rate.plot.bar(ax=ax, color=[PALETTE[k] for k in ORDER], width=0.75, edgecolor="white", rot=40)
    ax.set_title("(d) Missing rate by diagnosis class")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Missing values within class (%)")
    ax.legend(title="Class")

    fig.suptitle("Missing-value patterns (cleaned data, before imputation)")
    save(fig, out_dir, "fig5_missing_value_patterns.png")


# --------------------------------------------------------------------------- #
# Figure 6: pairplot of key features
# --------------------------------------------------------------------------- #
def fig_pairplot(df, out_dir):
    key = ["glucose", "bmi", "age", "pregnancies", "insulin"]
    data = df[key + ["class"]].rename(columns=SHORT)
    g = sns.pairplot(data, vars=[SHORT[k] for k in key], hue="class", hue_order=ORDER,
                     palette=PALETTE, corner=True, diag_kind="kde", height=2.3,
                     plot_kws=dict(alpha=0.45, s=18, edgecolor="none"),
                     diag_kws=dict(common_norm=False, fill=True, alpha=0.3))
    g.figure.suptitle("Pairwise relationships of the main features, coloured by class", y=1.02,
                      fontsize=15, fontweight="bold")
    g.legend.set_title("Class")
    g.legend.set_bbox_to_anchor((0.78, 0.8))
    g.figure.savefig(out_dir / "fig6_pairplot_key_features.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(g.figure)
    print("  saved fig6_pairplot_key_features.png")


# --------------------------------------------------------------------------- #
# Figure 7: prevalence by feature bin
# --------------------------------------------------------------------------- #
def fig_prevalence(df, out_dir):
    feats = ["glucose", "bmi", "age", "pregnancies", "insulin", "diabetes_pedigree"]
    overall = df["outcome"].mean() * 100
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    for ax, f in zip(axes.ravel(), feats):
        sub = df[[f, "outcome"]].dropna()
        bins = pd.qcut(sub[f], q=5, duplicates="drop")
        g = sub.groupby(bins, observed=True).agg(rate=("outcome", "mean"), n=("outcome", "size"),
                                                lo=(f, "min"), hi=(f, "max"))
        labels = [f"{lo:.3g}\u2013{hi:.3g}" if lo != hi else f"{lo:.3g}" for lo, hi in zip(g.lo, g.hi)]
        bars = ax.bar(labels, g.rate * 100, color=PALETTE[POS], alpha=0.8, edgecolor="white")
        for bar, n, r in zip(bars, g.n, g.rate * 100):
            ax.text(bar.get_x() + bar.get_width() / 2, r + 1, f"{r:.0f}%\nn={n}", ha="center", va="bottom", fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        ax.axhline(overall, color="black", ls="--", lw=1.2, label=f"Overall prevalence ({overall:.1f}%)")
        ax.set_ylim(0, min(105, g.rate.max() * 100 * 1.3 + 5))
        ax.set_title(SHORT[f])
        ax.set_xlabel(f"{LABELS[f]} \u2013 quintile bins")
        ax.set_ylabel("Diabetes prevalence (%)")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Diabetes prevalence across quantile bins of each feature (missing values excluded)")
    save(fig, out_dir, "fig7_prevalence_by_feature.png")


# --------------------------------------------------------------------------- #
# Statistics tables
# --------------------------------------------------------------------------- #
def vif_table(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factors on median-imputed, standardised features."""
    Xs = X.fillna(X.median())
    Xs = (Xs - Xs.mean()) / Xs.std()
    out = {}
    for c in Xs.columns:
        y = Xs[c].to_numpy()
        A = np.column_stack([np.ones(len(Xs)), Xs.drop(columns=c).to_numpy()])
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1 - (y - A @ beta).var() / y.var()
        out[c] = 1 / (1 - r2)
    return pd.Series(out)


def feature_statistics(df) -> pd.DataFrame:
    rows = {}
    vif = vif_table(df[FEATURES])
    for f in FEATURES:
        s = df[f].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        neg = df.loc[df.outcome == 0, f].dropna()
        pos = df.loc[df.outcome == 1, f].dropna()
        u = stats.mannwhitneyu(pos, neg, alternative="two-sided")
        rho = stats.spearmanr(df[f], df["outcome"], nan_policy="omit")
        rows[f] = {
            "n_observed": len(s), "pct_missing": round(100 * df[f].isna().mean(), 1),
            "mean": s.mean(), "median": s.median(), "std": s.std(), "min": s.min(), "max": s.max(),
            "skewness": s.skew(), "iqr_outliers": outliers,
            "median_non_diabetic": neg.median(), "median_diabetic": pos.median(),
            "mannwhitney_p": u.pvalue, "auc_vs_outcome": u.statistic / (len(pos) * len(neg)),
            "spearman_vs_outcome": rho.statistic, "vif": vif[f],
        }
    tbl = pd.DataFrame(rows).T.astype({"n_observed": int, "iqr_outliers": int})
    p = tbl["mannwhitney_p"].copy()
    tbl = tbl.round(4)
    tbl["mannwhitney_p"] = p.map(lambda v: float(f"{v:.3g}"))
    return tbl


def missingness_by_class(df) -> pd.DataFrame:
    rows = []
    for f in FEATURES:
        if not df[f].isna().any():
            continue
        flag = df[f].isna()
        table = pd.crosstab(flag, df["outcome"])
        chi2, p, *_ = stats.chi2_contingency(table)
        rows.append({"feature": f,
                     "missing_rate_non_diabetic_pct": round(100 * flag[df.outcome == 0].mean(), 1),
                     "missing_rate_diabetic_pct": round(100 * flag[df.outcome == 1].mean(), 1),
                     "chi2_p_value": round(p, 4)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def main(argv):
    data_path = Path(argv[1]) if len(argv) > 1 else DEFAULT_DATA
    out_dir = Path(argv[2]) if len(argv) > 2 else DEFAULT_OUT
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load(data_path)
    print(f"Loaded {df.shape[0]} rows x {df.shape[1] - 1} columns from {data_path.name}")

    stat_table = feature_statistics(df)
    miss_table = missingness_by_class(df)
    stat_table.to_csv(out_dir / "eda_feature_statistics.csv")
    miss_table.to_csv(out_dir / "eda_missingness_by_class.csv", index=False)

    print("Creating figures:")
    fig_target(df, out_dir)
    fig_distributions(df, out_dir)
    fig_boxplots(df, out_dir, stat_table)
    fig_correlations(df, out_dir)
    fig_missing(df, out_dir)
    fig_pairplot(df, out_dir)
    fig_prevalence(df, out_dir)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("\n=== FEATURE STATISTICS ===");  print(stat_table.to_string())
    print("\n=== MISSINGNESS vs CLASS ===");  print(miss_table.to_string(index=False))
    corr = df[FEATURES].corr(numeric_only=True).where(~np.eye(len(FEATURES), dtype=bool))
    top = corr.abs().unstack().dropna().sort_values(ascending=False).drop_duplicates().head(5)
    print("\n=== STRONGEST FEATURE-FEATURE PEARSON PAIRS ===")
    for (a, b), _ in top.items():
        print(f"  {a:>16} - {b:<16} r = {corr.loc[a, b]:+.2f}")
    both = (df["insulin"].isna() & df["skin_thickness"].isna()).sum()
    print(f"\nRows missing BOTH insulin and skin_thickness: {both}")
    print(f"Complete cases (no missing at all): {int(df[FEATURES].notna().all(axis=1).sum())} of {len(df)}")


if __name__ == "__main__":
    main(sys.argv)
