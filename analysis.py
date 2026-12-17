"""Reproducible diabetes classification analysis for the supplied workbook.

Run from this directory with:
    python analysis.py

The script writes cleaned data, EDA figures, tuned model results, evaluation
figures, and machine-readable summaries to ./outputs/.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


RANDOM_STATE = 42
SOURCE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]
FEATURES = SOURCE_COLUMNS[:-1]
SPLIT_FRACTIONS = (0.20, 0.30)
CLASS_NAMES = ["No diabetes", "Diabetes"]
MISSING_TOKENS = {"", "?", "missing", "na", "n/a", "nan", "none", "null"}


def parse_number(value: Any) -> float:
    """Convert mixed numeric text to a number, retaining true missing values."""
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower().replace('"', "").replace("'", "")
    if text in MISSING_TOKENS:
        return np.nan
    if text == "zero":
        return 0.0

    text = re.sub(r"\s*(mg/dl|mmhg|kg/m2)\s*", "", text, flags=re.IGNORECASE)
    text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return np.nan


def parse_target(value: Any) -> int:
    """Map all provided binary encodings to 0/1; reject unknown labels."""
    if pd.isna(value):
        raise ValueError("The target contains a missing value.")

    text = str(value).strip().lower().replace('"', "").replace("'", "")
    if text in {"1", "yes", "true", "positive", "pos"}:
        return 1
    if text in {"0", "no", "false", "negative", "neg"}:
        return 0
    raise ValueError(f"Unrecognized target label: {value!r}")


def load_and_clean(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read the workbook, normalize values, remove repeated records, and flag invalids."""
    raw = pd.read_excel(path, header=None)
    header_row = None
    for row_index in range(len(raw)):
        row_text = raw.iloc[row_index].astype(str).str.strip().str.lower()
        if row_text.str.contains("pregnancies", regex=False).any() and row_text.str.contains(
            "outcome", regex=False
        ).any():
            header_row = row_index
            break
    if header_row is None:
        raise ValueError("Could not locate the workbook header row.")

    observations = raw.iloc[header_row + 1 :].dropna(how="all").copy()
    if observations.shape[1] != len(SOURCE_COLUMNS):
        raise ValueError(
            f"Expected {len(SOURCE_COLUMNS)} columns, found {observations.shape[1]}."
        )
    observations.columns = SOURCE_COLUMNS
    input_rows = len(observations)

    for feature in FEATURES:
        observations[feature] = observations[feature].map(parse_number)
    observations["Outcome"] = observations["Outcome"].map(parse_target)

    parse_missing = observations[FEATURES].isna().sum().astype(int).to_dict()

    # These zero measurements are not physiologically plausible and are
    # conventionally used as missing-value codes in this dataset.
    zero_sentinels = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    zero_counts = {
        column: int(observations[column].eq(0).sum()) for column in zero_sentinels
    }
    for column in zero_sentinels:
        observations.loc[observations[column].eq(0), column] = np.nan

    bounds = {
        "Pregnancies": (0, 20),
        "Glucose": (20, 300),
        "BloodPressure": (20, 150),
        "SkinThickness": (0, 100),
        "Insulin": (0, 1000),
        "BMI": (10, 100),
        "DiabetesPedigreeFunction": (0, 10),
        "Age": (18, 120),
    }
    invalid_counts: dict[str, int] = {}
    for column, (lower, upper) in bounds.items():
        invalid = observations[column].notna() & (
            observations[column].lt(lower) | observations[column].gt(upper)
        )
        invalid_counts[column] = int(invalid.sum())
        observations.loc[invalid, column] = np.nan

    # Normalize first, then remove only exact duplicates; this catches rows
    # whose values differed only in labels, units, decimal separators, or quotes.
    duplicate_count = int(observations.duplicated().sum())
    observations = observations.drop_duplicates(keep="first").reset_index(drop=True)
    if observations["Outcome"].nunique() != 2:
        raise ValueError("The target must contain both binary classes.")

    summary = {
        "source_file": path.name,
        "input_rows_after_header": input_rows,
        "duplicate_rows_removed_after_normalization": duplicate_count,
        "rows_retained": len(observations),
        "parse_missing_by_feature_before_zero_and_range_rules": parse_missing,
        "zero_sentinels_converted_to_missing": zero_counts,
        "out_of_range_values_converted_to_missing": invalid_counts,
        "missing_values_after_cleaning": observations[FEATURES]
        .isna()
        .sum()
        .astype(int)
        .to_dict(),
        "target_counts": observations["Outcome"]
        .value_counts()
        .sort_index()
        .astype(int)
        .to_dict(),
    }
    return observations, summary


def save_eda(data: pd.DataFrame, output_dir: Path) -> None:
    """Create labeled EDA plots from the cleaned, non-imputed observations."""
    sns.set_theme(style="whitegrid", context="notebook")

    fig, ax = plt.subplots(figsize=(7, 5))
    counts = data["Outcome"].value_counts().reindex([0, 1], fill_value=0)
    sns.barplot(
        x=[CLASS_NAMES[0], CLASS_NAMES[1]],
        y=counts.values,
        hue=[CLASS_NAMES[0], CLASS_NAMES[1]],
        palette=["#4C78A8", "#E45756"],
        legend=False,
        ax=ax,
    )
    ax.set(title="Target class distribution", xlabel="Outcome", ylabel="Records")
    for index, count in enumerate(counts.values):
        ax.text(index, count, f"{count} ({count / len(data):.1%})", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(output_dir / "eda_class_balance.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    for axis, feature in zip(axes.flat, FEATURES):
        sns.histplot(data[feature], bins=25, kde=True, ax=axis, color="#4C78A8")
        axis.set(title=feature, xlabel=feature, ylabel="Count")
    fig.suptitle("Input feature distributions (missing values omitted)", y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "eda_feature_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    eda_data = data[FEATURES].copy()
    eda_data = eda_data.fillna(eda_data.median(numeric_only=True))
    eda_data["Outcome"] = data["Outcome"]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        eda_data.corr(numeric_only=True),
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        square=True,
        ax=ax,
    )
    ax.set_title("Pearson correlation matrix (median-imputed for visualization)")
    fig.tight_layout()
    fig.savefig(output_dir / "eda_correlation.png", dpi=180)
    plt.close(fig)

    missing = data[FEATURES].isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=missing.index, y=missing.values, color="#F2A541", ax=ax)
    ax.set(title="Missing measurements after cleaning", xlabel="Feature", ylabel="Missing records")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(output_dir / "eda_missingness.png", dpi=180)
    plt.close(fig)


def model_spaces() -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Return bounded search spaces for both tree-based classifiers."""
    forest = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            ),
        ]
    )
    forest_space = {
        "model__n_estimators": [200, 350, 500],
        "model__max_depth": [None, 5, 8, 12],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.75],
        "model__class_weight": [None, "balanced_subsample"],
    }

    booster = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                    verbosity=0,
                ),
            ),
        ]
    )
    booster_space = {
        "model__n_estimators": [100, 200, 350],
        "model__max_depth": [2, 3, 4],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__subsample": [0.75, 1.0],
        "model__colsample_bytree": [0.75, 1.0],
        "model__min_child_weight": [1, 3, 5],
        "model__reg_lambda": [1, 3, 5],
    }
    return {
        "Random Forest": (forest, forest_space),
        "XGBoost": (booster, booster_space),
    }


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc_average_precision": float(average_precision_score(y_true, probability)),
    }


def save_model_evaluation(
    results: dict[str, dict[str, Any]], output_dir: Path, data: pd.DataFrame
) -> None:
    """Write final-split confusion matrices, ROC/PR curves, and importances."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, (name, result) in zip(axes, results.items()):
        matrix = confusion_matrix(result["y_test"], result["y_pred"], labels=[0, 1])
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ax=axis,
        )
        axis.set(title=name, xlabel="Predicted label", ylabel="Actual label")
    fig.suptitle("Confusion matrices (stratified 80/20 test split)")
    fig.tight_layout()
    fig.savefig(output_dir / "evaluation_confusion_matrices_80_20.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, result in results.items():
        fpr, tpr, _ = roc_curve(result["y_test"], result["probability"])
        precision, recall, _ = precision_recall_curve(result["y_test"], result["probability"])
        auc = result["metrics"]["roc_auc"]
        ap = result["metrics"]["pr_auc_average_precision"]
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
        axes[1].plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axes[0].set(title="ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision-recall curves", xlabel="Recall", ylabel="Precision")
    for axis in axes:
        axis.legend(loc="best")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "evaluation_roc_pr_80_20.png", dpi=180)
    plt.close(fig)

    importance_rows: list[dict[str, Any]] = []
    for name, result in results.items():
        estimator = result["search"].best_estimator_.named_steps["model"]
        for feature, importance in zip(FEATURES, estimator.feature_importances_):
            importance_rows.append(
                {"model": name, "feature": feature, "importance": float(importance)}
            )
    importances = pd.DataFrame(importance_rows)
    importances.to_csv(output_dir / "feature_importance_80_20.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, name in zip(axes, ["Random Forest", "XGBoost"]):
        subset = importances[importances["model"].eq(name)].sort_values("importance")
        axis.barh(subset["feature"], subset["importance"], color="#4C78A8")
        axis.set(title=name, xlabel="Gini / gain importance", ylabel="Feature")
    fig.suptitle("Feature importance (descriptive, not causal)")
    fig.tight_layout()
    fig.savefig(output_dir / "evaluation_feature_importance_80_20.png", dpi=180)
    plt.close(fig)


def save_xgboost_progression(
    xgb_params: dict[str, Any], x_train: pd.DataFrame, y_train: pd.Series, output_dir: Path
) -> None:
    """Plot log loss by boosting round using a validation subset of training data."""
    x_subtrain, x_validation, y_subtrain, y_validation = train_test_split(
        x_train,
        y_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )
    params = {
        key.removeprefix("model__"): value for key, value in xgb_params.items()
    }
    imputer = SimpleImputer(strategy="median")
    x_subtrain_imputed = imputer.fit_transform(x_subtrain)
    x_validation_imputed = imputer.transform(x_validation)
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbosity=0,
        **params,
    )
    model.fit(
        x_subtrain_imputed,
        y_subtrain,
        eval_set=[(x_subtrain_imputed, y_subtrain), (x_validation_imputed, y_validation)],
        verbose=False,
    )
    history = model.evals_result()
    train_loss = history["validation_0"]["logloss"]
    validation_loss = history["validation_1"]["logloss"]
    pd.DataFrame(
        {
            "boosting_round": np.arange(1, len(train_loss) + 1),
            "training_logloss": train_loss,
            "validation_logloss": validation_loss,
        }
    ).to_csv(output_dir / "xgboost_logloss_by_boosting_round.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(1, len(train_loss) + 1), train_loss, label="Training")
    ax.plot(np.arange(1, len(validation_loss) + 1), validation_loss, label="Validation")
    ax.set(
        title="XGBoost log loss by boosting round",
        xlabel="Boosting round (number of trees)",
        ylabel="Log loss",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "evaluation_xgboost_logloss.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).with_name("MLNN_assignment_data_2026A.xlsx"),
        help="Path to the supplied Excel workbook.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("outputs"),
        help="Directory for generated CSV, JSON, and plot files.",
    )
    parser.add_argument("--search-iterations", type=int, default=12)
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Workbook not found: {args.input}")
    if args.search_iterations < 1 or args.cv_folds < 2:
        raise ValueError("Search iterations must be positive and CV folds must be at least 2.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data, cleaning_summary = load_and_clean(args.input)
    data.to_csv(args.output_dir / "cleaned_dataset_with_missing_values.csv", index=False)
    save_eda(data, args.output_dir)

    x = data[FEATURES]
    y = data["Outcome"]
    metric_rows: list[dict[str, Any]] = []
    best_param_rows: list[dict[str, Any]] = []
    final_80_results: dict[str, dict[str, Any]] = {}
    final_80_train: tuple[pd.DataFrame, pd.Series] | None = None

    for test_fraction in SPLIT_FRACTIONS:
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=test_fraction,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        cv = StratifiedKFold(
            n_splits=args.cv_folds, shuffle=True, random_state=RANDOM_STATE
        )

        for name, (pipeline, parameter_space) in model_spaces().items():
            search = RandomizedSearchCV(
                estimator=pipeline,
                param_distributions=parameter_space,
                n_iter=args.search_iterations,
                scoring="roc_auc",
                cv=cv,
                refit=True,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                return_train_score=True,
                error_score="raise",
            )
            search.fit(x_train, y_train)
            probability = search.best_estimator_.predict_proba(x_test)[:, 1]
            prediction = (probability >= 0.5).astype(int)
            metrics = calculate_metrics(y_test, prediction, probability)
            metric_rows.append(
                {
                    "test_fraction": test_fraction,
                    "train_fraction": 1.0 - test_fraction,
                    "model": name,
                    **metrics,
                    "best_cv_roc_auc": float(search.best_score_),
                    "cv_train_score_mean": float(
                        search.cv_results_["mean_train_score"][search.best_index_]
                    ),
                    "cv_test_score_std": float(
                        search.cv_results_["std_test_score"][search.best_index_]
                    ),
                }
            )
            best_param_rows.append(
                {
                    "test_fraction": test_fraction,
                    "model": name,
                    "best_cv_roc_auc": float(search.best_score_),
                    "best_parameters": json.dumps(search.best_params_, sort_keys=True),
                }
            )

            if test_fraction == 0.20:
                final_80_results[name] = {
                    "search": search,
                    "y_test": y_test,
                    "y_pred": prediction,
                    "probability": probability,
                    "metrics": metrics,
                    "classification_report": classification_report(
                        y_test,
                        prediction,
                        labels=[0, 1],
                        target_names=CLASS_NAMES,
                        output_dict=True,
                        zero_division=0,
                    ),
                }
                final_80_train = (x_train, y_train)

    metrics_frame = pd.DataFrame(metric_rows)
    metrics_frame.to_csv(args.output_dir / "metrics_by_split.csv", index=False)
    pd.DataFrame(best_param_rows).to_csv(args.output_dir / "best_parameters.csv", index=False)
    save_model_evaluation(final_80_results, args.output_dir, data)
    assert final_80_train is not None
    save_xgboost_progression(
        final_80_results["XGBoost"]["search"].best_params_,
        final_80_train[0],
        final_80_train[1],
        args.output_dir,
    )

    cleaning_summary["class_proportions"] = {
        CLASS_NAMES[int(label)]: float(proportion)
        for label, proportion in y.value_counts(normalize=True).sort_index().items()
    }
    with (args.output_dir / "cleaning_summary.json").open("w", encoding="utf-8") as file:
        json.dump(cleaning_summary, file, indent=2)

    final_summary = {
        "random_state": RANDOM_STATE,
        "tuning": {
            "search_iterations_per_model_per_split": args.search_iterations,
            "stratified_cv_folds": args.cv_folds,
            "selection_metric": "ROC AUC",
        },
        "results_by_split": metric_rows,
        "final_80_20_classification_reports": {
            name: result["classification_report"]
            for name, result in final_80_results.items()
        },
    }
    with (args.output_dir / "analysis_summary.json").open("w", encoding="utf-8") as file:
        json.dump(final_summary, file, indent=2)
    print(f"Retained {len(data)} distinct observations from {cleaning_summary['input_rows_after_header']} input rows.")
    print(f"Removed {cleaning_summary['duplicate_rows_removed_after_normalization']} normalized duplicate rows.")
    print(metrics_frame.round(3).to_string(index=False))
    print(f"\nOutputs written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
