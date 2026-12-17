#!/usr/bin/env python3
"""
Reproducible Random Forest and XGBoost experiments for diabetes classification.

Usage
-----
    python train_diabetes_models.py                       # defaults
    python train_diabetes_models.py --n-iter 60 --seed 7  # more search, other seed

Experiment grid: 2 train/test splits (80/20, 70/30) x 2 models (RF, XGBoost) = 4 runs.

Each run
    1. makes a STRATIFIED train/test split (the test set is then not touched again
       until the final evaluation),
    2. tunes the whole preprocessing + model pipeline with randomised search and
       STRATIFIED k-fold cross-validation on the training portion only,
    3. refits the best configuration on the full training portion,
    4. evaluates once on the held-out test set.

Leakage control (the key design decision)
-----------------------------------------
Scaling and imputation are steps INSIDE the scikit-learn Pipeline. During cross-validation
the pipeline is re-fitted on each training fold, so medians / KNN neighbours / scaling
statistics are never computed from the validation fold or from the test set.

Outputs (under --out)
---------------------
    models/<split>_<model>.joblib           fitted pipelines (imputer + scaler + classifier)
    results/best_params.json                best hyperparameters per run
    results/evaluation_results.json         full metrics incl. confusion matrices
    results/evaluation_summary.csv          one row per run (CV and test metrics)
    results/cv_results_<split>_<model>.csv  every configuration tried and its CV scores
    results/predictions_<split>_<model>.csv test-set probabilities and labels
    results/feature_importance_<split>_<model>.csv
    run_metadata.json                       seed, library versions, data hash, split sizes

Reload a model:
    import joblib; model = joblib.load("models/80_20_xgboost.joblib")
    model.predict_proba(new_df[FEATURES])[:, 1]      # raw columns, NaN allowed
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
DEFAULT_DATA = Path("/mnt/user-data/outputs/diabetes_cleaned.csv")
DEFAULT_OUT = Path("/mnt/user-data/outputs/ml_experiments")

SEED = 42
FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "diabetes_pedigree", "age"]
TARGET = "outcome"
SPLITS = {"80_20": 0.20, "70_30": 0.30}              # name -> test fraction
MODELS = ["random_forest", "xgboost"]

# Metrics tracked during cross-validation. ROC-AUC drives model selection: it is
# threshold-free and robust to the 65/35 class imbalance, unlike accuracy.
CV_SCORING = {"roc_auc": "roc_auc", "average_precision": "average_precision",
              "f1": "f1", "balanced_accuracy": "balanced_accuracy", "accuracy": "accuracy"}
REFIT_METRIC = "roc_auc"
THRESHOLD = 0.5


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series, str]:
    """Load RAW features (NaN preserved) and the binary target; return a file hash.

    Only the 8 original measurements are used. The `*_was_missing` columns in the cleaned
    file are deliberately ignored: the pipeline's imputer creates equivalent indicators
    itself, from training data only, and the search can switch them on or off.
    """
    df = pd.read_csv(path)
    needed = FEATURES + [TARGET]
    absent = [c for c in needed if c not in df.columns]
    if absent:
        raise ValueError(f"Missing columns in {path.name}: {absent}")
    X = df[FEATURES].astype("float64")
    y = df[TARGET].astype(int)
    if not set(y.unique()) <= {0, 1}:
        raise ValueError("Target must be binary 0/1")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return X, y, digest


def make_split(X, y, test_size: float, seed: int):
    """Stratified split: class proportions are (almost exactly) preserved in both parts."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


# --------------------------------------------------------------------------- #
# Pipelines and search spaces
# --------------------------------------------------------------------------- #
def make_estimator(name: str, seed: int):
    # n_jobs=1 inside the model; parallelism (if any) happens across CV fits, which keeps
    # results identical regardless of how many cores the machine has.
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=1)
    if name == "xgboost":
        return XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                             tree_method="hist", random_state=seed, n_jobs=1, verbosity=0)
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(name: str, seed: int) -> Pipeline:
    """scaler -> imputer -> classifier.

    The scaler runs BEFORE the imputer (it ignores NaN when fitting) so that the KNN
    imputer measures distances on comparable scales; otherwise insulin (0-850) would
    dominate the neighbourhood search. Trees are invariant to scaling, so the scaler is
    harmless for the models themselves.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),   # replaced by the search
        ("clf", make_estimator(name, seed)),
    ])


def imputer_choices() -> list:
    """Imputation is treated as a hyperparameter, because 53% of insulin is missing."""
    return [
        SimpleImputer(strategy="median", add_indicator=True),
        SimpleImputer(strategy="median", add_indicator=False),
        KNNImputer(n_neighbors=5, add_indicator=True),
    ]


def get_search_space(name: str, y_train: pd.Series) -> dict:
    space = {"imputer": imputer_choices()}
    if name == "random_forest":
        space.update({
            "clf__n_estimators": [100, 200, 300, 500],
            "clf__max_depth": [None, 4, 6, 8, 12],
            "clf__min_samples_leaf": [1, 2, 4, 8],
            "clf__min_samples_split": [2, 5, 10],
            "clf__max_features": ["sqrt", "log2", 0.5],
            "clf__class_weight": [None, "balanced", "balanced_subsample"],
        })
    else:
        # candidate class weights come from TRAINING labels only
        ratio = float((y_train == 0).sum() / (y_train == 1).sum())
        space.update({
            "clf__n_estimators": [100, 200, 300, 500],
            "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
            "clf__max_depth": [2, 3, 4, 5, 6],
            "clf__min_child_weight": [1, 3, 5, 10],
            "clf__subsample": [0.6, 0.8, 1.0],
            "clf__colsample_bytree": [0.6, 0.8, 1.0],
            "clf__gamma": [0, 0.1, 0.5, 1.0],
            "clf__reg_lambda": [0.5, 1.0, 5.0, 10.0],
            "clf__scale_pos_weight": sorted({1.0, round(ratio ** 0.5, 3), round(ratio, 3)}),
        })
    return space


# --------------------------------------------------------------------------- #
# Tuning
# --------------------------------------------------------------------------- #
def tune(name: str, X_train, y_train, seed: int, n_iter: int, cv_folds: int,
         n_jobs: int) -> RandomizedSearchCV:
    """Randomised search over the full pipeline with stratified, shuffled k-fold CV."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        estimator=build_pipeline(name, seed),
        param_distributions=get_search_space(name, y_train),
        n_iter=n_iter, scoring=CV_SCORING, refit=REFIT_METRIC, cv=cv,
        random_state=seed, n_jobs=n_jobs, error_score="raise",
    )
    search.fit(X_train, y_train)
    return search


def summarise_cv(search: RandomizedSearchCV) -> dict:
    """Mean and std of every CV metric for the winning configuration."""
    i, res = search.best_index_, search.cv_results_
    out = {}
    for m in CV_SCORING:
        out[f"cv_{m}_mean"] = float(res[f"mean_test_{m}"][i])
        out[f"cv_{m}_std"] = float(res[f"std_test_{m}"][i])
    return out


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def bootstrap_auc_ci(y_true, prob, seed: int, n_boot: int = 1000) -> tuple[float, float]:
    """95% percentile bootstrap CI for test ROC-AUC (conveys test-set sampling noise)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], prob[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate(estimator, X_test, y_test, seed: int, n_boot: int) -> tuple[dict, pd.DataFrame]:
    prob = estimator.predict_proba(X_test)[:, 1]
    pred = (prob >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    lo, hi = bootstrap_auc_ci(y_test, prob, seed, n_boot)
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall_sensitivity": recall_score(y_test, pred),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y_test, pred),
        "mcc": matthews_corrcoef(y_test, pred),
        "roc_auc": roc_auc_score(y_test, prob),
        "roc_auc_ci95_low": lo, "roc_auc_ci95_high": hi,
        "average_precision": average_precision_score(y_test, prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    preds = pd.DataFrame({"y_true": np.asarray(y_test), "y_prob": prob, "y_pred": pred},
                         index=X_test.index)
    return {k: float(v) if isinstance(v, (float, np.floating)) else v
            for k, v in metrics.items()}, preds


def baseline_metrics(X_train, y_train, X_test, y_test, seed, n_boot) -> dict:
    """Majority-class reference, so the real models are judged against 'always say no'."""
    dummy = Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("clf", DummyClassifier(strategy="prior"))]).fit(X_train, y_train)
    return evaluate(dummy, X_test, y_test, seed, n_boot)[0]


def feature_importance(best: Pipeline) -> pd.DataFrame:
    """Impurity/gain importances mapped to the post-imputation feature names."""
    try:
        names = list(best[:-1].get_feature_names_out(FEATURES))
    except Exception:                                    # pragma: no cover
        names = [f"f{i}" for i in range(len(best[-1].feature_importances_))]
    return (pd.DataFrame({"feature": names, "importance": best[-1].feature_importances_})
            .sort_values("importance", ascending=False).reset_index(drop=True))


# --------------------------------------------------------------------------- #
# Persistence helpers
# --------------------------------------------------------------------------- #
def to_jsonable(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "get_params"):                       # sklearn estimator, e.g. the imputer
        return repr(obj)
    return str(obj)


def dump_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=to_jsonable, sort_keys=True))


def save_cv_results(search: RandomizedSearchCV, path: Path) -> None:
    cols = ["params"] + [c for c in search.cv_results_ if c.startswith(("mean_test_", "std_test_", "rank_test_"))]
    df = pd.DataFrame({c: search.cv_results_[c] for c in cols})
    df["params"] = df["params"].map(lambda p: json.dumps(p, default=to_jsonable, sort_keys=True))
    df.sort_values(f"rank_test_{REFIT_METRIC}").to_csv(path, index=False)


# --------------------------------------------------------------------------- #
# One experiment = (split, model)
# --------------------------------------------------------------------------- #
def run_experiment(split_name, model_name, data, args, out_dir, log):
    X_tr, X_te, y_tr, y_te = data
    t0 = time.time()
    search = tune(model_name, X_tr, y_tr, args.seed, args.n_iter, args.cv_folds, args.n_jobs)
    best = search.best_estimator_                         # already refit on the full training set
    test_metrics, preds = evaluate(best, X_te, y_te, args.seed, args.n_bootstrap)
    tag = f"{split_name}_{model_name}"

    joblib.dump(best, out_dir / "models" / f"{tag}.joblib", compress=3)
    save_cv_results(search, out_dir / "results" / f"cv_results_{tag}.csv")
    preds.to_csv(out_dir / "results" / f"predictions_{tag}.csv", index_label="row_in_cleaned_file")
    feature_importance(best).to_csv(out_dir / "results" / f"feature_importance_{tag}.csv", index=False)

    record = {
        "split": split_name, "model": model_name,
        "n_train": len(X_tr), "n_test": len(X_te),
        "best_params": search.best_params_,
        **summarise_cv(search),
        "test": test_metrics,
    }
    log(f"  {tag:<22} CV AUC {record['cv_roc_auc_mean']:.3f}±{record['cv_roc_auc_std']:.3f} | "
        f"test AUC {test_metrics['roc_auc']:.3f} acc {test_metrics['accuracy']:.3f} "
        f"F1 {test_metrics['f1']:.3f}  ({time.time() - t0:.0f}s)")
    return record


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--n-iter", type=int, default=30, help="random-search candidates per model")
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--n-jobs", type=int, default=1, help="parallel CV fits (-1 = all cores)")
    p.add_argument("--n-bootstrap", type=int, default=1000)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    log = print

    X, y, data_hash = load_data(args.data)
    log(f"Loaded {X.shape[0]} rows x {X.shape[1]} features | positives {y.mean():.1%} | seed {args.seed}")

    records, baselines, split_info = [], {}, {}
    for split_name, test_size in SPLITS.items():
        data = make_split(X, y, test_size, args.seed)
        X_tr, X_te, y_tr, y_te = data
        split_info[split_name] = {"n_train": len(X_tr), "n_test": len(X_te),
                                  "train_pos_rate": float(y_tr.mean()), "test_pos_rate": float(y_te.mean())}
        baselines[split_name] = baseline_metrics(X_tr, y_tr, X_te, y_te, args.seed, args.n_bootstrap)
        log(f"\nSplit {split_name}: train {len(X_tr)} / test {len(X_te)} "
            f"(positive rate {y_tr.mean():.3f} / {y_te.mean():.3f})")
        for model_name in MODELS:
            records.append(run_experiment(split_name, model_name, data, args, out_dir, log))

    # ---- aggregate outputs ------------------------------------------------- #
    dump_json({f"{r['split']}_{r['model']}": r["best_params"] for r in records},
              out_dir / "results" / "best_params.json")
    dump_json({"threshold": THRESHOLD, "selection_metric": REFIT_METRIC,
               "baseline_majority_class": baselines, "experiments": records},
              out_dir / "results" / "evaluation_results.json")

    rows = []
    for r in records:
        rows.append({"split": r["split"], "model": r["model"], "n_train": r["n_train"],
                     "n_test": r["n_test"],
                     **{k: v for k, v in r.items() if k.startswith("cv_")},
                     **{f"test_{k}": v for k, v in r["test"].items()}})
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "results" / "evaluation_summary.csv", index=False)

    dump_json({
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed, "n_iter": args.n_iter, "cv_folds": args.cv_folds,
        "data_file": args.data.name, "data_sha256": data_hash,
        "features": FEATURES, "target": TARGET, "splits": split_info,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__},
    }, out_dir / "run_metadata.json")

    show = ["split", "model", "cv_roc_auc_mean", "test_roc_auc", "test_roc_auc_ci95_low",
            "test_roc_auc_ci95_high", "test_accuracy", "test_balanced_accuracy",
            "test_recall_sensitivity", "test_specificity", "test_f1", "test_average_precision"]
    pd.set_option("display.width", 250, "display.max_columns", 30)
    log("\n=== TEST-SET SUMMARY ===")
    log(summary[show].round(3).to_string(index=False))
    log("\n=== MAJORITY-CLASS BASELINE (test) ===")
    for s, b in baselines.items():
        log(f"  {s}: accuracy {b['accuracy']:.3f}, ROC-AUC {b['roc_auc']:.3f}, F1 {b['f1']:.3f}")
    log(f"\nArtifacts written to {out_dir}")


if __name__ == "__main__":
    main()
