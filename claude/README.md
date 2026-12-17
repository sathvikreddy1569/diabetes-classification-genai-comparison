# Claude workflow package

This folder organizes the cleaning, EDA, training, and evaluation workflow
and saved artifacts from the Claude conversation. The genuine conversation
PDF is retained here for provenance.

## Environment

From this directory, install the packages:

```powershell
python -m pip install -r requirements.txt
```

The scripts accept input/output paths so the workflow can run on Windows.
Run the complete workflow from this directory:

```powershell
python src\clean_diabetes_data.py ..\MLNN_assignment_data_2026A.xlsx outputs\cleaning
python src\eda_diabetes.py outputs\cleaning\diabetes_cleaned.csv outputs\eda
python src\train_diabetes_models.py --data outputs\cleaning\diabetes_cleaned.csv --out outputs\ml_experiments --seed 42 --n-iter 30 --cv-folds 5 --n-jobs 1
python src\evaluate_diabetes_models.py --data outputs\cleaning\diabetes_cleaned.csv --experiments outputs\ml_experiments --out outputs\evaluation --seed 42 --n-boot 1000 --n-repeats 40
```

Training saves the model pipelines, tuned parameters, held-out predictions,
and results consumed by the evaluation script. The evaluation script checks
that reloaded models reproduce the saved predictions before producing
confidence intervals, threshold analysis, feature-importance plots, and
split-variability plots.

## Saved Claude run

`outputs\cleaning`, `outputs\eda`, `outputs\ml_experiments`, and
`outputs\evaluation_original` contain the artifacts returned in the Claude
conversation. The archived training download did not include saved test
prediction CSVs needed by the later evaluation script; rerunning the workflow
above regenerates all prerequisites. The `ml_experiments` folder contains the
saved tuned models and summary tables from that run. The archived XGBoost
`.joblib` files do not reload successfully in the current environment, despite
matching the original ZIP contents. Rerun the complete workflow before relying
on those archived models for a fresh evaluation.

## Cleaning assumptions to disclose

Rows with unknown targets are excluded because they cannot be used for
supervised training. Eight normalized duplicates were removed. The cleaner
marks blood pressure below 40 and skin thickness outside 1–80 as missing;
these are assumptions and should be discussed because extreme observations
may be valid. Median imputation for model fitting is performed inside the
cross-validation pipeline. The separate imputed convenience CSV is not used
for model fitting.

This is a coursework analysis, not a clinical diagnostic tool.
