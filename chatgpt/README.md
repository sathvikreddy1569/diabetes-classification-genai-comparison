# ChatGPT cleaning code

The genuine ChatGPT conversation PDF is retained in this folder. It records
the tool's data-cleaning work and its limitation: it did not execute EDA or
train the classifiers. Consequently, this folder contains a cleaner, not a
complete standalone Random Forest/XGBoost workflow; do not attribute the
separate `analysis.py` results to ChatGPT.

## Run the cleaner

From this directory, with the supplied workbook one level above:

```powershell
python diabetes_data_cleaning.py ..\MLNN_assignment_data_2026A.xlsx
```

The script writes `diabetes_cleaned.xlsx` and
`diabetes_cleaning_summary.csv` into the current directory. It preserves rows
with missing feature values, converts recognized missing/invalid measurements
to missing values, standardizes the binary target, and removes normalized
duplicates. The cleaner does not perform model imputation or evaluation.
