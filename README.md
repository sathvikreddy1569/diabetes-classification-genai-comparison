# MLNN assignment: Random Forest and XGBoost

This project contains a reproducible analysis script. It reads the
supplied workbook, normalizes mixed-format values,
reports data-quality actions, performs exploratory analysis, tunes Random
Forest and XGBoost, compares stratified 70/30 and 80/20 holdouts, and writes
the results and plots to `outputs/`.

## Run

Place `MLNN_assignment_data_2026A.xlsx` beside the script, install dependencies,
and run:

```powershell
python -m pip install -r requirements.txt
python analysis.py
```

An alternate workbook path or output folder can be passed explicitly:

```powershell
python analysis.py --input "path\to\workbook.xlsx" --output-dir outputs
```

## Cleaning and modeling notes

- The script locates the actual header row, parses decimal commas, quote
  characters and measurement units, and maps the supplied target encodings to
  binary labels.
- After normalization, only exact repeated observations are removed. Values
  outside broad plausible bounds and zero-coded impossible measurements are
  marked missing rather than deleting their records.
- `cleaned_dataset_with_missing_values.csv` retains missing values. Median
  imputation is fitted inside each cross-validation/training pipeline to avoid
  leakage into the test sets.
- The target is moderately imbalanced. Search selection uses ROC AUC; held-out
  reporting also includes sensitivity/recall, specificity, precision, F1,
  balanced accuracy, and average precision.
- This is a coursework dataset, not a clinical diagnostic tool. Results should
  not be interpreted as medical advice or generalized beyond the source cohort.

## Generated files

The `outputs/` directory contains the cleaned dataset, cleaning summary,
hyperparameters, metrics by split, class/distribution/missingness/correlation
plots, confusion matrices, ROC/precision-recall plots, feature importances, and
an XGBoost training/validation log-loss curve by boosting round.

## Project contents

- `chatgpt/` contains ChatGPT's cleaning script and cleaning outputs. Its
  genuine transcript PDF is kept locally for LMS submission, not in this
  public repository. ChatGPT did not complete EDA or model training.
- `claude/` contains Claude's cleaning, EDA, training, and evaluation workflow.
  Its genuine transcript PDF is likewise kept locally for LMS submission.
- `analysis.py` is supplementary, independently run code that generates the
  report's local metrics and plots. It is not attributed to either GenAI tool.
- The report and genuine ChatGPT/Claude conversation PDFs are retained locally
  for LMS submission but excluded from this public repository. The report
  contains student-identifying information; do not publish it accidentally.

The report keeps the tool-generated results distinct from the supplemental
local analysis. The Claude workflow and its saved run use different cleaning
thresholds, so their scores are not a controlled comparison with `analysis.py`.

## Tool provenance

- `analysis.py` is the separately validated local workflow used for the
  metrics and plots in `MLNN_Assignment_Report.docx`. Its results should not be
  attributed to either chatbot.
- `chatgpt/` contains the genuine ChatGPT conversation PDF and its cleaning
  code. The conversation records that ChatGPT did not execute EDA or model
  training, so there are no ChatGPT model-performance scores.
- `claude/` contains the genuine Claude conversation PDF, its organized
  workflow, and saved outputs. The Claude results use different cleaning
  thresholds and are not a controlled comparison with `analysis.py`.

The report distinguishes the tools' actual contributions from the local
results. Upload the report and both conversation PDFs separately through the
assignment submission portal as prompt/output evidence.
