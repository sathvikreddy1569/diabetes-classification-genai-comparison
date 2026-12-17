"""
Conservative cleaning pipeline for the diabetes classification dataset.

Usage:
    python diabetes_data_cleaning.py "MLNN_assignment_data_2026A(1).xlsx"

Outputs:
    diabetes_cleaned.xlsx
    diabetes_cleaning_summary.csv

The source workbook is never overwritten.
"""
from pathlib import Path
import sys
import re
import numpy as np
import pandas as pd

EXPECTED_COLUMNS = [
    "Pregnancies",
    "glucose_level (mg/dL)",
    "Blood Pressure",
    "SKIN_THICKNESS",
    "Insulin (mu U/ml)",
    "BMI",
    "Diabetes_Pedigree_Func",
    "Age",
    "Outcome / Target",
]

TARGET_COL = "Outcome / Target"
NUMERIC_COLS = EXPECTED_COLUMNS[:-1]

MISSING_TOKENS = {
    "", "?", "missing", "na", "n/a", "nan", "null", "none", "not available"
}
POSITIVE_LABELS = {"1", "1.0", "yes", "y", "true", "positive", "pos"}
NEGATIVE_LABELS = {"0", "0.0", "no", "n", "false", "negative", "neg"}

def normalize_text(value):
    """Trim whitespace and remove wrapping quotes without changing the value."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    # Remove repeated matching outer quote pairs, e.g. '"0.627"'.
    while len(s) >= 2 and s[0] == s[-1] and s[0] in {"'", '"'}:
        s = s[1:-1].strip()
    return s

def parse_numeric(value):
    """Parse numeric strings, units, quoted values and decimal-comma values."""
    s = normalize_text(value)
    if pd.isna(s):
        return np.nan
    if s.lower() in MISSING_TOKENS or s.lower() == "zero":
        return np.nan if s.lower() in MISSING_TOKENS else 0.0

    # Remove common units and other non-numeric characters, preserving sign,
    # decimal point and scientific notation. A comma is treated as decimal
    # separator only when there is no decimal point.
    if "," in s and "." not in s:
        s = s.replace(",", ".")
    s = re.sub(r"(?i)\s*(mg/dl|mmhg|kg/m2|kg/m²|mu\s*u/ml)\s*", "", s)
    s = s.replace(" ", "")
    # Extract a numeric token; malformed strings become NaN, not guessed values.
    match = re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s)
    if not match:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan

def clean_diabetes_file(input_path):
    input_path = Path(input_path)

    # Find the first non-empty row and use it as the header. This handles the
    # blank first Excel row present in this workbook.
    raw = pd.read_excel(input_path, sheet_name=0, header=None, dtype=object)
    nonempty_rows = raw.index[raw.notna().any(axis=1)].tolist()
    if not nonempty_rows:
        raise ValueError("The worksheet is empty.")
    header_row = nonempty_rows[0]
    headers = [normalize_text(x) for x in raw.iloc[header_row].tolist()]
    data = raw.iloc[header_row + 1:].copy()
    data.columns = headers
    data = data.dropna(how="all").reset_index(drop=True)

    # Match known columns exactly, but fail loudly rather than silently
    # misclassifying an unknown/missing column.
    missing_columns = [c for c in EXPECTED_COLUMNS if c not in data.columns]
    if missing_columns:
        raise ValueError(f"Expected columns not found: {missing_columns}")

    original_rows = len(data)
    summary = []

    def log(operation, records_affected, detail, cells_affected=None):
        summary.append({
            "cleaning_operation": operation,
            "records_affected": int(records_affected),
            "cells_affected": int(cells_affected if cells_affected is not None else records_affected),
            "details": detail
        })

    # 1. Normalize text formatting and parse numeric columns.
    formatting_cells = 0
    formatting_rows = set()
    for col in NUMERIC_COLS:
        before = data[col].copy()
        parsed = before.map(parse_numeric)
        for idx, value in before.items():
            if isinstance(value, str):
                formatting_cells += 1
                formatting_rows.add(idx)
        data[col] = parsed
    log("Numeric parsing / format normalization", len(formatting_rows),
        "Rows containing string-formatted numeric/missing entries parsed into consistent numeric values.",
        formatting_cells)

    # 2. Standardize target labels. Unknown labels are preserved as missing
    # target values so they can be reviewed rather than guessed.
    target_before = data[TARGET_COL].copy()
    target_normalized = target_before.map(normalize_text)
    target_out = []
    unknown_targets = 0
    for value in target_normalized:
        if pd.isna(value) or str(value).lower() in MISSING_TOKENS:
            target_out.append(np.nan)
        elif str(value).lower() in POSITIVE_LABELS:
            target_out.append(1)
        elif str(value).lower() in NEGATIVE_LABELS:
            target_out.append(0)
        else:
            target_out.append(np.nan)
            unknown_targets += 1
    data[TARGET_COL] = pd.Series(target_out, index=data.index, dtype="Int64")
    target_changed = int((target_normalized.astype(str).str.lower() !=
                          data[TARGET_COL].astype(str).str.lower()).sum())
    log("Binary target standardization", target_changed,
        f"Positive aliases -> 1; negative aliases -> 0; unknown/missing labels -> NA. Unknown labels encountered: {unknown_targets}.",
        target_changed)

    # 3. Record missing values after parsing, before invalid-measurement rules.
    missing_cells = int(data[NUMERIC_COLS].isna().sum().sum())
    missing_rows = int(data[NUMERIC_COLS].isna().any(axis=1).sum())
    log("Missing-value normalization", missing_rows,
        "Rows with one or more missing numeric values after parsing; recognized blank cells, ?, missing, NA/null and unparseable numeric strings as NaN.",
        missing_cells)

    # 4. Invalid values. A zero is valid for pregnancies, but is not a
    # physically meaningful recorded value for glucose, diastolic blood
    # pressure, skin thickness, insulin or BMI in this dataset context.
    invalid_counts = {}
    invalid_rows = set()
    rules = {
        "Pregnancies": lambda s: (s < 0) | (s % 1 != 0),
        "glucose_level (mg/dL)": lambda s: s <= 0,
        "Blood Pressure": lambda s: s <= 0,
        "SKIN_THICKNESS": lambda s: s <= 0,
        "Insulin (mu U/ml)": lambda s: s <= 0,
        "BMI": lambda s: s <= 0,
        "Diabetes_Pedigree_Func": lambda s: s < 0,
        "Age": lambda s: (s <= 0) | (s > 120),
    }
    for col, rule in rules.items():
        mask = data[col].notna() & rule(data[col])
        invalid_counts[col] = int(mask.sum())
        invalid_rows.update(data.index[mask].tolist())
        data.loc[mask, col] = np.nan
    total_invalid = sum(invalid_counts.values())
    log("Invalid measurement handling", len(invalid_rows),
        "Converted nonphysical values to NaN: negative/fractional pregnancies; nonpositive glucose, BP, skin thickness, insulin and BMI; negative pedigree score; age <=0 or >120. Counts by column: " +
        "; ".join(f"{k}={v}" for k, v in invalid_counts.items()),
        total_invalid)

    # 5. Integer-like columns are stored as nullable integers.
    for col in ["Pregnancies", "Age"]:
        data[col] = data[col].round().astype("Int64")
    for col in NUMERIC_COLS:
        if col not in ["Pregnancies", "Age"]:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    data[TARGET_COL] = data[TARGET_COL].astype("Int64")

    # 6. Drop exact duplicates after normalization so formatting-only
    # differences do not prevent duplicate detection. Keep first occurrence.
    duplicate_mask = data.duplicated(keep="first")
    duplicates_removed = int(duplicate_mask.sum())
    data = data.loc[~duplicate_mask].reset_index(drop=True)
    log("Duplicate observations removed", duplicates_removed,
        "Exact duplicates detected after standardizing formats and target labels; first occurrence retained.",
        duplicates_removed)

    # 7. Final validation and summary metrics.
    log("Rows retained in cleaned dataset", len(data),
        f"Started with {original_rows} data rows; {original_rows - len(data)} rows removed as duplicate excess records. Missing values are retained for later imputation.",
        len(data))
    summary_df = pd.DataFrame(summary)
    return data, summary_df

if __name__ == "__main__":
    input_file = sys.argv[1] if len(sys.argv) > 1 else "MLNN_assignment_data_2026A(1).xlsx"
    cleaned, report = clean_diabetes_file(input_file)
    cleaned.to_excel("diabetes_cleaned.xlsx", index=False)
    report.to_csv("diabetes_cleaning_summary.csv", index=False)
    print("Cleaned shape:", cleaned.shape)
    print("Missing values by column:")
    print(cleaned.isna().sum().to_string())
    print("\\nCleaning summary:")
    print(report.to_string(index=False))
