#!/usr/bin/env python3
"""
Data cleaning pipeline for MLNN_assignment_data_2026A.xlsx (diabetes classification).

Usage:
    python clean_diabetes_data.py [input.xlsx] [output_dir]

Design principles
-----------------
1. Never silently lose information: every change is written to an audit log
   (original Excel row, column, before, after, reason).
2. Prefer repairing a value over deleting it, and deleting a value over deleting
   a row. Rows are removed only if they are exact duplicates, have an
   unrecoverable target label, or are almost entirely empty.
3. Order matters:
      parse formats -> encode target -> remove duplicates ->
      zero-as-missing -> impossible values -> row filter -> indicators -> imputation
   Duplicates are detected on the *parsed* values (so "0,258" and 0.258 match)
   but *before* values are blanked, so two rows are never merged because both
   happened to lose the same measurements.

Outputs (in output_dir)
-----------------------
    diabetes_cleaned.csv           cleaned data, missing values left as NaN (recommended
                                   for modelling: impute AFTER the train/test split)
    diabetes_cleaned_imputed.csv   same data with median imputation (convenience copy)
    diabetes_cleaning_report.xlsx  both datasets + summary tables + full audit log
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_INPUT = Path("/mnt/user-data/uploads/MLNN_assignment_data_2026A.xlsx")
DEFAULT_OUTDIR = Path("/mnt/user-data/outputs")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "diabetes_pedigree", "age"]
TARGET = "outcome"
CANONICAL = FEATURES + [TARGET]

# Raw header (any spelling / spacing / units) -> canonical name.
HEADER_PATTERNS = [
    ("pregnancies", r"pregnan"), ("glucose", r"gluc"),
    ("blood_pressure", r"blood|pressure"), ("skin_thickness", r"skin"),
    ("insulin", r"insulin"), ("bmi", r"bmi"),
    ("diabetes_pedigree", r"pedigree|dpf"), ("age", r"\bage\b"),
    ("outcome", r"outcome|target|label"),
]

# Text that means "no value". Compared case-insensitively after stripping.
MISSING_TOKENS = {"", "?", "missing", "n/a", "na", "nan", "null", "none", "-"}
# Numeric sentinel codes that mean "no value" (never real measurements).
SENTINELS = {-999.0, -9999.0}

UNIT_RE = re.compile(
    r"\s*(mg\s*/\s*dl|mmhg|kg\s*/\s*m(?:2|\u00b2)|m?u\s*u?\s*/\s*ml)\s*$", re.I)
DECIMAL_COMMA_RE = re.compile(r"[-+]?\d+,\d+")

TARGET_MAP = {
    "1": 1, "1.0": 1, "positive": 1, "pos": 1, "yes": 1, "y": 1, "true": 1, "t": 1,
    "0": 0, "0.0": 0, "negative": 0, "neg": 0, "no": 0, "n": 0, "false": 0, "f": 0,
}

# Columns where a value of exactly 0 is physiologically impossible, so 0 is a
# disguised "not measured". 0 is NOT treated as missing for `pregnancies`
# (genuinely possible) or `age`/`diabetes_pedigree` (no zeros present/expected).
ZERO_AS_MISSING = {
    "glucose": "Plasma glucose of 0 mg/dL is incompatible with a tested, conscious patient; 0 is a 'not measured' placeholder.",
    "blood_pressure": "Diastolic pressure of 0 mmHg means no circulation; 0 is a recording placeholder.",
    "skin_thickness": "A skin-fold of 0 mm is physically impossible; ~30% zeros shows these are unrecorded measurements.",
    "insulin": "Serum insulin of exactly 0 is not physiological and ~48% zeros is a 'test not done' pattern; kept as missing (plus a was_missing flag).",
    "bmi": "BMI of 0 would need zero weight or infinite height; impossible.",
}

# Plausible clinical ranges (inclusive). Values outside are treated as entry
# errors -> NaN (the row is kept). Limits are deliberately generous so that
# extreme-but-real patients (e.g. insulin 846, BMI 67) are NOT removed.
PLAUSIBLE_RANGE = {
    "pregnancies": (0, 20),
    "glucose": (40, 500),
    "blood_pressure": (40, 150),     # diastolic; 24/30/38 mmHg are not credible here
    "skin_thickness": (1, 80),       # 99 mm is an error; 63 mm is retained
    "insulin": (1, 1000),
    "bmi": (10, 70),
    "diabetes_pedigree": (0.0, 3.0),
    "age": (18, 100),                # -25 and 500 are errors
}

MAX_MISSING_FEATURES = 4             # drop a row only if MORE than half of the 8 features are NaN
INDICATOR_THRESHOLD = 0.10           # add a "<col>_was_missing" flag if >10% of the column is missing
INTEGER_COLUMNS = ["pregnancies", "age"]

# --------------------------------------------------------------------------- #
# Operation names + default explanations (used in the audit log and summary)
# --------------------------------------------------------------------------- #
OP_BLANK = "Missing: blank cell (already empty, no change)"
OP_PLACEHOLDER = "Missing: text placeholder (?, missing, n/a) -> NaN"
OP_SENTINEL = "Missing: sentinel code (-999) -> NaN"
OP_UNPARSE = "Missing: unparseable text -> NaN"
OP_UNIT = "Format: unit suffix removed"
OP_QUOTE = "Format: stray quote characters removed"
OP_COMMA = "Format: decimal comma -> decimal point"
OP_ZEROWORD = "Format: word 'zero' -> 0"
OP_TARGET = "Target: label standardised to 0/1"
OP_BADTARGET = "Rows: dropped, unrecognised target label"
OP_DUP = "Duplicates: exact duplicate row removed"
OP_ZERO = "Invalid: impossible zero -> NaN"
OP_RANGE = "Invalid: out-of-range value -> NaN"
OP_ROWDROP = "Rows: dropped, too many missing features"
OP_IMPUTE = "Imputation: median fill (imputed copy only)"

REASONS = {
    OP_BLANK: "Cell was already empty; counted for reference only.",
    OP_PLACEHOLDER: "Text such as '?' or 'missing' is a missing-value code, not data. Converted to a real NaN.",
    OP_SENTINEL: "-999 is a sentinel code. Left in, it would wreck means and scaling. Converted to NaN.",
    OP_UNPARSE: "Text could not be interpreted as a number. Converted to NaN (row kept).",
    OP_UNIT: "The number was valid; only the unit text (mg/dL, mmHg, kg/m2) was removed.",
    OP_QUOTE: "The number was valid; only wrapping quotes (e.g. \"0.627\") were removed.",
    OP_COMMA: "European decimal comma (0,351) is the same value as 0.351; converted.",
    OP_ZEROWORD: "The word 'zero' is the number 0 spelled out; converted.",
    OP_TARGET: "Many spellings (Positive/Pos/Yes/true...) were mapped to one binary code: 1 = diabetic, 0 = not.",
    OP_BADTARGET: "No target means no supervised label, so the row cannot be used.",
    OP_DUP: "All 9 fields identical to an earlier row once formats were normalised; keeps the first occurrence.",
    OP_ROWDROP: "More than half of the features are missing; imputing nearly everything would be fabrication.",
    OP_IMPUTE: "Median of the observed values; robust to the skew in insulin/skin thickness.",
}


class Audit:
    """Collects one record per changed cell/row so every step is traceable."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def add(self, operation, column, source_row, before, after, reason=None,
            applies_to="cleaned"):
        self.records.append({
            "operation": operation, "column": column, "source_row": source_row,
            "before": "" if _is_nan(before) else str(before),
            "after": "" if _is_nan(after) else str(after),
            "reason": reason or REASONS[operation], "applies_to": applies_to,
        })

    def frame(self) -> pd.DataFrame:
        cols = ["operation", "column", "source_row", "before", "after", "reason", "applies_to"]
        return pd.DataFrame(self.records, columns=cols)


def _is_nan(x) -> bool:
    return x is None or (isinstance(x, (float, np.floating)) and np.isnan(x))


# --------------------------------------------------------------------------- #
# Step 0: load
# --------------------------------------------------------------------------- #
def load_raw(path: Path) -> pd.DataFrame:
    """Read the sheet as objects (no type guessing), find the header row, and
    rename columns to canonical names. `source_row` is the Excel row number."""
    raw = pd.read_excel(path, header=None, dtype=object)
    raw = raw.dropna(how="all").dropna(axis=1, how="all")        # blank rows/cols
    header_idx = next(i for i, r in raw.iterrows() if r.notna().sum() >= 0.5 * raw.shape[1])
    headers = raw.loc[header_idx]
    data = raw[raw.index > header_idx].copy()

    mapping: dict = {}
    for col_pos, name in headers.items():
        clean = str(name).strip().lower()
        for canon, pattern in HEADER_PATTERNS:
            if canon not in mapping.values() and re.search(pattern, clean):
                mapping[col_pos] = canon
                break
    missing = set(CANONICAL) - set(mapping.values())
    if missing:
        raise ValueError(f"Could not identify columns: {sorted(missing)}")

    data = data.rename(columns=mapping)[CANONICAL]
    data.insert(0, "source_row", data.index + 1)                 # header=None -> index 0 is Excel row 1
    return data.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Step 1: parse inconsistent numeric formats and missing-value codes
# --------------------------------------------------------------------------- #
def parse_numeric(value):
    """Return (float or NaN, [operation names applied])."""
    ops: list[str] = []
    if _is_nan(value):
        return np.nan, [OP_BLANK]
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        v = float(value)
        if v in SENTINELS:
            return np.nan, [OP_SENTINEL]
        return v, ops

    s = str(value).strip()
    unquoted = s.strip("\"'\u201c\u201d\u2018\u2019").strip()
    if unquoted != s:
        ops.append(OP_QUOTE)
        s = unquoted
    if s.lower() in MISSING_TOKENS:
        return np.nan, ops + [OP_PLACEHOLDER]
    if UNIT_RE.search(s):
        s = UNIT_RE.sub("", s).strip()
        ops.append(OP_UNIT)
    if s.lower() == "zero":
        return 0.0, ops + [OP_ZEROWORD]
    if DECIMAL_COMMA_RE.fullmatch(s):
        s = s.replace(",", ".")
        ops.append(OP_COMMA)
    try:
        v = float(s)
    except ValueError:
        return np.nan, ops + [OP_UNPARSE]
    if v in SENTINELS:
        return np.nan, ops + [OP_SENTINEL]
    return v, ops


def parse_features(df: pd.DataFrame, audit: Audit) -> pd.DataFrame:
    df = df.copy()
    for col in FEATURES:
        parsed = []
        for row, original in zip(df["source_row"], df[col]):
            number, ops = parse_numeric(original)
            for op in ops:
                audit.add(op, col, row, original, number)
            parsed.append(number)
        df[col] = pd.Series(parsed, dtype="float64")
    return df


# --------------------------------------------------------------------------- #
# Step 2: standardise the target
# --------------------------------------------------------------------------- #
def encode_target(df: pd.DataFrame, audit: Audit) -> pd.DataFrame:
    df = df.copy()
    codes = []
    for row, original in zip(df["source_row"], df[TARGET]):
        code = TARGET_MAP.get(str(original).strip().lower(), np.nan)
        plain_number = (isinstance(original, (int, float, np.integer, np.floating))
                        and not isinstance(original, (bool, np.bool_)))
        if np.isnan(code):
            audit.add(OP_BADTARGET, TARGET, row, original, np.nan)
        elif not plain_number:                                  # already-numeric 0/1 is unchanged
            audit.add(OP_TARGET, TARGET, row, original, int(code))
        codes.append(code)
    df[TARGET] = codes
    keep = df[TARGET].notna()
    return df[keep].astype({TARGET: "int8"}).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Step 3: exact duplicates (on parsed values, before any value is blanked)
# --------------------------------------------------------------------------- #
def drop_duplicates(df: pd.DataFrame, audit: Audit) -> pd.DataFrame:
    group = df.groupby(CANONICAL, dropna=False, sort=False).ngroup()
    first_row = df.groupby(group)["source_row"].transform("first")
    is_dup = group.duplicated()
    for row, original in zip(df.loc[is_dup, "source_row"], first_row[is_dup]):
        audit.add(OP_DUP, "(entire row)", row, "", "removed",
                  reason=f"{REASONS[OP_DUP]} Duplicate of source row {original}.")
    return df[~is_dup].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Step 4: zero-as-missing and impossible values
# --------------------------------------------------------------------------- #
def zeros_to_nan(df: pd.DataFrame, audit: Audit) -> pd.DataFrame:
    df = df.copy()
    for col, reason in ZERO_AS_MISSING.items():
        mask = df[col] == 0
        for row in df.loc[mask, "source_row"]:
            audit.add(OP_ZERO, col, row, 0, np.nan, reason=reason)
        df.loc[mask, col] = np.nan
    return df


def invalid_to_nan(df: pd.DataFrame, audit: Audit) -> pd.DataFrame:
    df = df.copy()
    for col, (lo, hi) in PLAUSIBLE_RANGE.items():
        mask = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        reason = (f"Outside plausible range [{lo}, {hi}] for {col}; treated as a data-entry "
                  f"error. Only the value is blanked, the row is kept.")
        for row, val in zip(df.loc[mask, "source_row"], df.loc[mask, col]):
            audit.add(OP_RANGE, col, row, val, np.nan, reason=reason)
        df.loc[mask, col] = np.nan
    return df


# --------------------------------------------------------------------------- #
# Step 5: drop nearly-empty rows, add missing indicators
# --------------------------------------------------------------------------- #
def drop_sparse_rows(df: pd.DataFrame, audit: Audit) -> pd.DataFrame:
    n_missing = df[FEATURES].isna().sum(axis=1)
    mask = n_missing > MAX_MISSING_FEATURES
    for row, n in zip(df.loc[mask, "source_row"], n_missing[mask]):
        audit.add(OP_ROWDROP, "(entire row)", row, f"{n} of {len(FEATURES)} missing", "removed")
    return df[~mask].reset_index(drop=True)


def add_missing_indicators(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    added = []
    for col in FEATURES:
        if df[col].isna().mean() > INDICATOR_THRESHOLD:
            df[f"{col}_was_missing"] = df[col].isna().astype("int8")
            added.append(f"{col}_was_missing")
    return df, added


# --------------------------------------------------------------------------- #
# Step 6: imputation (separate, optional). For real modelling, fit on TRAIN only.
# --------------------------------------------------------------------------- #
def fit_imputer(train: pd.DataFrame) -> dict[str, float]:
    """Medians of the observed values. Call on the training split only."""
    return {c: float(train[c].median()) for c in FEATURES}


def apply_imputer(df: pd.DataFrame, medians: dict[str, float],
                  audit: Audit | None = None) -> pd.DataFrame:
    df = df.copy()
    for col, med in medians.items():
        value = round(med) if col in INTEGER_COLUMNS else med
        mask = df[col].isna()
        if audit is not None:
            for row in df.loc[mask, "source_row"]:
                audit.add(OP_IMPUTE, col, row, np.nan, value,
                          applies_to="imputed copy only")
        df.loc[mask, col] = value
    return df


def finalise_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in INTEGER_COLUMNS:
        df[col] = df[col].round().astype("Int64")
    return df


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def build_summary(audit_df: pd.DataFrame) -> pd.DataFrame:
    summary = (audit_df.groupby(["operation", "column"], sort=False)
               .agg(cells_or_rows_affected=("source_row", "size"),
                    distinct_rows=("source_row", "nunique"),
                    applies_to=("applies_to", "first"),
                    explanation=("reason", "first"))
               .reset_index())
    order = [OP_BLANK, OP_PLACEHOLDER, OP_SENTINEL, OP_UNPARSE, OP_UNIT, OP_QUOTE, OP_COMMA,
             OP_ZEROWORD, OP_TARGET, OP_BADTARGET, OP_DUP, OP_ZERO, OP_RANGE, OP_ROWDROP, OP_IMPUTE]
    summary["_o"] = summary["operation"].map({o: i for i, o in enumerate(order)})
    return summary.sort_values(["_o", "column"]).drop(columns="_o").reset_index(drop=True)


def style_workbook(path: Path) -> None:
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = load_workbook(path)
    for ws in wb:
        for cell in ws[1]:
            cell.font = Font(name="Arial", bold=True, size=10, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="305496")
            cell.alignment = Alignment(vertical="center", wrap_text=True)
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.font = Font(name="Arial", size=10)
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
            ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 70)
        ws.freeze_panes = "A2"
    wb.save(path)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str]) -> None:
    in_path = Path(argv[1]) if len(argv) > 1 else DEFAULT_INPUT
    out_dir = Path(argv[2]) if len(argv) > 2 else DEFAULT_OUTDIR
    out_dir.mkdir(parents=True, exist_ok=True)

    audit, flow = Audit(), []
    df = load_raw(in_path)
    flow.append(("Rows loaded from sheet", len(df)))

    df = parse_features(df, audit)
    df = encode_target(df, audit)
    flow.append(("After removing rows with unrecognised target", len(df)))
    df = drop_duplicates(df, audit)
    flow.append(("After removing exact duplicates", len(df)))
    df = zeros_to_nan(df, audit)
    df = invalid_to_nan(df, audit)
    df = drop_sparse_rows(df, audit)
    flow.append(("After dropping rows with too many missing features", len(df)))

    df, indicators = add_missing_indicators(df)
    cleaned = finalise_types(df)

    medians = fit_imputer(cleaned)
    imputed = finalise_types(apply_imputer(df, medians, audit))

    audit_df = audit.frame()
    summary = build_summary(audit_df)
    flow_df = pd.DataFrame(flow, columns=["step", "rows_remaining"])
    flow_df["rows_removed"] = (-flow_df["rows_remaining"].diff()).fillna(0).astype(int)
    profile = pd.DataFrame({
        "missing_after_cleaning": cleaned[FEATURES].isna().sum(),
        "pct_missing": (cleaned[FEATURES].isna().mean() * 100).round(1),
        "median_used_for_imputation": pd.Series(medians),
    }).reset_index(names="column")
    target_counts = cleaned[TARGET].value_counts().sort_index()

    cleaned.to_csv(out_dir / "diabetes_cleaned.csv", index=False)
    imputed.to_csv(out_dir / "diabetes_cleaned_imputed.csv", index=False)
    xlsx = out_dir / "diabetes_cleaning_report.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Summary_Operations", index=False)
        flow_df.to_excel(xw, sheet_name="Row_Flow", index=False)
        profile.to_excel(xw, sheet_name="Missing_Profile", index=False)
        cleaned.to_excel(xw, sheet_name="Cleaned", index=False)
        imputed.to_excel(xw, sheet_name="Cleaned_Imputed", index=False)
        audit_df.to_excel(xw, sheet_name="Audit_Log", index=False)
    style_workbook(xlsx)

    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    print("\n=== ROW FLOW ===");  print(flow_df.to_string(index=False))
    print("\n=== OPERATIONS (cells or rows affected) ===")
    print(summary[["operation", "column", "cells_or_rows_affected", "distinct_rows"]].to_string(index=False))
    print("\n=== MISSING VALUES LEFT IN CLEANED DATA ===");  print(profile.to_string(index=False))
    print(f"\nTarget balance: 0 = {target_counts.get(0, 0)}, 1 = {target_counts.get(1, 0)}")
    print(f"Indicator columns added: {indicators}")
    print(f"Final shape: {cleaned.shape}\nSaved to: {out_dir}")


if __name__ == "__main__":
    main(sys.argv)
