"""
Data Cleaning
=============
Inspects each source dataset and repairs the problems that are actually found.

Checks performed (in this order)
--------------------------------
1. Shape, columns and data types (numeric columns stored as text are flagged).
2. Text formatting: leading/trailing whitespace and letter case of categories
   ("YES" -> "yes", " gp " -> "GP").
3. Exact duplicate rows (checked after formatting, so copies that differ only
   in spacing or case are also caught).
4. Non-numeric values in numeric columns ("?", "unknown").
5. Invalid categories (values that do not exist in the UCI codebook).
6. Out-of-range numeric values (outside the codebook limits, e.g. age 99).
7. Missing values per column.
8. Domain anomalies worth documenting (G3 = 0, statistical absence outliers).

Handling policy
---------------
* The input DataFrame is copied; the source file is never modified.
* Formatting problems are corrected in place (the value is valid once fixed).
* Exact duplicate rows are removed and every removal is logged.
* Non-numeric, invalid and out-of-range values are errors that cannot be
  corrected reliably, so they are set to missing and reported.
* Missing values are NOT imputed here. Imputers (median for numbers, most
  frequent value for categories) live inside the modelling pipelines, so for
  classification they are fitted on the training data only (no leakage).
  A record whose target G3 is missing cannot be labelled: it stays available
  for clustering, which does not use G3, and is excluded from classification.
* Valid but unusual records (G3 = 0, high absences inside the codebook range)
  are kept and reported: they are real outcomes, not errors.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from config import VALID_CATEGORIES, VALID_NUMERIC_RANGES
from utils.io_utils import banner, df_to_text, section


def inspect_dataset(df: pd.DataFrame, name: str) -> dict:
    """Collect descriptive facts about a dataset without changing it."""
    text_columns = df.select_dtypes(include=["object", "string"]).columns
    numeric_columns = df.select_dtypes(include="number").columns
    numeric_stored_as_text = [c for c in VALID_NUMERIC_RANGES
                              if c in df and c in text_columns]
    return {
        "name": name,
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "n_text_columns": len(text_columns),
        "n_numeric_columns": len(numeric_columns),
        "numeric_stored_as_text": numeric_stored_as_text,
        "missing_per_column": df.isna().sum(),
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def clean_dataset(raw_df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict]:
    """
    Clean one dataset and return (cleaned_copy, cleaning_log).

    Every operation is recorded in the log, including operations that found
    nothing to fix, so the report shows exactly what was checked.
    """
    df = raw_df.copy()  # preserve the original data
    log = {"name": name, "rows_before": len(df), "operations": []}
    categorical = [c for c in VALID_CATEGORIES if c in df]

    # 1. Text formatting: whitespace and letter case of categories
    text_columns = df.select_dtypes(include=["object", "string"]).columns
    for column in text_columns:
        df[column] = df[column].str.strip()
    formatting_fixed = {}
    for column in categorical:
        canonical = {value.lower(): value for value in VALID_CATEGORIES[column]}
        normalized = df[column].map(
            lambda v: canonical.get(v.lower(), v) if isinstance(v, str) else v)
        changed = (raw_df[column].notna()
                   & (normalized.astype(str) != raw_df[column].astype(str)))
        if changed.any():
            formatting_fixed[column] = int(changed.sum())
        df[column] = normalized
    log["formatting_fixed"] = formatting_fixed
    log["operations"].append(
        "Standardised text (stripped spaces, matched category case to the "
        f"codebook): {sum(formatting_fixed.values())} cells corrected"
        + (f" {formatting_fixed}." if formatting_fixed else "."))

    # 2. Exact duplicates (after formatting, so near-copies are caught too)
    duplicate_mask = df.duplicated()
    log["duplicates_removed"] = int(duplicate_mask.sum())
    log["duplicate_rows"] = df.index[duplicate_mask].tolist()
    if duplicate_mask.any():
        df = df.loc[~duplicate_mask].reset_index(drop=True)
    log["operations"].append(
        f"Exact duplicate rows removed: {log['duplicates_removed']}"
        + (f" (source rows {log['duplicate_rows']})." if log["duplicate_rows"] else "."))

    # Missing cells present in the source (after removing duplicate copies)
    log["missing_in_source"] = int(df.isna().sum().sum())

    # 3. Numeric columns must contain numbers; anything else becomes missing
    non_numeric = {}
    for column in VALID_NUMERIC_RANGES:
        if column in df:
            before_missing = df[column].isna().sum()
            df[column] = pd.to_numeric(df[column], errors="coerce")
            added = int(df[column].isna().sum() - before_missing)
            if added:
                non_numeric[column] = added
    log["non_numeric"] = non_numeric
    log["operations"].append(
        f"Non-numeric values in numeric columns set to missing: "
        f"{sum(non_numeric.values())}" + (f" {non_numeric}." if non_numeric else "."))

    # 4. Invalid categories -> missing (reported)
    invalid_categories = {}
    for column in categorical:
        observed = df[column].dropna()
        bad_mask = df[column].notna() & ~df[column].isin(VALID_CATEGORIES[column])
        if bad_mask.any():
            invalid_categories[column] = {
                "values": sorted(set(observed[~observed.isin(VALID_CATEGORIES[column])])),
                "cells": int(bad_mask.sum())}
            df.loc[bad_mask, column] = np.nan
    log["invalid_categories"] = invalid_categories
    log["operations"].append(
        "Invalid categories set to missing: "
        f"{sum(v['cells'] for v in invalid_categories.values())}"
        + (f" {invalid_categories}." if invalid_categories else " (all values valid)."))

    # 5. Out-of-range numbers -> missing (reported). Convert to float first:
    #    pandas 3 refuses to put a missing value into an integer column.
    out_of_range = {}
    for column, (low, high) in VALID_NUMERIC_RANGES.items():
        if column not in df:
            continue
        bad_mask = df[column].notna() & ~df[column].between(low, high)
        if bad_mask.any():
            out_of_range[column] = {"values": sorted(df.loc[bad_mask, column].unique().tolist()),
                                    "cells": int(bad_mask.sum())}
            df[column] = df[column].astype("float64")
            df.loc[bad_mask, column] = np.nan
    log["out_of_range"] = out_of_range
    log["operations"].append(
        "Out-of-range numbers (codebook limits) set to missing: "
        f"{sum(v['cells'] for v in out_of_range.values())}"
        + (f" {out_of_range}." if out_of_range else " (all values inside valid ranges)."))

    # 6. Missing values: reported, imputed later inside the pipelines
    log["missing_per_column"] = df.isna().sum()
    total_missing = int(log["missing_per_column"].sum())
    log["missing_target"] = int(df["G3"].isna().sum())
    log["operations"].append(
        f"Missing values after all checks: {total_missing} cells in "
        f"{int(df.isna().any(axis=1).sum())} records -> imputed inside the pipelines "
        "(median / most frequent; fitted on training data for classification). "
        f"Records with missing target G3: {log['missing_target']} (kept for clustering, "
        "excluded from classification)." if total_missing else
        "Missing values after all checks: none. Pipelines still include imputers as a "
        "safeguard.")

    # 7. Domain anomalies: documented, records kept
    log["anomalies"] = describe_anomalies(df)
    log["rows_after"] = len(df)
    return df, log


def describe_anomalies(df: pd.DataFrame) -> dict:
    """Describe valid-but-unusual patterns that deserve a note in the report."""
    zero_final = df[df["G3"] == 0]
    q1, q3 = df["absences"].quantile([0.25, 0.75])
    upper_fence = q3 + 1.5 * (q3 - q1)
    return {
        "g3_zero_count": len(zero_final),
        "g3_zero_with_g2_zero": int((zero_final["G2"] == 0).sum()),
        "g3_zero_absences_all_zero": bool((zero_final["absences"].dropna() == 0).all())
        if len(zero_final) else False,
        "g3_zero_mean_g1": float(zero_final["G1"].mean()) if len(zero_final) else 0.0,
        "absence_upper_fence": float(upper_fence),
        "absence_outliers": int((df["absences"] > upper_fence).sum()),
        "absences_max": int(df["absences"].max()),
    }


def compare_with_injection_log(logs: list[dict], log_path: Path) -> str:
    """
    For the noisy demo data only: compare what cleaning detected with what
    tools/inject_noise.py injected, per file and problem type.
    """
    injected = pd.read_csv(log_path)
    file_names = {"Math": "student-mat.csv", "Portuguese": "student-por.csv"}
    rows = []
    for log in logs:
        counts = injected[injected.file == file_names[log["name"]]]["type"].value_counts()
        detected = {
            "missing value": log["missing_in_source"],
            "outlier (out of range)": sum(v["cells"] for v in log["out_of_range"].values()),
            "non-numeric value": sum(log["non_numeric"].values()),
            "inconsistent text": sum(log["formatting_fixed"].values()),
            "invalid category": sum(v["cells"] for v in log["invalid_categories"].values()),
            "duplicate row": log["duplicates_removed"],
        }
        for kind, found in detected.items():
            expected = int(counts.get(kind, 0))
            rows.append({"dataset": log["name"], "problem": kind, "injected": expected,
                         "detected": found, "match": "yes" if expected == found else "NO"})
    table = pd.DataFrame(rows)
    all_match = (table["match"] == "yes").all()
    text = section("5. Verification against the injection log (noisy demo data)")
    text += df_to_text(table, index=False) + "\n"
    text += ("\n  Every injected problem was detected and handled.\n" if all_match else
             "\n  Some counts differ: see rows marked NO.\n")
    return text


def build_cleaning_report(inspections: list[dict], logs: list[dict],
                          verification: str = "") -> str:
    """Create the text of data_cleaning_report.txt from real results."""
    text = banner("DATA CLEANING REPORT")
    text += section("1. Original data inspection")
    for info in inspections:
        text += (f"\n[{info['name']}]\n"
                 f"  Shape: {info['shape'][0]} rows x {info['shape'][1]} columns\n"
                 f"  Numeric columns: {info['n_numeric_columns']}, "
                 f"text columns: {info['n_text_columns']}\n"
                 f"  Numeric columns stored as text: "
                 f"{info['numeric_stored_as_text'] or 'none'}\n"
                 f"  Total missing values: {info['total_missing']}\n"
                 f"  Exact duplicate rows: {info['duplicate_rows']}\n")
    dtype_table = pd.DataFrame({i["name"]: i["dtypes"] for i in inspections})
    text += "\n  Column data types as loaded:\n"
    text += "  " + dtype_table.to_string().replace("\n", "\n  ") + "\n"
    missing_table = pd.DataFrame({i["name"]: i["missing_per_column"] for i in inspections})
    text += "\n  Missing values per column (as loaded):\n"
    text += "  " + df_to_text(missing_table.T, "{:.0f}").replace("\n", "\n  ") + "\n"

    text += section("2. Cleaning operations")
    for log in logs:
        text += f"\n[{log['name']}] rows before: {log['rows_before']}, " \
                f"rows after: {log['rows_after']}\n"
        for number, operation in enumerate(log["operations"], start=1):
            text += f"  {number}. {operation}\n"
    after = pd.DataFrame({log["name"]: log["missing_per_column"] for log in logs})
    after = after[(after > 0).any(axis=1)]
    if not after.empty:
        text += "\n  Missing values per column after cleaning (imputed in the pipelines):\n"
        text += "  " + df_to_text(after.T, "{:.0f}").replace("\n", "\n  ") + "\n"

    text += section("3. Documented anomalies (records kept)")
    for log in logs:
        a = log["anomalies"]
        text += (f"\n[{log['name']}]\n"
                 f"  Records with final grade G3 = 0: {a['g3_zero_count']} "
                 f"(of which G2 = 0: {a['g3_zero_with_g2_zero']}).\n"
                 f"  All of them have 0 absences: {a['g3_zero_absences_all_zero']}; "
                 f"their mean G1 is {a['g3_zero_mean_g1']:.2f}.\n"
                 f"  Absences above the IQR fence ({a['absence_upper_fence']:.1f}): "
                 f"{a['absence_outliers']} records, max = {a['absences_max']}.\n")
    text += ("\nInterpretation:\n"
             "  * G3 = 0 combined with zero absences and non-zero earlier grades\n"
             "    most likely means the student did not sit the final evaluation\n"
             "    (e.g. dropped out). It is a genuine Fail outcome, so the records\n"
             "    are kept instead of being treated as errors.\n"
             "  * Values outside the codebook range are impossible (errors) and were\n"
             "    set to missing. High absence counts inside the range (0-93) are\n"
             "    statistical outliers but plausible, so they are kept; scaling and\n"
             "    equal-frequency binning reduce their influence.\n")

    text += section("4. Summary")
    removed = sum(log["rows_before"] - log["rows_after"] for log in logs)
    text += (f"  Records removed in total: {removed} (exact duplicates only)\n"
             "  Source files were read only and remain unchanged.\n"
             "  Cleaned copies are exported to processed_data/.\n")
    text += verification
    return text
