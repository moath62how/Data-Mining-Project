"""
Data Cleaning
=============
Inspects each source dataset and repairs the problems that are actually found.

Checks performed
----------------
1. Shape, columns and data types.
2. Missing values per column.
3. Exact duplicate rows.
4. Text formatting (leading/trailing whitespace).
5. Invalid categories (values outside the UCI codebook).
6. Non-numeric values in numeric columns.
7. Out-of-range numeric values (codebook limits).
8. Domain anomalies worth documenting (G3 = 0, extreme absences).

Handling policy
---------------
* The input DataFrame is copied; the original data is never modified.
* Whitespace is stripped; invalid values are set to missing and reported.
* Missing values are NOT imputed here. Imputers live inside the modelling
  pipelines so that, for classification, they are fitted on training data only.
* Exact duplicate rows inside one file are removed and every removal is logged.
* Valid but unusual records (e.g. G3 = 0, high absences) are kept and reported:
  they are real outcomes, not errors.
"""

import pandas as pd

from config import VALID_CATEGORIES, VALID_NUMERIC_RANGES
from utils.io_utils import banner, df_to_text, section


def inspect_dataset(df: pd.DataFrame, name: str) -> dict:
    """Collect descriptive facts about a dataset without changing it."""
    text_columns = df.select_dtypes(include=["object", "string"]).columns
    numeric_columns = df.select_dtypes(include="number").columns
    return {
        "name": name,
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "n_text_columns": len(text_columns),
        "n_numeric_columns": len(numeric_columns),
        "missing_per_column": df.isna().sum(),
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def _find_invalid_categories(df: pd.DataFrame) -> dict:
    """Return {column: set_of_invalid_values} for categorical columns."""
    invalid = {}
    for column, allowed in VALID_CATEGORIES.items():
        if column in df:
            observed = set(df[column].dropna().unique())
            bad = observed - allowed
            if bad:
                invalid[column] = bad
    return invalid


def _find_out_of_range(df: pd.DataFrame) -> dict:
    """Return {column: count} of numeric values outside codebook limits."""
    out_of_range = {}
    for column, (low, high) in VALID_NUMERIC_RANGES.items():
        if column in df:
            values = df[column]
            count = int((values.notna() & ~values.between(low, high)).sum())
            if count:
                out_of_range[column] = count
    return out_of_range


def clean_dataset(raw_df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict]:
    """
    Clean one dataset and return (cleaned_copy, cleaning_log).

    Every operation is recorded in the log so the report can show exactly what
    happened, including operations that found nothing to fix.
    """
    df = raw_df.copy()  # preserve the original data
    log = {"name": name, "rows_before": len(df), "operations": []}

    # 1. Whitespace in text columns
    text_columns = df.select_dtypes(include=["object", "string"]).columns
    whitespace_cells = 0
    for column in text_columns:
        stripped = df[column].str.strip()
        whitespace_cells += int((stripped != df[column]).sum())
        df[column] = stripped
    log["operations"].append(
        f"Stripped whitespace in {len(text_columns)} text columns: "
        f"{whitespace_cells} cells changed.")

    # 2. Numeric columns must contain numbers; anything else becomes missing
    coerced_cells = 0
    for column in VALID_NUMERIC_RANGES:
        if column in df:
            before_missing = df[column].isna().sum()
            df[column] = pd.to_numeric(df[column], errors="coerce")
            coerced_cells += int(df[column].isna().sum() - before_missing)
    log["operations"].append(
        f"Checked numeric types: {coerced_cells} non-numeric cells found "
        "(set to missing).")

    # 3. Invalid categories -> missing (reported)
    invalid_categories = _find_invalid_categories(df)
    for column, bad_values in invalid_categories.items():
        df.loc[df[column].isin(bad_values), column] = pd.NA
    log["invalid_categories"] = invalid_categories
    log["operations"].append(
        "Checked categories against the codebook: "
        + (f"invalid values in {invalid_categories}" if invalid_categories
           else "all values valid."))

    # 4. Out-of-range numbers -> missing (reported)
    out_of_range = _find_out_of_range(df)
    for column in out_of_range:
        low, high = VALID_NUMERIC_RANGES[column]
        df.loc[~df[column].between(low, high), column] = pd.NA
    log["out_of_range"] = out_of_range
    log["operations"].append(
        "Checked numeric ranges against the codebook: "
        + (f"out-of-range counts {out_of_range}" if out_of_range
           else "all values inside valid ranges."))

    # 5. Missing values: reported, imputed later inside pipelines
    missing = df.isna().sum()
    log["missing_after_checks"] = missing[missing > 0].to_dict()
    log["operations"].append(
        "Missing values after checks: "
        + (f"{log['missing_after_checks']} -> handled by pipeline imputers "
           "(fitted on training data only)." if log["missing_after_checks"]
           else "none. Pipelines still include imputers as a safeguard."))

    # 6. Exact duplicates inside the file are removed, with logging
    duplicate_mask = df.duplicated()
    log["duplicates_removed"] = int(duplicate_mask.sum())
    if duplicate_mask.any():
        df = df.loc[~duplicate_mask].reset_index(drop=True)
    log["operations"].append(
        f"Exact duplicate rows removed: {log['duplicates_removed']}.")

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
        "g3_zero_absences_all_zero": bool((zero_final["absences"] == 0).all())
        if len(zero_final) else False,
        "g3_zero_mean_g1": float(zero_final["G1"].mean()) if len(zero_final) else 0.0,
        "absence_upper_fence": float(upper_fence),
        "absence_outliers": int((df["absences"] > upper_fence).sum()),
        "absences_max": int(df["absences"].max()),
    }


def build_cleaning_report(inspections: list[dict], logs: list[dict]) -> str:
    """Create the text of data_cleaning_report.txt from real results."""
    text = banner("DATA CLEANING REPORT")
    text += section("1. Original data inspection")
    for info in inspections:
        text += (f"\n[{info['name']}]\n"
                 f"  Shape: {info['shape'][0]} rows x {info['shape'][1]} columns\n"
                 f"  Numeric columns: {info['n_numeric_columns']}, "
                 f"text columns: {info['n_text_columns']}\n"
                 f"  Total missing values: {info['total_missing']}\n"
                 f"  Exact duplicate rows: {info['duplicate_rows']}\n")
    first = inspections[0]
    dtype_table = pd.DataFrame({"dtype": first["dtypes"]})
    text += "\n  Column data types (identical in both files):\n"
    text += "  " + df_to_text(dtype_table).replace("\n", "\n  ") + "\n"
    missing_table = pd.DataFrame({i["name"]: i["missing_per_column"] for i in inspections})
    text += "\n  Missing values per column:\n"
    text += "  " + df_to_text(missing_table.T, "{:.0f}").replace("\n", "\n  ") + "\n"

    text += section("2. Cleaning operations")
    for log in logs:
        text += f"\n[{log['name']}] rows before: {log['rows_before']}, " \
                f"rows after: {log['rows_after']}\n"
        for number, operation in enumerate(log["operations"], start=1):
            text += f"  {number}. {operation}\n"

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
             "  * High absence counts are inside the codebook range (0-93). They are\n"
             "    kept; scaling and equal-frequency binning reduce their influence.\n")

    text += section("4. Summary")
    removed = sum(log["rows_before"] - log["rows_after"] for log in logs)
    text += (f"  Records removed in total: {removed}\n"
             "  Original files in data/ were read only and remain unchanged.\n"
             "  Cleaned copies are exported to outputs/processed_data/.\n")
    return text
