"""
Exploratory data analysis of the integrated, discretized dataset.

All statistics are computed from the data at run time and written to
data_analysis_report.txt.
"""

import pandas as pd

from config import (BINARY_FEATURES, GRADE_COLUMNS, NOMINAL_FEATURES,
                    NUMERIC_FEATURES, ORDINAL_NUMERIC_FEATURES)
from utils.io_utils import banner, df_to_text, section


def analyze(df: pd.DataFrame) -> dict:
    """Compute descriptive statistics and simple outcome relationships."""
    numeric_cols = NUMERIC_FEATURES + ORDINAL_NUMERIC_FEATURES + GRADE_COLUMNS
    labeled = df[df["performance"].notna()]       # records with a known G3
    fail = (labeled["performance"] == "Fail")

    correlation_with_g3 = (df[numeric_cols].corr()["G3"].drop("G3")
                           .sort_values(key=lambda s: -s.abs()))

    def fail_rate_by(column: str) -> pd.DataFrame:
        grouped = labeled.groupby(column, observed=True)
        return pd.DataFrame({"records": grouped.size(),
                             "fail_rate": grouped["performance"].apply(
                                 lambda s: (s == "Fail").mean())})

    categorical_fail_rates = {
        column: fail_rate_by(column)
        for column in ["failures", "higher", "schoolsup", "studytime",
                       "absence_level", "age_group", "school", "course"]
    }
    categorical_summary = {c: df[c].value_counts().to_dict()
                           for c in BINARY_FEATURES + NOMINAL_FEATURES}
    return {
        "shape": df.shape,
        "missing_target": int(df["performance"].isna().sum()),
        "describe": df[numeric_cols].describe().T,
        "g3_by_course": df.groupby("course")["G3"].describe(),
        "performance_counts": df["performance"].value_counts(),
        "performance_by_course": pd.crosstab(df["course"], df["performance"],
                                             normalize="index"),
        "fail_rate": float(fail.mean()),
        "correlation_with_g3": correlation_with_g3,
        "categorical_fail_rates": categorical_fail_rates,
        "categorical_summary": categorical_summary,
        "g1_g2_correlation": float(df["G1"].corr(df["G2"])),
        "g2_g3_correlation": float(df["G2"].corr(df["G3"])),
    }


def build_analysis_report(results: dict, integration_info: dict) -> str:
    """Text of data_analysis_report.txt."""
    text = banner("DATA ANALYSIS REPORT")
    text += section("1. Integrated dataset")
    text += (f"  Shape: {results['shape'][0]} rows x {results['shape'][1]} columns "
             "(33 original + course + performance + 3 discretized bins)\n"
             f"  Records per course: {integration_info['rows_per_course']}\n"
             f"  Students present in both courses (UCI identity keys): "
             f"{integration_info['cross_course_students']}\n"
             f"  Records with missing G3 (no Pass/Fail label): {results['missing_target']}\n"
             "  Statistics below ignore missing cells; fail rates use labelled records.\n")

    text += section("2. Descriptive statistics (numeric and ordinal features)")
    text += df_to_text(results["describe"], "{:.2f}") + "\n"

    text += section("3. Final grade (G3) by course")
    text += df_to_text(results["g3_by_course"], "{:.2f}") + "\n"

    text += section("4. Pass / Fail distribution")
    counts = results["performance_counts"]
    for label, count in counts.items():
        text += f"  {label}: {count} ({count / counts.sum():.1%})\n"
    text += "\n  Share within each course:\n"
    text += df_to_text(results["performance_by_course"], "{:.3f}") + "\n"
    text += (f"\n  Pass is the majority class; Fail is {results['fail_rate']:.1%} of "
             "records,\n  so metrics beyond accuracy (Fail recall, macro F1) are needed.\n")

    text += section("5. Correlation of numeric features with G3 (Pearson)")
    for name, value in results["correlation_with_g3"].items():
        text += f"  {name:<12} {value:+.3f}\n"
    text += (f"\n  G1-G2 correlation: {results['g1_g2_correlation']:.3f}; "
             f"G2-G3 correlation: {results['g2_g3_correlation']:.3f}.\n"
             "  Prior grades are by far the strongest predictors of the final grade.\n")

    text += section("6. Fail rate by selected attributes")
    for column, table in results["categorical_fail_rates"].items():
        text += f"\n  {column}:\n"
        text += "  " + df_to_text(table, "{:.3f}").replace("\n", "\n  ") + "\n"

    text += section("7. Categorical value counts")
    for column, counts in results["categorical_summary"].items():
        text += f"  {column:<11} {counts}\n"
    return text
