"""
Data Integration
================
Loads the two source files (Math and Portuguese), labels each record with its
course and stacks them vertically with ``pd.concat``.

Design decisions
----------------
* Vertical integration: both files share the same 33 columns, so each row stays
  one (student, course) record. A horizontal merge would collapse the 382
  students who take both subjects and throw away the other students' records.
* Students who appear in both files are NOT removed: their Math and Portuguese
  records have different grades and are both valid observations.
* The source files are only read, never modified.
"""

from pathlib import Path

import pandas as pd

import config
from config import COURSE_COLUMN, CSV_SEPARATOR, STUDENT_IDENTITY_KEYS


def load_dataset(path: Path) -> pd.DataFrame:
    """Load one semicolon-separated source file, failing with a clear message."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place student-mat.csv and student-por.csv in the data/ folder. For the\n"
            "noisy variant, generate it first with: python tools/inject_noise.py"
        )
    return pd.read_csv(path, sep=CSV_SEPARATOR)


def load_raw_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the Math and Portuguese datasets exactly as published."""
    return load_dataset(config.MATH_FILE), load_dataset(config.PORTUGUESE_FILE)


def integrate_datasets(math_df: pd.DataFrame,
                       portuguese_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Add the ``course`` column and concatenate both datasets vertically.

    Returns the integrated DataFrame and a dictionary of integration checks.
    """
    if list(math_df.columns) != list(portuguese_df.columns):
        raise ValueError("The two datasets do not share the same columns; "
                         "vertical integration would misalign values.")

    math_labeled = math_df.assign(**{COURSE_COLUMN: "Math"})
    portuguese_labeled = portuguese_df.assign(**{COURSE_COLUMN: "Portuguese"})
    integrated = pd.concat([math_labeled, portuguese_labeled],
                           axis=0, ignore_index=True)

    # Integrity checks: no rows lost or invented by the concatenation.
    expected_rows = len(math_df) + len(portuguese_df)
    if len(integrated) != expected_rows:
        raise RuntimeError("Row count changed during integration.")

    overlap = count_cross_course_students(math_df, portuguese_df)
    info = {
        "math_shape": math_df.shape,
        "portuguese_shape": portuguese_df.shape,
        "integrated_shape": integrated.shape,
        "rows_per_course": integrated[COURSE_COLUMN].value_counts().to_dict(),
        "exact_duplicates_including_course": int(integrated.duplicated().sum()),
        "exact_duplicates_ignoring_course": int(
            integrated.drop(columns=COURSE_COLUMN).duplicated().sum()),
        "cross_course_students": overlap,
        "records_from_cross_course_students": int(
            integrated.duplicated(subset=STUDENT_IDENTITY_KEYS, keep=False).sum()),
    }
    return integrated, info


def count_cross_course_students(math_df: pd.DataFrame,
                                portuguese_df: pd.DataFrame) -> int:
    """Count matches on the UCI identity attributes (as in student-merge.R)."""
    return len(math_df.merge(portuguese_df, on=STUDENT_IDENTITY_KEYS))


def assign_student_groups(df: pd.DataFrame) -> pd.Series:
    """
    Give every record a student-group id built from the identity attributes.

    Records sharing all identity attributes (normally the same student's Math
    and Portuguese rows) get the same id. The id is used only to keep a student
    on one side of the train/test split; it is never used as a feature.
    """
    # dropna=False: a record with a missing identity value still gets a group.
    return (df.groupby(STUDENT_IDENTITY_KEYS, sort=False, dropna=False)
            .ngroup().rename("student_group"))
