"""
Data Discretization
===================
Turns continuous or many-valued attributes into a small number of intervals.

* performance (target): Fail if G3 < 10, Pass if G3 >= 10. This is the pass
  mark of the Portuguese 0-20 grading scale.
* G3_band (equal-width): four 5-point bands over the full 0-20 scale. Equal
  width keeps the bands meaningful in grade units, and the 10-point boundary
  lines up with the pass mark.
* age_group (equal-width): three equal-width intervals over the observed ages.
  Ages are almost uniformly spaced integers, so equal width is easy to read.
* absence_level (equal-frequency): absences are strongly right-skewed (many
  zeros, a few very large values). Equal-frequency (quantile) bins give each
  level a similar number of students, so the extreme values do not squeeze
  almost everyone into the first bin. Duplicate quantile edges caused by the
  many zeros are merged, so the final number of bins is reported.

All original numeric columns are kept unchanged; the bins are added as new
columns. They are used for interpretation and reporting, not as model inputs.
"""

import numpy as np
import pandas as pd

from config import PASS_THRESHOLD, TARGET_CLASS, TARGET_GRADE


def add_performance_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy with the binary Pass/Fail target derived from G3.
    A missing G3 gives a missing label (never a guessed one).
    """
    result = df.copy()
    label = pd.Series(np.where(result[TARGET_GRADE] >= PASS_THRESHOLD, "Pass", "Fail"),
                      index=result.index, dtype=object)
    label[result[TARGET_GRADE].isna()] = np.nan
    result[TARGET_CLASS] = label
    return result


def _interval_labels(edges: np.ndarray) -> list[str]:
    """Readable labels such as '0-3' for integer-valued, right-closed bins."""
    labels = []
    for i in range(len(edges) - 1):
        # First bin includes its lower edge; later bins start after the edge.
        low = int(np.ceil(edges[i])) if i == 0 else int(np.floor(edges[i])) + 1
        high = int(np.floor(edges[i + 1]))
        labels.append(f"{low}-{high}" if low != high else f"{low}")
    return labels


def discretize_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add binned columns and return (discretized_copy, binning_details)."""
    result = add_performance_label(df)
    details = {}

    # G3_band: equal-width on the 0-20 scale, left-closed: [0,5) [5,10) [10,15) [15,20]
    grade_edges = [0, 5, 10, 15, 21]
    grade_labels = ["Very low (0-4)", "Low (5-9)", "Good (10-14)", "Excellent (15-20)"]
    result["G3_band"] = pd.cut(result[TARGET_GRADE], bins=grade_edges,
                               labels=grade_labels, right=False)
    details["G3_band"] = {
        "method": "equal-width (width 5 on the 0-20 scale)",
        "edges": grade_edges,
        "counts": result["G3_band"].value_counts(sort=False).to_dict(),
    }

    # age_group: equal-width with 3 bins over observed ages
    _, age_edges = pd.cut(result["age"], bins=3, retbins=True)
    age_labels = _interval_labels(age_edges)
    result["age_group"] = pd.cut(result["age"], bins=age_edges, labels=age_labels,
                                 include_lowest=True)
    details["age_group"] = {
        "method": "equal-width (3 bins)",
        "edges": [round(float(e), 2) for e in age_edges],
        "counts": result["age_group"].value_counts(sort=False).to_dict(),
    }

    # absence_level: equal-frequency (quartiles) with duplicate edges merged
    _, absence_edges = pd.qcut(result["absences"], q=4, retbins=True, duplicates="drop")
    absence_labels = _interval_labels(absence_edges)
    result["absence_level"] = pd.cut(result["absences"], bins=absence_edges,
                                     labels=absence_labels, include_lowest=True)
    details["absence_level"] = {
        "method": f"equal-frequency (quartiles -> {len(absence_labels)} bins "
                  "after merging duplicate edges)",
        "edges": [round(float(e), 2) for e in absence_edges],
        "counts": result["absence_level"].value_counts(sort=False).to_dict(),
    }
    return result, details
