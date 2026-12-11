"""
Classification evaluation
=========================
Computes per-class, macro and weighted metrics, the confusion matrix and a
misclassification breakdown for the Pass/Fail problem.

* Precision: of the students predicted as X, how many really are X.
* Recall: of the students who really are X, how many were found.
  Fail-class recall is the key at-risk metric: a missed failing student
  (Fail predicted as Pass) gets no support.
* F1: harmonic mean of precision and recall.
* Macro average: unweighted mean over classes (treats Fail and Pass equally,
  so it is not inflated by the majority class).
* Weighted average: mean weighted by class support.
* Balanced accuracy: mean of per-class recalls (robust to imbalance).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from config import CLASS_LABELS, COURSE_COLUMN


def compute_classification_metrics(y_true: pd.Series, y_pred: np.ndarray,
                                   courses: pd.Series | None = None) -> dict:
    """Return every metric used in the comparison for one model."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_LABELS, average=None, zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, labels=CLASS_LABELS,
                                            average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, labels=CLASS_LABELS,
                                               average="weighted", zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": macro[0], "macro_recall": macro[1], "macro_f1": macro[2],
        "weighted_precision": weighted[0], "weighted_recall": weighted[1],
        "weighted_f1": weighted[2],
    }
    for i, label in enumerate(CLASS_LABELS):
        key = label.lower()
        metrics[f"{key}_precision"] = precision[i]
        metrics[f"{key}_recall"] = recall[i]
        metrics[f"{key}_f1"] = f1[i]
        metrics[f"{key}_support"] = int(support[i])

    fail_idx, pass_idx = CLASS_LABELS.index("Fail"), CLASS_LABELS.index("Pass")
    errors = {
        "missed_fail": int(matrix[fail_idx, pass_idx]),    # Fail predicted Pass
        "false_alarm": int(matrix[pass_idx, fail_idx]),    # Pass predicted Fail
    }
    if courses is not None:
        frame = pd.DataFrame({"true": np.asarray(y_true), "pred": np.asarray(y_pred),
                              COURSE_COLUMN: np.asarray(courses)})
        errors["by_course"] = {
            course: {
                "records": len(group),
                "missed_fail": int(((group.true == "Fail") & (group.pred == "Pass")).sum()),
                "false_alarm": int(((group.true == "Pass") & (group.pred == "Fail")).sum()),
                "accuracy": float((group.true == group.pred).mean()),
            }
            for course, group in frame.groupby(COURSE_COLUMN)
        }

    return {
        "scores": {k: float(v) for k, v in metrics.items()},
        "confusion_matrix": pd.DataFrame(
            matrix, index=[f"true {c}" for c in CLASS_LABELS],
            columns=[f"pred {c}" for c in CLASS_LABELS]),
        "report_text": classification_report(y_true, y_pred, labels=CLASS_LABELS,
                                             digits=4, zero_division=0),
        "errors": errors,
    }


def mcnemar_exact_test(y_true: pd.Series, pred_a: np.ndarray,
                       pred_b: np.ndarray) -> dict:
    """
    Exact McNemar test on the test set: are the two models' error rates
    significantly different? Uses only the records where exactly one model
    is correct (the discordant pairs).
    """
    from scipy.stats import binomtest

    truth = np.asarray(y_true)
    a_correct = np.asarray(pred_a) == truth
    b_correct = np.asarray(pred_b) == truth
    only_a = int((a_correct & ~b_correct).sum())
    only_b = int((~a_correct & b_correct).sum())
    discordant = only_a + only_b
    p_value = 1.0 if discordant == 0 else binomtest(only_a, discordant, 0.5).pvalue
    return {"only_a_correct": only_a, "only_b_correct": only_b,
            "p_value": float(p_value)}
