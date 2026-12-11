"""
Train/test split shared by both classifiers
===========================================
An 80/20 split that is

* stratified on Pass/Fail, so both parts keep the original class ratio, and
* grouped by student, so the Math and Portuguese records of the same student
  (identified with the UCI identity attributes) are always on the same side.

Why grouping matters: a student's two records share all background
attributes. With a plain random split the model could see one record in
training and be tested on the "twin" record, which overstates performance.

Implementation: StratifiedGroupKFold with 5 folds (shuffle, random_state=42);
the first fold is the 20% test set and the remaining four folds form the 80%
training set. The same grouped, stratified folds are reused for
cross-validation inside the training set.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config import CV_FOLDS, RANDOM_STATE, TEST_SIZE


def make_group_kfold(n_splits: int = CV_FOLDS) -> StratifiedGroupKFold:
    """Grouped + stratified K-fold with the project's fixed seed."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                random_state=RANDOM_STATE)


def group_stratified_split(y: pd.Series, groups: pd.Series) -> dict:
    """Return train/test row positions and a description of the split."""
    n_splits = int(round(1 / TEST_SIZE))          # 0.20 -> 5 folds
    splitter = make_group_kfold(n_splits)
    train_idx, test_idx = next(splitter.split(np.zeros(len(y)), y, groups))

    shared_groups = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
    if shared_groups:
        raise RuntimeError("A student appears in both train and test sets.")

    return {
        "train_idx": train_idx,
        "test_idx": test_idx,
        "train_size": len(train_idx),
        "test_size": len(test_idx),
        "test_share": len(test_idx) / len(y),
        "train_distribution": y.iloc[train_idx].value_counts(normalize=True).to_dict(),
        "test_distribution": y.iloc[test_idx].value_counts(normalize=True).to_dict(),
        "overall_distribution": y.value_counts(normalize=True).to_dict(),
        "groups_shared": len(shared_groups),
    }
