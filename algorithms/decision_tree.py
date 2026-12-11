"""
Decision Tree classification
============================
Learns if/else rules that split students into Pass and Fail.

* Both split criteria are trained and compared:
  - Gini impurity: 1 - sum(p_i^2)
  - Entropy (information gain): -sum(p_i * log2 p_i)
* Hyper-parameters are tuned with grouped, stratified 5-fold cross-validation
  on the TRAINING set only (the test set is never used for tuning):
  max_depth, min_samples_leaf and class_weight.
* class_weight="balanced" is one of the candidates: it gives the minority
  Fail class more weight. Cross-validation decides whether it helps, so the
  imbalance handling is justified by evidence rather than assumed.
* Selection metric: macro F1, which treats Fail and Pass equally and is not
  inflated by the larger Pass class.
* The final criterion is chosen by cross-validation score (not by test score),
  and both criteria are then reported on the test set for comparison.
* Trees need no feature scaling; the preprocessor only encodes categories.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

from algorithms.data_split import make_group_kfold
from config import RANDOM_STATE
from preprocessing.data_transformation import build_classification_preprocessor

CRITERIA = ["gini", "entropy"]
PARAM_GRID = {
    "model__max_depth": [2, 3, 4, 5, 6, 8, 10, None],
    "model__min_samples_leaf": [1, 5, 10, 20],
    "model__class_weight": [None, "balanced"],
}
SCORING = {
    "f1_macro": "f1_macro",
    "fail_recall": make_scorer(recall_score, pos_label="Fail"),
    "accuracy": "accuracy",
}


def build_pipeline(features: list[str], criterion: str) -> Pipeline:
    """Encoding (no scaling) followed by a decision tree."""
    return Pipeline([
        ("preprocess", build_classification_preprocessor(features, scale=False)),
        ("model", DecisionTreeClassifier(criterion=criterion,
                                         random_state=RANDOM_STATE)),
    ])


def _cv_summary(search: GridSearchCV) -> dict:
    """Mean and std of each CV metric for the best parameter combination."""
    i = search.best_index_
    results = search.cv_results_
    return {name: (float(results[f"mean_test_{name}"][i]),
                   float(results[f"std_test_{name}"][i])) for name in SCORING}


def train_decision_tree(X_train: pd.DataFrame, y_train: pd.Series,
                        groups_train: pd.Series, features: list[str]) -> dict:
    """Tune and fit one tree per criterion; choose the criterion by CV."""
    per_criterion = {}
    for criterion in CRITERIA:
        search = GridSearchCV(build_pipeline(features, criterion), PARAM_GRID,
                              scoring=SCORING, refit="f1_macro",
                              cv=make_group_kfold(), n_jobs=-1)
        search.fit(X_train[features], y_train, groups=groups_train)
        per_criterion[criterion] = {
            "pipeline": search.best_estimator_,
            "best_params": {k.replace("model__", ""): v
                            for k, v in search.best_params_.items()},
            "cv": _cv_summary(search),
        }

    # Choose by CV macro F1 (3 decimals); on a tie prefer the shallower tree.
    def rank(criterion):
        info = per_criterion[criterion]
        depth = info["pipeline"].named_steps["model"].get_depth()
        return (round(info["cv"]["f1_macro"][0], 3), -depth)

    selected = max(CRITERIA, key=rank)
    return {"per_criterion": per_criterion, "selected_criterion": selected,
            "pipeline": per_criterion[selected]["pipeline"]}


def feature_importance(pipeline: Pipeline) -> pd.Series:
    """Impurity-based importance of every encoded feature, sorted."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    return pd.Series(importances, index=names,
                     name="importance").sort_values(ascending=False)


def tree_rules(pipeline: Pipeline, max_depth: int = 6) -> str:
    """The learned tree as readable if/else rules."""
    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    return export_text(pipeline.named_steps["model"], feature_names=names,
                       max_depth=max_depth, decimals=2)


def tree_summary(pipeline: Pipeline) -> dict:
    """Depth and number of leaves of the fitted tree."""
    model = pipeline.named_steps["model"]
    return {"depth": int(model.get_depth()), "leaves": int(model.get_n_leaves()),
            "classes": list(np.asarray(model.classes_))}
