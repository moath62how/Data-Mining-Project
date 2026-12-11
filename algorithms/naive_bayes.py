"""
Gaussian Naive Bayes classification
===================================
Applies Bayes' theorem with the "naive" assumption that features are
conditionally independent given the class, and models each feature as a
normal distribution per class:

    P(class | x) is proportional to P(class) * prod_i N(x_i; mu_class,i, sigma_class,i)

* Uses exactly the same train/test split and feature list as the Decision Tree.
* Preprocessing: one-hot encoding for categories and StandardScaler for
  numeric features, all inside a Pipeline fitted on the training data only.
* Tuned with the same grouped, stratified 5-fold CV and macro-F1 metric:
  - var_smoothing: variance added for numerical stability (one-hot columns
    can have near-zero variance within a class);
  - priors: learned class frequencies, or equal priors [0.5, 0.5]. Equal
    priors are the Naive Bayes counterpart of class weighting: they stop the
    larger Pass class from dominating the decision.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from algorithms.data_split import make_group_kfold
from algorithms.decision_tree import SCORING
from preprocessing.data_transformation import build_classification_preprocessor

PARAM_GRID = {
    "model__var_smoothing": np.logspace(-9, 1, 11),   # 1e-9 ... 10
    # Classes are sorted alphabetically: ["Fail", "Pass"]
    "model__priors": [None, [0.5, 0.5]],
}


def build_pipeline(features: list[str]) -> Pipeline:
    """Encoding + scaling followed by Gaussian Naive Bayes."""
    return Pipeline([
        ("preprocess", build_classification_preprocessor(features, scale=True)),
        ("model", GaussianNB()),
    ])


def train_naive_bayes(X_train: pd.DataFrame, y_train: pd.Series,
                      groups_train: pd.Series, features: list[str]) -> dict:
    """Tune and fit Gaussian Naive Bayes with cross-validation on train only."""
    search = GridSearchCV(build_pipeline(features), PARAM_GRID, scoring=SCORING,
                          refit="f1_macro", cv=make_group_kfold(), n_jobs=-1)
    search.fit(X_train[features], y_train, groups=groups_train)
    i = search.best_index_
    cv = {name: (float(search.cv_results_[f"mean_test_{name}"][i]),
                 float(search.cv_results_[f"std_test_{name}"][i])) for name in SCORING}
    params = search.best_params_
    return {
        "pipeline": search.best_estimator_,
        "best_params": {
            "var_smoothing": float(params["model__var_smoothing"]),
            "priors": "learned from data" if params["model__priors"] is None
            else "equal [0.5, 0.5]",
        },
        "cv": cv,
    }
