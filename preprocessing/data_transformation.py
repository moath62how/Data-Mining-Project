"""
Data Transformation
===================
Builds scikit-learn ColumnTransformers that turn the mixed-type student data
into a numeric matrix.

Encoding choices
----------------
* Nominal categories (Mjob, Fjob, reason, guardian): One-Hot Encoding.
  ``handle_unknown="ignore"`` maps an unseen category to all zeros instead of
  crashing.
* Two-valued categories (school, sex, yes/no flags, course): One-Hot Encoding
  with ``drop="if_binary"``, which gives a single 0/1 column per feature.
* Genuinely ordered text category (famsize: LE3 < GT3): OrdinalEncoder with
  the order set explicitly, so the code reflects the real order.
* Integer-coded ordinal scales (Medu, studytime, Dalc, ...): their codes are
  already ordered numbers, so they stay numeric.
* Numeric features: StandardScaler for algorithms that are sensitive to scale
  (K-Means, Ward clustering, Gaussian Naive Bayes). Decision trees split on
  thresholds and do not need scaling.

Separate preprocessors are built for clustering and classification. For
classification the preprocessor is placed inside a Pipeline, so it is fitted on
the training data only (no information from the test set leaks in).
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from config import (BINARY_FEATURES, COURSE_COLUMN, NOMINAL_FEATURES,
                    NUMERIC_FEATURES, ORDINAL_NUMERIC_FEATURES,
                    ORDINAL_TEXT_FEATURES)

# Columns treated as plain numbers (counts, ordered integer scales, prior grades)
_NUMERIC_LIKE = NUMERIC_FEATURES + ORDINAL_NUMERIC_FEATURES + ["G1", "G2"]
_BINARY_LIKE = BINARY_FEATURES + [COURSE_COLUMN]


def split_feature_types(features: list[str]) -> dict[str, list[str]]:
    """Group a feature list by the encoding each feature needs."""
    groups = {
        "numeric": [f for f in features if f in _NUMERIC_LIKE],
        "ordinal_text": [f for f in features if f in ORDINAL_TEXT_FEATURES],
        "binary": [f for f in features if f in _BINARY_LIKE],
        "nominal": [f for f in features if f in NOMINAL_FEATURES],
    }
    assigned = sum(groups.values(), [])
    unassigned = set(features) - set(assigned)
    if unassigned:
        raise ValueError(f"No encoding rule for features: {sorted(unassigned)}")
    return groups


def _build_column_transformer(features: list[str], scale: bool) -> ColumnTransformer:
    """Shared builder used by the clustering and classification preprocessors."""
    groups = split_feature_types(features)

    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    ordinal_steps = [
        ("encode", OrdinalEncoder(
            categories=[ORDINAL_TEXT_FEATURES[f] for f in groups["ordinal_text"]],
            handle_unknown="use_encoded_value", unknown_value=np.nan)),
        ("impute", SimpleImputer(strategy="most_frequent")),
    ]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
        ordinal_steps.append(("scale", StandardScaler()))

    transformers = [
        ("numeric", Pipeline(numeric_steps), groups["numeric"]),
        ("ordinal", Pipeline(ordinal_steps), groups["ordinal_text"]),
        ("binary", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                     sparse_output=False)),
        ]), groups["binary"]),
        ("nominal", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), groups["nominal"]),
    ]
    # Drop empty groups (e.g. a feature set without nominal columns)
    transformers = [t for t in transformers if t[2]]
    return ColumnTransformer(transformers, remainder="drop",
                             verbose_feature_names_out=False)


def build_clustering_preprocessor(features: list[str]) -> ColumnTransformer:
    """Preprocessor for K-Means and Ward clustering (scaled numeric features)."""
    return _build_column_transformer(features, scale=True)


def build_classification_preprocessor(features: list[str],
                                      scale: bool) -> ColumnTransformer:
    """Preprocessor for classification; ``scale`` is False for decision trees."""
    return _build_column_transformer(features, scale=scale)


def transform_for_clustering(df: pd.DataFrame,
                             features: list[str]) -> tuple[pd.DataFrame, ColumnTransformer]:
    """
    Fit the clustering preprocessor and return the transformed matrix.

    Clustering is unsupervised and uses no target, so fitting on all records is
    correct here (there is no test set to leak into).
    """
    preprocessor = build_clustering_preprocessor(features)
    matrix = preprocessor.fit_transform(df[features])
    transformed = pd.DataFrame(matrix, columns=preprocessor.get_feature_names_out(),
                               index=df.index)
    return transformed, preprocessor


def describe_encoding(features: list[str]) -> str:
    """Human-readable description of how each feature group is encoded."""
    groups = split_feature_types(features)
    return (
        f"  Numeric / ordered integer scales ({len(groups['numeric'])}): "
        f"{', '.join(groups['numeric'])}\n"
        f"  Ordinal text ({len(groups['ordinal_text'])}): "
        f"{', '.join(f'{f} {ORDINAL_TEXT_FEATURES[f]}' for f in groups['ordinal_text'])}\n"
        f"  Binary one-hot ({len(groups['binary'])}): {', '.join(groups['binary'])}\n"
        f"  Nominal one-hot ({len(groups['nominal'])}): {', '.join(groups['nominal'])}\n"
    )
