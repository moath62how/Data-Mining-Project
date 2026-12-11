"""
Data Reduction
==============
Two complementary techniques:

1. Feature selection (supervised, computed on the TRAINING set only)
   * Near-constant features: one value covers >= 95% of training records.
   * Redundancy: pairs of numeric/ordinal features with |Spearman rho| >= 0.90.
   * Relevance: mutual information between each feature and Pass/Fail.
   A feature is removed only if it is near-constant, or if it is the less
   relevant member of a redundant pair. Low-relevance features are reported
   but kept, because a decision tree ignores them by itself and mutual
   information on ~800 records is a noisy estimate.

2. Principal Component Analysis (unsupervised)
   * Applied to the standardised clustering feature matrix.
   * Reports explained and cumulative variance and the 2-D projection.
   * When PCA is used with classification it is placed in a Pipeline and
     fitted on the training data only.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.pipeline import Pipeline

from config import (BINARY_FEATURES, COURSE_COLUMN, NOMINAL_FEATURES,
                    ORDINAL_TEXT_FEATURES, RANDOM_STATE)

NEAR_CONSTANT_SHARE = 0.95
REDUNDANCY_THRESHOLD = 0.90


def analyze_feature_selection(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """
    Analyse relevance and redundancy on training data and choose the features.

    Only the training split is used, so no test-set information influences
    which features the models receive.
    """
    features = list(X_train.columns)
    categorical = set(BINARY_FEATURES + NOMINAL_FEATURES
                      + list(ORDINAL_TEXT_FEATURES) + [COURSE_COLUMN])

    # Fill gaps with training-set statistics (median / most frequent value), then
    # integer-code categoricals so mutual information can be computed per column.
    encoded = X_train.copy()
    for column in features:
        if column in categorical:
            mode = encoded[column].mode(dropna=True)
            filled = encoded[column].fillna(mode.iloc[0] if len(mode) else "missing")
            encoded[column] = filled.astype("category").cat.codes
        else:
            encoded[column] = encoded[column].fillna(encoded[column].median())

    # All columns are discrete (categories, integer scales, integer counts).
    mutual_info = pd.Series(
        mutual_info_classif(encoded, y_train, discrete_features=True,
                            random_state=RANDOM_STATE),
        index=features, name="mutual_information").sort_values(ascending=False)

    # Near-constant features
    majority_share = X_train.apply(
        lambda col: col.value_counts(normalize=True, dropna=True).iloc[0])
    near_constant = majority_share[majority_share >= NEAR_CONSTANT_SHARE]

    # Redundant pairs among numeric / ordered columns
    numeric_cols = [c for c in features if c not in categorical]
    correlation = X_train[numeric_cols].corr(method="spearman")
    redundant_pairs = []
    for i, first in enumerate(numeric_cols):
        for second in numeric_cols[i + 1:]:
            rho = correlation.loc[first, second]
            if abs(rho) >= REDUNDANCY_THRESHOLD:
                redundant_pairs.append((first, second, float(rho)))

    dropped = {}
    for column in near_constant.index:
        dropped[column] = (f"near-constant: majority value covers "
                           f"{near_constant[column]:.1%} of training records")
    for first, second, rho in redundant_pairs:
        weaker = first if mutual_info[first] < mutual_info[second] else second
        stronger = second if weaker == first else first
        dropped.setdefault(weaker, f"redundant with {stronger} (rho = {rho:.2f}) "
                                   "and less informative")

    selected = [f for f in features if f not in dropped]
    low_relevance = mutual_info[mutual_info < 0.002].index.tolist()

    # Moderately correlated pairs are reported for transparency.
    notable_pairs = []
    for i, first in enumerate(numeric_cols):
        for second in numeric_cols[i + 1:]:
            rho = correlation.loc[first, second]
            if 0.5 <= abs(rho) < REDUNDANCY_THRESHOLD:
                notable_pairs.append((first, second, float(rho)))

    return {
        "mutual_information": mutual_info,
        "majority_share": majority_share.sort_values(ascending=False),
        "redundant_pairs": redundant_pairs,
        "notable_pairs": sorted(notable_pairs, key=lambda p: -abs(p[2])),
        "dropped": dropped,
        "selected_features": selected,
        "low_relevance": low_relevance,
        "n_train": len(X_train),
    }


def run_pca(scaled_matrix: pd.DataFrame) -> dict:
    """Run PCA on an already standardised matrix and summarise the variance."""
    pca = PCA(random_state=RANDOM_STATE)
    components = pca.fit_transform(scaled_matrix)
    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)

    def components_for(threshold: float) -> int:
        return int(np.searchsorted(cumulative, threshold) + 1)

    loadings = pd.DataFrame(pca.components_[:2].T, index=scaled_matrix.columns,
                            columns=["PC1", "PC2"])
    return {
        "model": pca,
        "explained": explained,
        "cumulative": cumulative,
        "coordinates_2d": pd.DataFrame(components[:, :2], columns=["PC1", "PC2"],
                                       index=scaled_matrix.index),
        "components_for": {t: components_for(t) for t in (0.80, 0.90, 0.95)},
        "top_loadings": {
            pc: loadings[pc].abs().sort_values(ascending=False).head(5).index.tolist()
            for pc in ("PC1", "PC2")},
        "n_features": scaled_matrix.shape[1],
    }


def pca_on_training_only(preprocessor, X_train: pd.DataFrame,
                         X_test: pd.DataFrame, variance: float = 0.95) -> dict:
    """
    Show the leakage-free way to use PCA for classification:
    preprocessing + PCA are fitted on the training split, then only applied
    (transform) to the test split.
    """
    pipeline = Pipeline([("preprocess", preprocessor),
                         ("pca", PCA(n_components=variance,
                                     random_state=RANDOM_STATE))])
    train_projected = pipeline.fit_transform(X_train)
    test_projected = pipeline.transform(X_test)
    return {
        "n_components": pipeline.named_steps["pca"].n_components_,
        "variance_retained": float(
            pipeline.named_steps["pca"].explained_variance_ratio_.sum()),
        "train_shape": train_projected.shape,
        "test_shape": test_projected.shape,
    }
