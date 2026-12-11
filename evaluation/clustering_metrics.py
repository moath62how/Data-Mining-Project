"""
Clustering evaluation
=====================
Internal validity metrics (no ground truth needed):

* Silhouette Score (-1..1, higher is better): how much closer a point is to
  its own cluster than to the nearest other cluster.
* Davies-Bouldin Index (>= 0, lower is better): average similarity between
  each cluster and its most similar cluster.
* Calinski-Harabasz Score (>= 0, higher is better): ratio of between-cluster
  to within-cluster dispersion.

Also provides cluster profiling so the clusters can be explained in terms of
the original student attributes.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)

from config import COURSE_COLUMN, TARGET_CLASS, TARGET_GRADE

SMALL_CLUSTER_SHARE = 0.05   # clusters below 5% of records are hard to interpret


def compute_clustering_metrics(X: pd.DataFrame | np.ndarray, labels: np.ndarray) -> dict:
    """Compute the three internal metrics plus cluster-size statistics."""
    sizes = pd.Series(labels).value_counts().sort_index()
    return {
        "n_clusters": int(len(sizes)),
        "silhouette": float(silhouette_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
        "cluster_sizes": sizes.to_dict(),
        "min_cluster_share": float(sizes.min() / sizes.sum()),
        "max_cluster_share": float(sizes.max() / sizes.sum()),
    }


def standardized_differences(X: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """
    Standardised mean difference of every encoded feature per cluster:
    (cluster mean - overall mean) / overall std. Values are comparable across
    numeric and one-hot features, which makes them suitable for profiling.
    """
    overall_mean = X.mean()
    overall_std = X.std(ddof=0).replace(0, np.nan)
    cluster_means = X.groupby(labels).mean()
    return ((cluster_means - overall_mean) / overall_std).fillna(0.0)


def profile_clusters(original: pd.DataFrame, X: pd.DataFrame,
                     labels: np.ndarray, top_n: int = 5) -> list[dict]:
    """
    Describe each cluster with its size, its most distinctive features and,
    for interpretation only, the academic outcomes of its members (outcomes
    were NOT used to form the clusters).
    """
    differences = standardized_differences(X, labels)
    profiles = []
    for cluster in sorted(np.unique(labels)):
        members = original.loc[labels == cluster]
        diffs = differences.loc[cluster]
        top = diffs.reindex(diffs.abs().sort_values(ascending=False).index).head(top_n)
        profiles.append({
            "cluster": int(cluster),
            "size": len(members),
            "share": len(members) / len(original),
            "distinctive_features": [(name, float(value)) for name, value in top.items()],
            "mean_G3": float(members[TARGET_GRADE].mean()),
            "fail_rate": float((members[TARGET_CLASS].dropna() == "Fail").mean()),
            "math_share": float((members[COURSE_COLUMN] == "Math").mean()),
        })
    return profiles


def describe_profiles(profiles: list[dict]) -> str:
    """Turn cluster profiles into readable report text."""
    lines = []
    for p in profiles:
        traits = ", ".join(
            f"{'higher' if value > 0 else 'lower'} {name} ({value:+.2f} SD)"
            for name, value in p["distinctive_features"])
        lines.append(
            f"  Cluster {p['cluster']}: {p['size']} records ({p['share']:.1%})\n"
            f"    Distinctive features: {traits}\n"
            f"    Outcomes (post-hoc, not used for clustering): mean G3 = "
            f"{p['mean_G3']:.2f}, fail rate = {p['fail_rate']:.1%}, "
            f"Math records = {p['math_share']:.1%}")
    return "\n".join(lines)
