"""
Hierarchical (agglomerative) clustering with Ward linkage
=========================================================
Starts with every student as its own cluster and repeatedly merges the two
clusters whose merge increases the total within-cluster variance the least
(Ward's criterion). Ward uses Euclidean distance, like K-Means, so both
algorithms optimise a comparable objective on the same scaled features.

* Cluster counts 2..10 are evaluated with the Silhouette Score; the count with
  the highest silhouette is selected (same rule as K-Means, for fairness).
* The dendrogram is built with scipy's ``linkage(method="ward")``.

Computational limits: agglomerative clustering needs O(n^2) memory and at
least O(n^2) time. With ~1,000 records this is fast. For larger data the
dendrogram is drawn from a random sample of MAX_DENDROGRAM_RECORDS records,
and the dendrogram is always truncated to the last merges so it stays legible.
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering

from config import CLUSTER_RANGE, RANDOM_STATE
from evaluation.clustering_metrics import compute_clustering_metrics

MAX_DENDROGRAM_RECORDS = 5000


def fit_hierarchical(X: pd.DataFrame, n_clusters: int) -> AgglomerativeClustering:
    """Fit Ward agglomerative clustering with a fixed number of clusters."""
    return AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit(X)


def search_k(X: pd.DataFrame, k_range=CLUSTER_RANGE) -> pd.DataFrame:
    """Evaluate every cluster count with the three internal metrics."""
    rows = []
    for k in k_range:
        labels = fit_hierarchical(X, k).labels_
        metrics = compute_clustering_metrics(X, labels)
        rows.append({"algorithm": "Hierarchical", "k": k,
                     "silhouette": metrics["silhouette"],
                     "davies_bouldin": metrics["davies_bouldin"],
                     "calinski_harabasz": metrics["calinski_harabasz"],
                     "min_cluster_share": metrics["min_cluster_share"]})
    return pd.DataFrame(rows)


def compute_linkage_matrix(X: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Ward linkage matrix for the dendrogram (sampled if data is very large)."""
    data = X
    if len(X) > MAX_DENDROGRAM_RECORDS:
        data = X.sample(MAX_DENDROGRAM_RECORDS, random_state=RANDOM_STATE)
    return linkage(np.asarray(data), method="ward"), len(data)


def run_hierarchical(X: pd.DataFrame) -> dict:
    """Search the cluster count, fit the final model and build the linkage."""
    search = search_k(X)
    best_k = int(search.loc[search["silhouette"].idxmax(), "k"])
    model = fit_hierarchical(X, best_k)
    linkage_matrix, n_dendrogram = compute_linkage_matrix(X)
    return {
        "algorithm": "Hierarchical",
        "search": search,
        "selected_k": best_k,
        "selection_rule": "highest silhouette score",
        "model": model,
        "labels": model.labels_,
        "metrics": compute_clustering_metrics(X, model.labels_),
        "linkage": linkage_matrix,
        "dendrogram_records": n_dendrogram,
    }
