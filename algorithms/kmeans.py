"""
K-Means clustering
==================
Partitions students into K groups by minimising within-cluster squared
distance to the centroids.

* K is searched over a range (2..10).
* Elbow Method: inertia (within-cluster sum of squares) vs K. The elbow is
  located automatically as the point farthest from the straight line that
  joins the first and last points of the curve.
* Silhouette Score: computed for each K. The K with the highest silhouette is
  selected because it directly measures separation; the elbow is reported as
  supporting evidence.
* n_init=10 restarts and random_state=42 make the result reproducible.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from config import CLUSTER_RANGE, RANDOM_STATE
from evaluation.clustering_metrics import compute_clustering_metrics


def fit_kmeans(X: pd.DataFrame, n_clusters: int) -> KMeans:
    """Fit one reproducible K-Means model."""
    return KMeans(n_clusters=n_clusters, n_init=10,
                  random_state=RANDOM_STATE).fit(X)


def find_elbow(k_values: list[int], inertias: list[float]) -> int:
    """Locate the elbow as the point with maximum distance to the chord."""
    x = np.asarray(k_values, dtype=float)
    y = np.asarray(inertias, dtype=float)
    # Normalise both axes to [0, 1] so the distance is scale-independent.
    x_n = (x - x.min()) / (x.max() - x.min())
    y_n = (y - y.min()) / (y.max() - y.min())
    start, end = np.array([x_n[0], y_n[0]]), np.array([x_n[-1], y_n[-1]])
    line = (end - start) / np.linalg.norm(end - start)
    points = np.column_stack([x_n, y_n]) - start
    distances = np.abs(points[:, 0] * line[1] - points[:, 1] * line[0])
    return int(x[np.argmax(distances)])


def search_k(X: pd.DataFrame, k_range=CLUSTER_RANGE) -> pd.DataFrame:
    """Fit K-Means for every K and record inertia and the three metrics."""
    rows = []
    for k in k_range:
        model = fit_kmeans(X, k)
        metrics = compute_clustering_metrics(X, model.labels_)
        rows.append({"algorithm": "K-Means", "k": k, "inertia": model.inertia_,
                     "silhouette": metrics["silhouette"],
                     "davies_bouldin": metrics["davies_bouldin"],
                     "calinski_harabasz": metrics["calinski_harabasz"],
                     "min_cluster_share": metrics["min_cluster_share"]})
    return pd.DataFrame(rows)


def run_kmeans(X: pd.DataFrame) -> dict:
    """Search K, pick the best K by silhouette, and fit the final model."""
    search = search_k(X)
    elbow_k = find_elbow(search["k"].tolist(), search["inertia"].tolist())
    best_k = int(search.loc[search["silhouette"].idxmax(), "k"])
    model = fit_kmeans(X, best_k)
    return {
        "algorithm": "K-Means",
        "search": search,
        "elbow_k": elbow_k,
        "selected_k": best_k,
        "selection_rule": "highest silhouette score",
        "model": model,
        "labels": model.labels_,
        "metrics": compute_clustering_metrics(X, model.labels_),
    }
