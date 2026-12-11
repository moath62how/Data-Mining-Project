"""
Visualisations (matplotlib + seaborn), saved as PNG in outputs/charts/.

Conventions used in every chart
-------------------------------
* One fixed categorical palette (config.PALETTE); Pass is always blue and Fail
  always orange, and colours follow the entity, never its rank.
* Magnitudes use a single-hue blue ramp; correlations use a blue <-> red
  diverging map with a neutral grey midpoint.
* Light, recessive grid; titles, axis labels and legends on every chart.
* No dual y-axes: metrics on different scales get separate panels.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.cluster.hierarchy import dendrogram  # noqa: E402
from sklearn.tree import plot_tree  # noqa: E402

import config  # noqa: E402
from config import CLASS_LABELS, PALETTE  # noqa: E402

SERIES = PALETTE["series"]
CLASS_COLORS = {"Pass": PALETTE["pass"], "Fail": PALETTE["fail"]}
MODEL_COLORS = {"Decision Tree": SERIES[0], "Naive Bayes": SERIES[1]}
ALGO_COLORS = {"K-Means": SERIES[0], "Hierarchical": SERIES[1]}
COURSE_COLORS = {"Math": SERIES[0], "Portuguese": SERIES[2]}
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<"]

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_red", ["#1757ac", "#6aabf1", PALETTE["neutral"], "#f08a8b", "#b8282a"])


def setup_style() -> None:
    """Apply one consistent, readable style to every figure."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.edgecolor": "#cccccc", "axes.labelcolor": PALETTE["text"],
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 11,
        "grid.color": PALETTE["grid"], "grid.linewidth": 0.8,
        "xtick.color": PALETTE["text_secondary"], "ytick.color": PALETTE["text_secondary"],
        "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    })


def _save(fig: plt.Figure, filename: str) -> Path:
    path = config.CHARTS_DIR / filename
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def _bar_labels(ax, fmt="{:.0f}", fontsize=9) -> None:
    """Value labels on top of bars, in the text colour."""
    for container in ax.containers:
        ax.bar_label(container, labels=[fmt.format(v) for v in container.datavalues],
                     padding=2, fontsize=fontsize, color=PALETTE["text"])


# --------------------------------------------------------------------------- #
# Data analysis
# --------------------------------------------------------------------------- #
def plot_missing_values(missing: pd.DataFrame) -> Path:
    """Missing values per column for each source dataset (grouped bars)."""
    fig, ax = plt.subplots(figsize=(13, 4.5))
    long = missing.reset_index(names="column").melt(
        id_vars="column", var_name="dataset", value_name="missing")
    sns.barplot(data=long, x="column", y="missing", hue="dataset", ax=ax,
                palette=[SERIES[0], SERIES[2]], saturation=1)
    total = int(missing.values.sum())
    ax.set_ylim(0, max(1, missing.values.max()) * 1.2)
    if total == 0:
        ax.text(0.5, 0.55, "No missing values in any column of either dataset",
                transform=ax.transAxes, ha="center", fontsize=12, color=PALETTE["text"])
    ax.set_title("Missing values per column after validity checks "
                 "(imputed inside the pipelines)")
    ax.set_xlabel("Column")
    ax.set_ylabel("Missing values (count)")
    ax.tick_params(axis="x", rotation=60)
    ax.legend(title="Dataset")
    return _save(fig, "01_missing_values.png")


def plot_feature_distributions(df: pd.DataFrame, columns: list[str]) -> Path:
    """Histogram small multiples for numeric and ordinal features."""
    n_cols = 4
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3 * n_rows))
    for ax, column in zip(axes.flat, columns):
        values = df[column]
        discrete = values.nunique() <= 25
        sns.histplot(values, ax=ax, discrete=discrete, color=SERIES[0],
                     edgecolor="white", linewidth=1, bins=None if discrete else 30)
        ax.set_title(column, fontsize=11)
        ax.set_xlabel("Value")
        ax.set_ylabel("Records")
    for ax in list(axes.flat)[len(columns):]:
        ax.set_visible(False)
    fig.suptitle("Feature distributions (integrated data, n = %d)" % len(df),
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "02_feature_distributions.png")


def plot_correlation_heatmap(df: pd.DataFrame, columns: list[str]) -> Path:
    """Pearson correlation between numeric features and grades."""
    corr = df[columns].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.grid(False)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, cmap=DIVERGING, vmin=-1, vmax=1, center=0,
                annot=True, fmt=".2f", annot_kws={"size": 8}, linewidths=0.5,
                linecolor="white", square=True, ax=ax,
                cbar_kws={"label": "Pearson correlation", "shrink": 0.8})
    ax.set_title("Correlation heatmap: numeric features and grades")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Feature")
    return _save(fig, "03_correlation_heatmap.png")


def plot_grade_distributions(df: pd.DataFrame) -> Path:
    """G1, G2 and G3 distributions per course, with the pass mark."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for ax, grade in zip(axes, ["G1", "G2", "G3"]):
        sns.histplot(data=df, x=grade, hue="course", discrete=True, multiple="dodge",
                     shrink=0.85, palette=COURSE_COLORS, ax=ax, edgecolor="white",
                     linewidth=0.5, alpha=1)
        line = ax.axvline(9.5, color=PALETTE["text_secondary"], linestyle="--",
                          linewidth=1.2)
        ax.set_title(f"{grade} distribution")
        ax.set_xlabel(f"{grade} (0-20)")
        ax.set_ylabel("Records")
        ax.set_xticks(range(0, 21, 2))
        handles = ax.get_legend().legend_handles + [line]
        labels = [t.get_text() for t in ax.get_legend().get_texts()] + ["Pass mark (10)"]
        ax.legend(handles, labels, title="Course", loc="upper left")
    fig.suptitle("Grade distributions by course", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "04_grade_distributions.png")


def plot_pass_fail_distribution(df: pd.DataFrame) -> Path:
    """Pass/Fail counts overall and per course, with percentages."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5),
                             gridspec_kw={"width_ratios": [1, 2]})
    overall = df["performance"].value_counts().reindex(CLASS_LABELS)
    bars = axes[0].bar(overall.index, overall.values,
                       color=[CLASS_COLORS[c] for c in overall.index], width=0.6)
    axes[0].bar_label(bars, labels=[f"{v} ({v / overall.sum():.1%})" for v in overall],
                      padding=2, fontsize=10)
    axes[0].set_title("Overall")
    axes[0].set_xlabel("Performance")
    axes[0].set_ylabel("Records")
    axes[0].set_ylim(0, overall.max() * 1.15)

    by_course = pd.crosstab(df["course"], df["performance"]).reindex(columns=CLASS_LABELS)
    x = np.arange(len(by_course))
    width = 0.38
    for i, label in enumerate(CLASS_LABELS):
        values = by_course[label].values
        bars = axes[1].bar(x + (i - 0.5) * width, values, width - 0.02,
                           color=CLASS_COLORS[label], label=label)
        shares = values / by_course.sum(axis=1).values
        axes[1].bar_label(bars, labels=[f"{v} ({s:.1%})" for v, s in zip(values, shares)],
                          padding=2, fontsize=10)
    axes[1].set_xticks(x, by_course.index)
    axes[1].set_title("By course")
    axes[1].set_xlabel("Course")
    axes[1].set_ylabel("Records")
    axes[1].set_ylim(0, by_course.values.max() * 1.15)
    axes[1].legend(title="Performance")
    fig.suptitle("Pass / Fail distribution (Fail: G3 < 10)", fontsize=14,
                 fontweight="bold")
    fig.tight_layout()
    return _save(fig, "05_pass_fail_distribution.png")


def plot_outliers_before_after(raw: pd.DataFrame, cleaned: pd.DataFrame,
                               columns: list[str]) -> Path:
    """Box plots of selected numeric columns before and after cleaning."""
    raw_numeric = raw[columns].apply(pd.to_numeric, errors="coerce")
    fig, axes = plt.subplots(1, len(columns), figsize=(2.3 * len(columns), 4.8))
    for ax, column in zip(axes, columns):
        data = [raw_numeric[column].dropna(), cleaned[column].dropna()]
        parts = ax.boxplot(data, tick_labels=["Before", "After"], widths=0.55,
                           patch_artist=True, flierprops={"marker": "o", "markersize": 4,
                                                          "markerfacecolor": SERIES[1],
                                                          "markeredgecolor": "white"})
        for patch, color in zip(parts["boxes"], [SERIES[1], SERIES[0]]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        for median in parts["medians"]:
            median.set_color(PALETTE["text"])
        ax.set_title(column, fontsize=11)
        ax.set_ylabel("Value")
    fig.suptitle("Outliers before and after cleaning (out-of-range values set to missing)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "01b_outliers_before_after.png")


# --------------------------------------------------------------------------- #
# Data reduction
# --------------------------------------------------------------------------- #
def plot_pca_explained_variance(explained: np.ndarray, top: int = 20) -> Path:
    """Explained variance ratio of the first principal components."""
    n = min(top, len(explained))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    bars = ax.bar(np.arange(1, n + 1), explained[:n] * 100, color=SERIES[0], width=0.7)
    ax.bar_label(bars, labels=[f"{v * 100:.1f}" for v in explained[:n]], padding=2,
                 fontsize=8)
    ax.set_title(f"PCA explained variance per component (first {n} of {len(explained)})")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_xticks(np.arange(1, n + 1))
    return _save(fig, "06_pca_explained_variance.png")


def plot_pca_cumulative_variance(cumulative: np.ndarray, thresholds: dict) -> Path:
    """Cumulative explained variance with 80/90/95% reference lines."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    k = np.arange(1, len(cumulative) + 1)
    ax.plot(k, cumulative * 100, color=SERIES[0], linewidth=2, marker="o", markersize=4,
            label="Cumulative explained variance")
    for (threshold, n_comp), color in zip(thresholds.items(), SERIES[1:4]):
        ax.axhline(threshold * 100, color=color, linestyle="--", linewidth=1.2,
                   label=f"{threshold:.0%} reached with {n_comp} components")
        ax.axvline(n_comp, color=color, linestyle=":", linewidth=1)
    ax.set_title("PCA cumulative explained variance")
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative explained variance (%)")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower right")
    return _save(fig, "07_pca_cumulative_variance.png")


def plot_pca_2d(coords: pd.DataFrame, performance: pd.Series,
                explained: np.ndarray) -> Path:
    """First two principal components coloured by Pass/Fail (for reference)."""
    fig, ax = plt.subplots(figsize=(9, 7))
    unknown = performance.isna().values
    if unknown.any():   # records whose G3 is missing (noisy data only)
        ax.scatter(coords.loc[unknown, "PC1"], coords.loc[unknown, "PC2"], s=28,
                   color="#9c9c9c", marker="s", edgecolor="white", linewidth=0.6,
                   label=f"Unknown G3 (n={unknown.sum()})")
    for label in ["Pass", "Fail"]:
        mask = performance.values == label
        ax.scatter(coords.loc[mask, "PC1"], coords.loc[mask, "PC2"], s=28,
                   color=CLASS_COLORS[label], edgecolor="white", linewidth=0.6,
                   alpha=0.85, label=f"{label} (n={mask.sum()})",
                   marker="o" if label == "Pass" else "^")
    ax.set_title("2-D PCA projection of the student-profile features")
    ax.set_xlabel(f"PC1 ({explained[0]:.1%} of variance)")
    ax.set_ylabel(f"PC2 ({explained[1]:.1%} of variance)")
    ax.legend(title="Performance (not used by PCA)")
    return _save(fig, "08_pca_2d_projection.png")


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #
def plot_elbow(search: pd.DataFrame, elbow_k: int, selected_k: int) -> Path:
    """K-Means inertia vs K with the detected elbow."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(search["k"], search["inertia"], color=SERIES[0], linewidth=2, marker="o",
            markersize=7, label="Inertia (within-cluster SS)")
    elbow_value = search.loc[search.k == elbow_k, "inertia"].iloc[0]
    ax.scatter([elbow_k], [elbow_value], s=180, facecolor="none", edgecolor=SERIES[1],
               linewidth=2, zorder=3, label=f"Elbow point (K = {elbow_k})")
    ax.axvline(selected_k, color=PALETTE["text_secondary"], linestyle="--", linewidth=1,
               label=f"Selected K by silhouette (K = {selected_k})")
    ax.set_title("K-Means Elbow Method")
    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Inertia")
    ax.set_xticks(search["k"])
    ax.legend()
    return _save(fig, "09_kmeans_elbow.png")


def plot_silhouette_scores(kmeans_search: pd.DataFrame,
                           hierarchical_search: pd.DataFrame) -> Path:
    """Silhouette score vs K for both algorithms."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, search in (("K-Means", kmeans_search), ("Hierarchical", hierarchical_search)):
        ax.plot(search["k"], search["silhouette"], color=ALGO_COLORS[name], linewidth=2,
                marker="o" if name == "K-Means" else "s", markersize=7, label=name)
        best = search.loc[search["silhouette"].idxmax()]
        ax.annotate(f"best K={int(best.k)}\n{best.silhouette:.3f}",
                    (best.k, best.silhouette), textcoords="offset points",
                    xytext=(8, 6), fontsize=9, color=PALETTE["text"])
    ax.set_title("Silhouette score by number of clusters")
    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Silhouette score (higher is better)")
    ax.set_xticks(kmeans_search["k"])
    ax.legend(title="Algorithm")
    return _save(fig, "10_silhouette_scores.png")


def plot_clusters_2d(coords: pd.DataFrame, labels: np.ndarray, title: str,
                     filename: str, centroids_2d: np.ndarray | None = None) -> Path:
    """Clusters on the first two principal components."""
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, cluster in enumerate(sorted(np.unique(labels))):
        mask = labels == cluster
        ax.scatter(coords.loc[mask, "PC1"], coords.loc[mask, "PC2"], s=28,
                   color=SERIES[i % len(SERIES)], marker=MARKERS[i % len(MARKERS)],
                   edgecolor="white", linewidth=0.6, alpha=0.85,
                   label=f"Cluster {cluster} (n={mask.sum()})")
    if centroids_2d is not None:
        ax.scatter(centroids_2d[:, 0], centroids_2d[:, 1], s=260, marker="X",
                   color=PALETTE["text"], edgecolor="white", linewidth=1.5,
                   label="Centroids")
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(title="Cluster")
    return _save(fig, filename)


def plot_dendrogram(linkage_matrix: np.ndarray, selected_k: int, n_records: int) -> Path:
    """Truncated Ward dendrogram with the cut that yields the selected K."""
    from scipy.cluster.hierarchy import set_link_color_palette
    set_link_color_palette(SERIES[:selected_k] if selected_k <= len(SERIES) else SERIES)
    fig, ax = plt.subplots(figsize=(13, 6))
    # Height that separates the last (k-1) merges: midpoint between merge distances
    heights = np.sort(linkage_matrix[:, 2])
    cut = (heights[-(selected_k - 1)] + heights[-selected_k]) / 2 if selected_k > 1 else None
    dendrogram(linkage_matrix, truncate_mode="lastp", p=30, show_leaf_counts=True,
               leaf_rotation=90, leaf_font_size=9, ax=ax,
               color_threshold=cut if cut else 0, above_threshold_color="#9c9c9c")
    if cut:
        ax.axhline(cut, color=SERIES[1], linestyle="--", linewidth=1.5,
                   label=f"Cut for K = {selected_k}")
        ax.legend(loc="upper right")
    ax.set_title(f"Hierarchical clustering dendrogram (Ward linkage, {n_records} records, "
                 "last 30 merges shown)")
    ax.set_xlabel("Cluster (number of records in brackets)")
    ax.set_ylabel("Ward merge distance")
    ax.grid(axis="x", visible=False)
    return _save(fig, "12_hierarchical_dendrogram.png")


def plot_clustering_metrics_by_k(search: pd.DataFrame) -> Path:
    """Three panels (one per metric) comparing both algorithms over K."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    panels = [("silhouette", "Silhouette (higher is better)"),
              ("davies_bouldin", "Davies-Bouldin (lower is better)"),
              ("calinski_harabasz", "Calinski-Harabasz (higher is better)")]
    for ax, (metric, title) in zip(axes, panels):
        for name in ("K-Means", "Hierarchical"):
            part = search[search.algorithm == name]
            ax.plot(part["k"], part[metric], color=ALGO_COLORS[name], linewidth=2,
                    marker="o" if name == "K-Means" else "s", markersize=6, label=name)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Number of clusters (K)")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_xticks(sorted(search.k.unique()))
        ax.legend(title="Algorithm")
    fig.suptitle("Clustering metrics by K: K-Means vs Hierarchical", fontsize=14,
                 fontweight="bold")
    fig.tight_layout()
    return _save(fig, "14_clustering_metrics_by_k.png")


def plot_clustering_comparison(selected: pd.DataFrame) -> Path:
    """Selected solutions side by side, one panel per metric (separate scales)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    panels = [("silhouette", "Silhouette\n(higher is better)", "{:.3f}"),
              ("davies_bouldin", "Davies-Bouldin\n(lower is better)", "{:.3f}"),
              ("calinski_harabasz", "Calinski-Harabasz\n(higher is better)", "{:.1f}")]
    names = list(selected.index)
    for ax, (metric, title, fmt) in zip(axes, panels):
        values = selected[metric].values
        bars = ax.bar([f"{n}\n(K={int(selected.loc[n, 'selected_k'])})" for n in names],
                      values, color=[ALGO_COLORS[n] for n in names], width=0.55)
        ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=2, fontsize=10)
        ax.set_ylim(0, values.max() * 1.18)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Score")
    fig.suptitle("Clustering comparison: selected solutions", fontsize=14,
                 fontweight="bold")
    fig.tight_layout()
    return _save(fig, "15_clustering_comparison.png")


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def plot_decision_tree(pipeline, scenario: str, title: str, max_depth: int = 3) -> Path:
    """Top levels of the fitted decision tree."""
    model = pipeline.named_steps["model"]
    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    fig, ax = plt.subplots(figsize=(20, 9))
    plot_tree(model, feature_names=names, class_names=list(model.classes_),
              filled=True, rounded=True, max_depth=max_depth, fontsize=9,
              impurity=True, proportion=False, ax=ax)
    ax.set_title(f"Decision Tree ({title}) - top {max_depth} levels of "
                 f"depth {model.get_depth()}", fontsize=14, fontweight="bold")
    return _save(fig, f"16_decision_tree_{scenario}.png")


def plot_confusion_matrices(matrices: dict, scenario: str, title: str) -> Path:
    """Confusion matrices of both models side by side (counts + row %)."""
    fig, axes = plt.subplots(1, len(matrices), figsize=(6 * len(matrices), 5))
    for ax, (name, matrix) in zip(np.atleast_1d(axes), matrices.items()):
        counts = matrix.values
        row_share = counts / counts.sum(axis=1, keepdims=True)
        annotations = np.array([[f"{c}\n({s:.1%} of row)" for c, s in zip(r_c, r_s)]
                                for r_c, r_s in zip(counts, row_share)])
        ax.grid(False)
        sns.heatmap(counts, annot=annotations, fmt="", cmap=SEQUENTIAL, cbar=False,
                    linewidths=2, linecolor="white", ax=ax, annot_kws={"size": 12},
                    xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS)
        ax.set_title(name)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
    fig.suptitle(f"Confusion matrices - {title}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save(fig, f"17_confusion_matrices_{scenario}.png")


def plot_classification_metrics(scores: pd.DataFrame, scenario: str, title: str) -> Path:
    """Grouped bars of the key metrics for both models."""
    metrics = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
               "macro_f1", "weighted_f1", "fail_precision", "fail_recall", "fail_f1"]
    data = scores.loc[metrics, ["Decision Tree", "Naive Bayes"]]
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(metrics))
    width = 0.38
    for i, model in enumerate(data.columns):
        bars = ax.bar(x + (i - 0.5) * width, data[model].values, width - 0.03,
                      color=MODEL_COLORS[model], label=model)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in data[model].values], padding=2,
                     fontsize=8)
    ax.set_xticks(x, [m.replace("_", "\n") for m in metrics])
    ax.set_ylim(0, 1.22)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_title(f"Classification metrics on the test set - {title}")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Score (0-1)")
    ax.legend(title="Model", loc="upper right", ncol=2)
    return _save(fig, f"18_classification_metrics_{scenario}.png")


def plot_criterion_comparison(table: pd.DataFrame, scenario: str, title: str) -> Path:
    """Gini vs Entropy test-set metrics."""
    metrics = ["accuracy", "macro_f1", "fail_recall", "fail_f1"]
    data = table.loc[:, metrics]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(metrics))
    width = 0.38
    for i, criterion in enumerate(data.index):
        bars = ax.bar(x + (i - 0.5) * width, data.loc[criterion].values, width - 0.03,
                      color=SERIES[i], label=criterion)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in data.loc[criterion].values],
                     padding=2, fontsize=9)
    ax.set_xticks(x, [m.replace("_", " ") for m in metrics])
    ax.set_ylim(0, 1.22)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_title(f"Decision Tree: Gini vs Entropy (test set) - {title}")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Score (0-1)")
    ax.legend(title="Criterion", loc="upper right", ncol=2)
    return _save(fig, f"19_gini_vs_entropy_{scenario}.png")


def plot_feature_importance(importance: pd.Series, scenario: str, title: str,
                            top: int = 15) -> Path:
    """Horizontal bars of the most important tree features."""
    data = importance[importance > 0].head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, max(3, 0.4 * len(data) + 1)))
    bars = ax.barh(data.index, data.values, color=SERIES[0], height=0.65)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in data.values], padding=3, fontsize=9)
    ax.set_xlim(0, data.max() * 1.15)
    ax.set_title(f"Decision Tree feature importance - {title}")
    ax.set_xlabel("Impurity-based importance")
    ax.set_ylabel("Feature")
    return _save(fig, f"20_feature_importance_{scenario}.png")


def plot_mutual_information(mutual_info: pd.Series, scenario: str, title: str) -> Path:
    """Feature relevance from the training-set feature-selection analysis."""
    data = mutual_info.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.28 * len(data) + 1)))
    ax.barh(data.index, data.values, color=SERIES[0], height=0.7)
    ax.set_title(f"Feature relevance: mutual information with Pass/Fail\n"
                 f"(training set only) - {title}")
    ax.set_xlabel("Mutual information (nats)")
    ax.set_ylabel("Feature")
    return _save(fig, f"21_feature_relevance_{scenario}.png")
