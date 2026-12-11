"""
Builders for the preprocessing report and the final project summary.
All numbers come from the results passed in at run time.
"""

import pandas as pd

import config
from config import PRIMARY_SCENARIO
from preprocessing.data_transformation import describe_encoding
from utils.io_utils import banner, df_to_text, section


def build_preprocessing_report(integration_info: dict, clustering_features: list[str],
                               encoded_columns: int, pca: dict,
                               discretization: dict, selections: dict) -> str:
    """Text of data_preprocessing_report.txt (integration to discretization)."""
    text = banner("DATA PREPROCESSING REPORT")

    text += section("1. Data integration")
    text += (f"  Math: {integration_info['math_shape']}, Portuguese: "
             f"{integration_info['portuguese_shape']}\n"
             f"  Integrated (vertical pd.concat + course column): "
             f"{integration_info['integrated_shape']}\n"
             f"  Records per course: {integration_info['rows_per_course']}\n"
             f"  Exact duplicate rows (with course): "
             f"{integration_info['exact_duplicates_including_course']}; "
             f"ignoring course: {integration_info['exact_duplicates_ignoring_course']}\n"
             f"  Students in both courses (UCI identity keys): "
             f"{integration_info['cross_course_students']} -> "
             f"{integration_info['records_from_cross_course_students']} records share "
             "identity keys with another record.\n"
             "  They are valid (different subject, different grades) and are all kept.\n")

    text += section("2. Data transformation")
    text += "  Clustering preprocessor (fitted on all records, unsupervised):\n"
    text += describe_encoding(clustering_features)
    text += (f"  -> {encoded_columns} encoded columns. Numeric/ordinal columns are\n"
             "     standardised (mean 0, std 1); one-hot columns stay 0/1.\n"
             "  Classification preprocessors live inside Pipelines and are fitted on\n"
             "  the training split only. Decision Tree: encoding without scaling.\n"
             "  Naive Bayes: encoding + StandardScaler. Unknown categories are ignored\n"
             "  (all-zero one-hot) and missing values are imputed (median / mode).\n")

    text += section("3. Data reduction - feature selection (training data only)")
    for scenario, sel in selections.items():
        text += f"\n  Scenario '{scenario}' ({sel['n_train']} training records):\n"
        text += "  Mutual information with Pass/Fail (top 10):\n"
        for name, value in sel["mutual_information"].head(10).items():
            text += f"    {name:<12} {value:.4f}\n"
        text += f"  Lowest relevance (MI < 0.002, kept): {sel['low_relevance'] or 'none'}\n"
        text += "  Redundant pairs (|Spearman rho| >= 0.90): " + (
            ", ".join(f"{a}-{b} ({r:.2f})" for a, b, r in sel["redundant_pairs"])
            or "none") + "\n"
        text += "  Strongly related pairs (0.50 <= |rho| < 0.90, kept): " + (
            ", ".join(f"{a}-{b} ({r:.2f})" for a, b, r in sel["notable_pairs"])
            or "none") + "\n"
        text += "  Near-constant check (majority value share, top 3): " + ", ".join(
            f"{k} {v:.1%}" for k, v in sel["majority_share"].head(3).items()) + "\n"
        if sel["dropped"]:
            text += "  Removed features:\n"
            for name, reason in sel["dropped"].items():
                text += f"    {name}: {reason}\n"
        else:
            text += "  Removed features: none (no feature met a removal rule)\n"
        text += f"  Features passed to both classifiers: {len(sel['selected_features'])}\n"

    text += section("4. Data reduction - PCA (clustering feature matrix)")
    text += (f"  Input: {pca['n_features']} standardised/encoded columns\n"
             f"  PC1 explains {pca['explained'][0]:.2%}, PC2 {pca['explained'][1]:.2%} "
             f"(together {pca['cumulative'][1]:.2%})\n")
    for threshold, n_components in pca["components_for"].items():
        text += f"  Components for {threshold:.0%} of variance: {n_components}\n"
    text += (f"  Strongest loadings PC1: {pca['top_loadings']['PC1']}\n"
             f"  Strongest loadings PC2: {pca['top_loadings']['PC2']}\n"
             "  Variance is spread over many components: no small set of directions\n"
             "  summarises the student profiles, so PCA is used for 2-D visualisation\n"
             "  and the clustering itself uses the full standardised feature space.\n")

    text += section("5. Data discretization")
    text += "  performance = Fail if G3 < 10 else Pass (target for classification)\n"
    for column, info in discretization.items():
        text += (f"\n  {column}: {info['method']}\n"
                 f"    edges: {info['edges']}\n"
                 f"    counts: {info['counts']}\n")
    text += ("\n  Purpose: bins make skewed or many-valued attributes easier to read and\n"
             "  to cross-tabulate with Pass/Fail (see data_analysis_report.txt). The\n"
             "  original numeric columns are preserved and are what the models use.\n")
    return text


def build_final_summary(context: dict) -> str:
    """Text of final_project_summary.txt."""
    c = context
    text = banner("FINAL PROJECT SUMMARY - STUDENT PERFORMANCE DATA MINING")
    text += section("Data")
    text += (f"  Data variant: {c['variant']}\n"
             f"  Math {c['integration']['math_shape']} + Portuguese "
             f"{c['integration']['portuguese_shape']} -> integrated "
             f"{c['integration']['integrated_shape']}\n"
             f"  Records removed by cleaning: {c['records_removed']} (exact duplicates)\n"
             f"  Missing cells after cleaning (imputed in pipelines): "
             f"{c['missing_after_cleaning']}\n"
             f"  Records excluded from classification (missing G3): "
             f"{c['excluded_unlabeled']}\n"
             f"  Fail rate: {c['fail_rate']:.1%} overall\n")

    text += section("Preprocessing")
    text += ("  Cleaning, integration, transformation (one-hot / ordinal / scaling in\n"
             "  pipelines), reduction (training-only feature selection + PCA) and\n"
             "  discretization (performance label, equal-width and equal-frequency bins).\n"
             f"  PCA: {c['pca']['components_for'][0.9]} components for 90% of variance.\n")

    km, hc, cc = c["kmeans"], c["hierarchical"], c["cluster_cmp"]
    text += section("Clustering")
    text += (f"  K-Means: K={km['selected_k']} (elbow K={km['elbow_k']}), silhouette "
             f"{km['metrics']['silhouette']:.4f}, DB {km['metrics']['davies_bouldin']:.4f}, "
             f"CH {km['metrics']['calinski_harabasz']:.2f}\n"
             f"  Hierarchical: K={hc['selected_k']}, silhouette "
             f"{hc['metrics']['silhouette']:.4f}, DB {hc['metrics']['davies_bouldin']:.4f}, "
             f"CH {hc['metrics']['calinski_harabasz']:.2f}\n"
             f"  Best: {cc['winner'] or 'inconclusive'}\n")

    text += section("Classification (test set)")
    rows = []
    for key, result in c["scenarios"].items():
        for model in ("Decision Tree", "Naive Bayes"):
            s = result["comparison"]["scores"][model]
            rows.append({"scenario": key, "model": model, "accuracy": s["accuracy"],
                         "fail_recall": s["fail_recall"], "fail_f1": s["fail_f1"],
                         "macro_f1": s["macro_f1"], "weighted_f1": s["weighted_f1"]})
    text += df_to_text(pd.DataFrame(rows), index=False) + "\n"
    for key, result in c["scenarios"].items():
        cmp = result["comparison"]
        verdict = cmp["winner"] if cmp["status"] == "winner" else cmp["status"]
        tag = "primary" if key == PRIMARY_SCENARIO else "supporting"
        text += f"  Best ({key}, {tag}): {verdict}\n"

    text += section("Outputs")
    out = config.OUTPUT_DIR.name
    text += (f"  Charts: {c['n_charts']} PNG files in {out}/charts/\n"
             f"  Processed data: {c['n_data_files']} CSV files in {out}/processed_data/\n"
             f"  Reports: {out}/reports/ (see optimal_algorithm_analysis.txt for the\n"
             "  full evidence and recommendation)\n"
             f"  Run time: {c['runtime']:.1f} seconds\n")
    return text
