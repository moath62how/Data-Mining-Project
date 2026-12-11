"""
Student Performance Analysis Using Data Mining
==============================================
Entry point. Runs the complete workflow:

    python main.py                # original UCI data -> outputs/
    python main.py --data noisy   # demo data with injected noise -> outputs_noisy/

Steps: load -> inspect -> clean -> integrate -> transform -> reduce ->
discretize -> analyse -> K-Means -> Hierarchical -> Decision Tree ->
Naive Bayes -> evaluate -> compare -> select optimal algorithms ->
visualise -> export -> summary.
"""

import argparse
import sys
import time
import traceback

import pandas as pd

import config
from algorithms import decision_tree, hierarchical, kmeans, naive_bayes
from algorithms.data_split import group_stratified_split
from analysis.data_analysis import analyze, build_analysis_report
from evaluation.classification_metrics import (compute_classification_metrics,
                                               mcnemar_exact_test)
from evaluation.clustering_metrics import describe_profiles, profile_clusters
from evaluation.comparison import (build_classification_report,
                                   build_clustering_report,
                                   build_optimal_algorithm_report,
                                   classification_verdict_text,
                                   clustering_verdict_text, compare_classification,
                                   compare_clustering)
from preprocessing.data_cleaning import (build_cleaning_report, clean_dataset,
                                         compare_with_injection_log, inspect_dataset)
from preprocessing.data_discretization import discretize_features
from preprocessing.data_integration import (assign_student_groups,
                                            integrate_datasets, load_raw_datasets)
from preprocessing.data_reduction import (analyze_feature_selection,
                                          pca_on_training_only, run_pca)
from preprocessing.data_transformation import (build_classification_preprocessor,
                                               transform_for_clustering)
from utils.io_utils import (ensure_output_dirs, print_info, print_step,
                            save_dataframe, write_report)
from utils.report_builders import build_final_summary, build_preprocessing_report
from visualization import plots


def run_classification_scenario(key: str, scenario: dict, data: pd.DataFrame,
                                y: pd.Series, groups: pd.Series, split: dict) -> dict:
    """Feature selection, training and evaluation of both classifiers."""
    train_idx, test_idx = split["train_idx"], split["test_idx"]
    candidate_features = scenario["features"]
    X_train = data.iloc[train_idx][candidate_features]
    X_test = data.iloc[test_idx][candidate_features]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    # Data reduction: feature selection on the TRAINING split only
    selection = analyze_feature_selection(X_train, y_train)
    features = selection["selected_features"]
    print_info(f"[{key}] feature selection on {len(X_train)} training records: "
               f"{len(features)}/{len(candidate_features)} features kept"
               + (f", removed {list(selection['dropped'])}" if selection["dropped"] else ""))
    return {"key": key, "title": scenario["title"], "selection": selection,
            "features": features, "dropped_features": selection["dropped"],
            "X_train": X_train[features], "X_test": X_test[features],
            "y_train": y_train, "y_test": y_test, "groups_train": groups_train}


def main() -> int:
    start = time.time()
    ensure_output_dirs()
    print(f"Data variant: {config.ACTIVE_VARIANT} | inputs: "
          f"{config.MATH_FILE.parent.relative_to(config.PROJECT_ROOT)}/ | outputs: "
          f"{config.OUTPUT_DIR.relative_to(config.PROJECT_ROOT)}/")
    plots.setup_style()
    chart_paths = []

    # ------------------------------------------------------------------ 1
    print_step(1, "Load both datasets")
    math_raw, portuguese_raw = load_raw_datasets()
    print_info(f"student-mat.csv: {math_raw.shape}, student-por.csv: {portuguese_raw.shape}")

    # ------------------------------------------------------------------ 2
    print_step(2, "Inspect original data")
    inspections = [inspect_dataset(math_raw, "Math"),
                   inspect_dataset(portuguese_raw, "Portuguese")]
    for info in inspections:
        print_info(f"{info['name']}: {info['shape']}, missing={info['total_missing']}, "
                   f"duplicates={info['duplicate_rows']}, numeric cols="
                   f"{info['n_numeric_columns']}, text cols={info['n_text_columns']}")

    # ------------------------------------------------------------------ 3
    print_step(3, "Data Cleaning")
    math_clean, math_log = clean_dataset(math_raw, "Math")
    portuguese_clean, portuguese_log = clean_dataset(portuguese_raw, "Portuguese")
    for log in (math_log, portuguese_log):
        print_info(f"{log['name']}: {log['rows_before']} -> {log['rows_after']} rows; "
                   f"G3=0 records kept: {log['anomalies']['g3_zero_count']}")
    save_dataframe(math_clean, "math_cleaned.csv")
    save_dataframe(portuguese_clean, "portuguese_cleaned.csv")
    for log in (math_log, portuguese_log):
        print_info(f"{log['name']}: formatting fixes {sum(log['formatting_fixed'].values())}, "
                   f"duplicates removed {log['duplicates_removed']}, non-numeric "
                   f"{sum(log['non_numeric'].values())}, invalid categories "
                   f"{sum(v['cells'] for v in log['invalid_categories'].values())}, "
                   f"out-of-range {sum(v['cells'] for v in log['out_of_range'].values())}, "
                   f"missing cells after checks {int(log['missing_per_column'].sum())}")
    injection_log = config.MATH_FILE.parent / "injection_log.csv"
    verification = ""
    if config.ACTIVE_VARIANT == "noisy" and injection_log.exists():
        verification = compare_with_injection_log([math_log, portuguese_log], injection_log)
        print(verification.rstrip())
    write_report("data_cleaning_report.txt",
                 build_cleaning_report(inspections, [math_log, portuguese_log], verification))
    records_removed = sum(l["rows_before"] - l["rows_after"]
                          for l in (math_log, portuguese_log))

    # ------------------------------------------------------------------ 4
    print_step(4, "Data Integration")
    integrated, integration_info = integrate_datasets(math_clean, portuguese_clean)
    print_info(f"Integrated shape: {integrated.shape}; records per course: "
               f"{integration_info['rows_per_course']}")
    print_info(f"Students in both courses: {integration_info['cross_course_students']} "
               "(kept as separate subject records)")
    save_dataframe(integrated, "integrated_data.csv")

    # ------------------------------------------------------------------ 5
    print_step(5, "Data Transformation")
    X_cluster, cluster_preprocessor = transform_for_clustering(
        integrated, config.CLUSTERING_FEATURES)
    print_info(f"Clustering matrix: {X_cluster.shape[0]} records x "
               f"{X_cluster.shape[1]} encoded features (grades/target/course excluded)")
    save_dataframe(X_cluster, "transformed_clustering_features.csv")
    print_info("Classification pipelines are built per model and fitted on training data only")

    # ------------------------------------------------------------------ 6
    print_step(6, "Data Reduction (PCA; feature selection runs on the training split)")
    pca = run_pca(X_cluster)
    print_info(f"PC1+PC2 explain {pca['cumulative'][1]:.1%}; components for 90%: "
               f"{pca['components_for'][0.90]}")

    # ------------------------------------------------------------------ 7
    print_step(7, "Data Discretization")
    data, discretization = discretize_features(integrated)
    for column, info in discretization.items():
        print_info(f"{column}: {info['method']}; counts {info['counts']}")
    save_dataframe(data, "discretized_data.csv")
    pca_export = pca["coordinates_2d"].assign(course=data["course"].values,
                                              performance=data["performance"].values)
    save_dataframe(pca_export, "pca_components.csv")

    # ------------------------------------------------------------------ 8
    print_step(8, "Data Analysis")
    analysis = analyze(data)
    print_info(f"Fail rate: {analysis['fail_rate']:.1%}; strongest G3 correlates: "
               f"{list(analysis['correlation_with_g3'].head(3).index)}")
    write_report("data_analysis_report.txt", build_analysis_report(analysis, integration_info))

    # ------------------------------------------------------------------ 9
    print_step(9, "K-Means clustering")
    km = kmeans.run_kmeans(X_cluster)
    print_info(f"Elbow K = {km['elbow_k']}, selected K (best silhouette) = "
               f"{km['selected_k']}, silhouette = {km['metrics']['silhouette']:.4f}")

    # ------------------------------------------------------------------ 10
    print_step(10, "Hierarchical clustering (Ward)")
    hc = hierarchical.run_hierarchical(X_cluster)
    print_info(f"Selected K (best silhouette) = {hc['selected_k']}, silhouette = "
               f"{hc['metrics']['silhouette']:.4f}")

    # ------------------------------------------------------------------ 11
    print_step(11, "Decision Tree classification (Gini and Entropy)")
    # Only records with a known target can be used for classification.
    labeled = data[data[config.TARGET_CLASS].notna()].reset_index(drop=True)
    excluded_unlabeled = len(data) - len(labeled)
    if excluded_unlabeled:
        print_info(f"{excluded_unlabeled} records with missing G3 excluded from "
                   "classification (target cannot be imputed)")
    y = labeled[config.TARGET_CLASS]
    groups = assign_student_groups(labeled)
    split = group_stratified_split(y, groups)
    split["excluded_unlabeled"] = excluded_unlabeled
    print_info(f"Grouped stratified split: train {split['train_size']}, test "
               f"{split['test_size']} ({split['test_share']:.1%}); Fail share train "
               f"{split['train_distribution']['Fail']:.1%} / test "
               f"{split['test_distribution']['Fail']:.1%}; shared students: "
               f"{split['groups_shared']}")
    scenarios = {key: run_classification_scenario(key, sc, labeled, y, groups, split)
                 for key, sc in config.CLASSIFICATION_SCENARIOS.items()}
    for key, s in scenarios.items():
        s["decision_tree"] = decision_tree.train_decision_tree(
            s["X_train"], s["y_train"], s["groups_train"], s["features"])
        dt = s["decision_tree"]
        for criterion, info in dt["per_criterion"].items():
            print_info(f"[{key}] {criterion}: CV macro F1 {info['cv']['f1_macro'][0]:.4f}, "
                       f"params {info['best_params']}")
        print_info(f"[{key}] selected criterion: {dt['selected_criterion']}")

    # ------------------------------------------------------------------ 12
    print_step(12, "Naive Bayes classification")
    for key, s in scenarios.items():
        s["naive_bayes"] = naive_bayes.train_naive_bayes(
            s["X_train"], s["y_train"], s["groups_train"], s["features"])
        print_info(f"[{key}] CV macro F1 {s['naive_bayes']['cv']['f1_macro'][0]:.4f}, "
                   f"params {s['naive_bayes']['best_params']}")

    # ------------------------------------------------------------------ 13
    print_step(13, "Evaluate all algorithms")
    km_profiles = profile_clusters(data, X_cluster, km["labels"])
    hc_profiles = profile_clusters(data, X_cluster, hc["labels"])
    for name, r in (("K-Means", km), ("Hierarchical", hc)):
        m = r["metrics"]
        print_info(f"{name}: silhouette {m['silhouette']:.4f}, DB "
                   f"{m['davies_bouldin']:.4f}, CH {m['calinski_harabasz']:.2f}, "
                   f"sizes {m['cluster_sizes']}")
    test_courses = labeled["course"].iloc[split["test_idx"]]
    for key, s in scenarios.items():
        dt = s["decision_tree"]
        criterion_rows = {}
        for criterion, info in dt["per_criterion"].items():
            evaluation = compute_classification_metrics(
                s["y_test"], info["pipeline"].predict(s["X_test"]), test_courses)
            info["evaluation"] = evaluation
            criterion_rows[criterion] = {**{m: evaluation["scores"][m] for m in
                                            ("accuracy", "macro_f1", "fail_recall",
                                             "fail_f1")},
                                         "cv_macro_f1": info["cv"]["f1_macro"][0]}
        s["criterion_table"] = pd.DataFrame(criterion_rows).T
        s["dt_pred"] = dt["pipeline"].predict(s["X_test"])
        s["nb_pred"] = s["naive_bayes"]["pipeline"].predict(s["X_test"])
        s["dt_eval"] = dt["per_criterion"][dt["selected_criterion"]]["evaluation"]
        s["nb_eval"] = compute_classification_metrics(s["y_test"], s["nb_pred"],
                                                      test_courses)
        s["importance"] = decision_tree.feature_importance(dt["pipeline"])
        s["tree_summary"] = decision_tree.tree_summary(dt["pipeline"])
        s["pca_check"] = pca_on_training_only(
            build_classification_preprocessor(s["features"], scale=True),
            s["X_train"], s["X_test"])
        for model, ev in (("Decision Tree", s["dt_eval"]), ("Naive Bayes", s["nb_eval"])):
            sc = ev["scores"]
            print_info(f"[{key}] {model}: accuracy {sc['accuracy']:.4f}, Fail recall "
                       f"{sc['fail_recall']:.4f}, macro F1 {sc['macro_f1']:.4f}")

    # ------------------------------------------------------------------ 14
    print_step(14, "Compare clustering results")
    cluster_cmp = compare_clustering(km, hc)
    print(clustering_verdict_text(cluster_cmp))

    # ------------------------------------------------------------------ 15
    print_step(15, "Compare classification results")
    for key, s in scenarios.items():
        s["comparison"] = compare_classification(
            s["dt_eval"], s["nb_eval"], s["decision_tree"]["per_criterion"][
                s["decision_tree"]["selected_criterion"]]["cv"],
            s["naive_bayes"]["cv"], mcnemar_exact_test(s["y_test"], s["dt_pred"],
                                                       s["nb_pred"]))
        print(f"   [{key}]")
        print(classification_verdict_text(s["comparison"]))

    # ------------------------------------------------------------------ 16
    print_step(16, "Determine optimal algorithms")
    optimal_text = build_optimal_algorithm_report(cluster_cmp, km, hc, scenarios)
    print_info(f"Clustering: {cluster_cmp['winner'] or 'inconclusive'}")
    primary = scenarios[config.PRIMARY_SCENARIO]["comparison"]
    print_info(f"Classification (primary): "
               f"{primary['winner'] if primary['status'] == 'winner' else primary['status']}")

    # ------------------------------------------------------------------ 17
    print_step(17, "Generate visualizations")
    missing = pd.DataFrame({log["name"]: log["missing_per_column"]
                            for log in (math_log, portuguese_log)})
    distribution_cols = config.NUMERIC_FEATURES + config.ORDINAL_NUMERIC_FEATURES
    corr_cols = distribution_cols + config.GRADE_COLUMNS
    chart_paths += [
        plots.plot_missing_values(missing),
        plots.plot_outliers_before_after(
            pd.concat([math_raw, portuguese_raw], ignore_index=True),
            pd.concat([math_clean, portuguese_clean], ignore_index=True),
            ["age", "absences", "G1", "G2", "G3", "health", "studytime"]),
        plots.plot_feature_distributions(data, distribution_cols),
        plots.plot_correlation_heatmap(data, corr_cols),
        plots.plot_grade_distributions(data),
        plots.plot_pass_fail_distribution(data),
        plots.plot_pca_explained_variance(pca["explained"]),
        plots.plot_pca_cumulative_variance(pca["cumulative"], pca["components_for"]),
        plots.plot_pca_2d(pca["coordinates_2d"], data["performance"], pca["explained"]),
        plots.plot_elbow(km["search"], km["elbow_k"], km["selected_k"]),
        plots.plot_silhouette_scores(km["search"], hc["search"]),
        plots.plot_clusters_2d(
            pca["coordinates_2d"], km["labels"],
            f"K-Means clusters (K = {km['selected_k']}) on the first two PCA components",
            "11_kmeans_clusters.png",
            pca["model"].transform(pd.DataFrame(km["model"].cluster_centers_,
                                                columns=X_cluster.columns))[:, :2]),
        plots.plot_dendrogram(hc["linkage"], hc["selected_k"], hc["dendrogram_records"]),
        plots.plot_clusters_2d(
            pca["coordinates_2d"], hc["labels"],
            f"Hierarchical (Ward) clusters (K = {hc['selected_k']}) on the first two "
            "PCA components", "13_hierarchical_clusters.png"),
        plots.plot_clustering_metrics_by_k(cluster_cmp["search"]),
        plots.plot_clustering_comparison(cluster_cmp["selected"]),
    ]
    for key, s in scenarios.items():
        title = s["title"]
        chart_paths += [
            plots.plot_decision_tree(s["decision_tree"]["pipeline"], key, title),
            plots.plot_confusion_matrices(
                {f"Decision Tree ({s['decision_tree']['selected_criterion']})":
                     s["dt_eval"]["confusion_matrix"],
                 "Naive Bayes (Gaussian)": s["nb_eval"]["confusion_matrix"]}, key, title),
            plots.plot_classification_metrics(s["comparison"]["scores"], key, title),
            plots.plot_criterion_comparison(s["criterion_table"], key, title),
            plots.plot_feature_importance(s["importance"], key, title),
            plots.plot_mutual_information(s["selection"]["mutual_information"], key, title),
        ]
    print_info(f"{len(chart_paths)} charts saved to "
               f"{config.CHARTS_DIR.relative_to(config.PROJECT_ROOT)}/")

    # ------------------------------------------------------------------ 18
    print_step(18, "Export datasets and reports")
    save_dataframe(data.assign(cluster=km["labels"]), "kmeans_cluster_assignments.csv")
    save_dataframe(data.assign(cluster=hc["labels"]),
                   "hierarchical_cluster_assignments.csv")
    save_dataframe(cluster_cmp["search"], "clustering_k_search.csv")
    split_frame = pd.DataFrame({"row": range(len(labeled)), "student_group": groups.values,
                                "course": labeled["course"].values,
                                "performance": y.values, "split": "train"})
    split_frame.loc[split["test_idx"], "split"] = "test"
    save_dataframe(split_frame, "train_test_split.csv")
    for key, s in scenarios.items():
        predictions = labeled.iloc[split["test_idx"]][["course", "G3", "performance"]].assign(
            decision_tree=s["dt_pred"], naive_bayes=s["nb_pred"])
        save_dataframe(predictions, f"predictions_{key}.csv", index=True)
        save_dataframe(s["importance"].rename_axis("feature").reset_index(),
                       f"feature_importance_{key}.csv")
        save_dataframe(s["selection"]["mutual_information"].rename_axis("feature")
                       .reset_index(), f"feature_relevance_{key}.csv")
        save_dataframe(s["comparison"]["scores"].rename_axis("metric").reset_index(),
                       f"classification_metrics_{key}.csv")
        rules_path = config.REPORTS_DIR / f"decision_tree_rules_{key}.txt"
        rules_path.write_text(decision_tree.tree_rules(s["decision_tree"]["pipeline"]),
                              encoding="utf-8")
        print_info(f"Saved {rules_path.relative_to(config.PROJECT_ROOT)}")

    write_report("data_preprocessing_report.txt", build_preprocessing_report(
        integration_info, config.CLUSTERING_FEATURES, X_cluster.shape[1], pca,
        discretization, {k: s["selection"] for k, s in scenarios.items()}))
    write_report("clustering_comparison.txt", build_clustering_report(
        cluster_cmp, km, hc, describe_profiles(km_profiles), describe_profiles(hc_profiles),
        len(X_cluster), X_cluster.shape[1]))
    write_report("classification_comparison.txt",
                 build_classification_report(scenarios, split))
    write_report("optimal_algorithm_analysis.txt", optimal_text)

    # ------------------------------------------------------------------ 19
    print_step(19, "Final execution summary")
    summary = build_final_summary({
        "integration": integration_info, "records_removed": records_removed,
        "variant": config.ACTIVE_VARIANT, "excluded_unlabeled": excluded_unlabeled,
        "missing_after_cleaning": int(sum(log["missing_per_column"].sum()
                                          for log in (math_log, portuguese_log))),
        "fail_rate": analysis["fail_rate"], "pca": pca, "kmeans": km,
        "hierarchical": hc, "cluster_cmp": cluster_cmp, "scenarios": scenarios,
        "n_charts": len(list(config.CHARTS_DIR.glob("*.png"))),
        "n_data_files": len(list(config.PROCESSED_DIR.glob("*.csv"))),
        "runtime": time.time() - start,
    })
    write_report("final_project_summary.txt", summary)
    print(summary)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Student performance data mining")
    parser.add_argument("--data", choices=list(config.DATA_VARIANTS), default="original",
                        help="original: published UCI data (default); noisy: copy with "
                             "injected missing values and outliers "
                             "(create it with tools/inject_noise.py)")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        config.use_data_variant(parse_args().data)
        sys.exit(main())
    except FileNotFoundError as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
    except Exception:  # noqa: BLE001 - show full context for any unexpected failure
        print("\nERROR: the pipeline stopped unexpectedly:", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
