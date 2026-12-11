"""
Model comparison and optimal-algorithm selection
================================================
Every decision below is computed from the experiment results passed in.
No score and no winner is hard-coded.

Clustering (K-Means vs Hierarchical)
------------------------------------
* Fair conditions: identical feature matrix, identical K values.
* Head-to-head at each K that either algorithm selected. For every metric
  (Silhouette up, Davies-Bouldin down, Calinski-Harabasz up) the better
  algorithm gets a vote; differences under 2% (relative) count as a tie.
* Winner: at least two thirds of the decisive votes. Otherwise inconclusive.
* Interpretability: a selected solution with a cluster under 5% of the
  records is flagged, because such a cluster is hard to act on.
* Clustering metrics are never compared with classification metrics.

Classification (Decision Tree vs Naive Bayes)
---------------------------------------------
Priority is detecting students at risk of failing:
1. If Fail-class recall differs by >= 0.05, the model with higher Fail recall
   wins, provided its macro F1 is at most 0.05 lower (otherwise the result
   is reported as a trade-off, not a win).
2. If Fail recall is comparable, macro F1 decides when it differs by >= 0.02.
3. Otherwise the result is inconclusive.
Confidence is graded with two extra pieces of evidence: the exact McNemar
test on the test set and agreement with the cross-validation results.
"""

import pandas as pd

from config import PRIMARY_SCENARIO
from utils.io_utils import banner, df_to_text, section

CLUSTER_METRICS = {
    "silhouette": ("Silhouette", "higher"),
    "davies_bouldin": ("Davies-Bouldin", "lower"),
    "calinski_harabasz": ("Calinski-Harabasz", "higher"),
}
TIE_TOLERANCE = 0.02          # relative difference treated as a tie
WIN_SHARE = 2 / 3
SMALL_CLUSTER_SHARE = 0.05
WEAK_SILHOUETTE = 0.25        # Kaufman & Rousseeuw: below this, weak structure

RECALL_MARGIN = 0.05
F1_MARGIN = 0.02
F1_TOLERANCE_FOR_RECALL_WIN = 0.05

CLASSIFICATION_METRICS = [
    "accuracy", "balanced_accuracy",
    "macro_precision", "macro_recall", "macro_f1",
    "weighted_precision", "weighted_recall", "weighted_f1",
    "fail_precision", "fail_recall", "fail_f1",
    "pass_precision", "pass_recall", "pass_f1",
]


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #
def _metric_winner(metric: str, value_a: float, value_b: float,
                   name_a: str, name_b: str) -> str:
    """Return the better algorithm for one metric, or 'tie'."""
    scale = max(abs(value_a), abs(value_b), 1e-12)
    if abs(value_a - value_b) / scale < TIE_TOLERANCE:
        return "tie"
    higher_is_better = CLUSTER_METRICS[metric][1] == "higher"
    a_better = value_a > value_b if higher_is_better else value_a < value_b
    return name_a if a_better else name_b


def compare_clustering(kmeans: dict, hierarchical: dict) -> dict:
    """Head-to-head comparison and evidence-based clustering verdict."""
    search = pd.concat([kmeans["search"], hierarchical["search"]], ignore_index=True)
    comparison_ks = sorted({kmeans["selected_k"], hierarchical["selected_k"]})

    rows, votes = [], {"K-Means": 0, "Hierarchical": 0, "tie": 0}
    for k in comparison_ks:
        km = search[(search.algorithm == "K-Means") & (search.k == k)].iloc[0]
        hc = search[(search.algorithm == "Hierarchical") & (search.k == k)].iloc[0]
        for metric, (label, direction) in CLUSTER_METRICS.items():
            winner = _metric_winner(metric, km[metric], hc[metric],
                                    "K-Means", "Hierarchical")
            votes[winner] += 1
            rows.append({"k": k, "metric": label, "better": direction,
                         "K-Means": km[metric], "Hierarchical": hc[metric],
                         "winner": winner})
    head_to_head = pd.DataFrame(rows)

    # Consistency over the whole K range: majority of the 3 metrics per K
    range_wins = {"K-Means": 0, "Hierarchical": 0, "tie": 0}
    for k in sorted(search.k.unique()):
        km = search[(search.algorithm == "K-Means") & (search.k == k)].iloc[0]
        hc = search[(search.algorithm == "Hierarchical") & (search.k == k)].iloc[0]
        per_metric = [_metric_winner(m, km[m], hc[m], "K-Means", "Hierarchical")
                      for m in CLUSTER_METRICS]
        km_votes, hc_votes = per_metric.count("K-Means"), per_metric.count("Hierarchical")
        range_wins["K-Means" if km_votes > hc_votes else
                   "Hierarchical" if hc_votes > km_votes else "tie"] += 1

    selected = pd.DataFrame([
        {"algorithm": r["algorithm"], "selected_k": r["selected_k"],
         "silhouette": r["metrics"]["silhouette"],
         "davies_bouldin": r["metrics"]["davies_bouldin"],
         "calinski_harabasz": r["metrics"]["calinski_harabasz"],
         "min_cluster_share": r["metrics"]["min_cluster_share"],
         "cluster_sizes": r["metrics"]["cluster_sizes"]}
        for r in (kmeans, hierarchical)]).set_index("algorithm")

    decisive = votes["K-Means"] + votes["Hierarchical"]
    leader = max(("K-Means", "Hierarchical"), key=lambda a: votes[a])
    winner = None
    if decisive and votes[leader] / decisive >= WIN_SHARE and \
            votes["K-Means"] != votes["Hierarchical"]:
        winner = leader

    small_cluster = {a: bool(selected.loc[a, "min_cluster_share"] < SMALL_CLUSTER_SHARE)
                     for a in selected.index}
    notes = []
    if winner and small_cluster[winner] and not small_cluster[_other(winner)]:
        notes.append(f"{winner} wins on the metrics, but its selected solution has a "
                     f"cluster with less than {SMALL_CLUSTER_SHARE:.0%} of the records, "
                     f"which limits interpretability; {_other(winner)} gives more "
                     "balanced clusters.")
    best_silhouette = search["silhouette"].max()
    if best_silhouette < WEAK_SILHOUETTE:
        notes.append(f"The best silhouette over all runs is {best_silhouette:.3f} "
                     f"(< {WEAK_SILHOUETTE}): the student profiles do not form strongly "
                     "separated groups. Clusters are useful for description, but "
                     "their boundaries are soft.")

    return {"search": search, "head_to_head": head_to_head, "votes": votes,
            "range_wins": range_wins, "selected": selected,
            "comparison_ks": comparison_ks, "winner": winner,
            "small_cluster": small_cluster, "notes": notes}


def _other(algorithm: str) -> str:
    return "Hierarchical" if algorithm == "K-Means" else "K-Means"


def build_clustering_report(comparison: dict, kmeans: dict, hierarchical: dict,
                            kmeans_profiles: str, hierarchical_profiles: str,
                            n_records: int, n_features: int) -> str:
    """Text of clustering_comparison.txt."""
    text = banner("CLUSTERING COMPARISON: K-MEANS vs HIERARCHICAL (WARD)")
    text += section("1. Evaluation conditions")
    text += (f"  Records: {n_records}; encoded features: {n_features} "
             "(identical matrix for both algorithms)\n"
             "  Excluded from clustering: G1, G2, G3, performance (academic outcomes)\n"
             "  and course (source-file label).\n"
             "  K searched: 2-10; K selected per algorithm by highest silhouette.\n")
    text += f"  K-Means elbow point (inertia curve): K = {kmeans['elbow_k']}\n"

    text += section("2. Metrics for every K")
    table = comparison["search"].pivot(index="k", columns="algorithm",
                                       values=list(CLUSTER_METRICS))
    table.columns = [f"{CLUSTER_METRICS[m][0][:10]}|{a[:4]}" for m, a in table.columns]
    text += df_to_text(table) + "\n"

    text += section("3. Selected solutions")
    text += df_to_text(comparison["selected"].drop(columns="cluster_sizes")) + "\n"
    for algorithm, row in comparison["selected"].iterrows():
        text += f"  {algorithm} cluster sizes: {row['cluster_sizes']}\n"

    text += section("4. Head-to-head at the same K (fair comparison)")
    text += df_to_text(comparison["head_to_head"], index=False) + "\n"
    v = comparison["votes"]
    text += (f"\n  Votes: K-Means {v['K-Means']}, Hierarchical {v['Hierarchical']}, "
             f"ties {v['tie']} (tie = relative difference < {TIE_TOLERANCE:.0%})\n")
    r = comparison["range_wins"]
    text += (f"  Over the full K range (majority of 3 metrics per K): K-Means "
             f"{r['K-Means']}, Hierarchical {r['Hierarchical']}, ties {r['tie']}\n")

    text += section("5. Cluster interpretation")
    text += f"K-Means (K = {kmeans['selected_k']}):\n{kmeans_profiles}\n\n"
    text += f"Hierarchical (K = {hierarchical['selected_k']}):\n{hierarchical_profiles}\n"

    text += section("6. Verdict")
    text += clustering_verdict_text(comparison) + "\n"
    return text


def clustering_verdict_text(comparison: dict) -> str:
    """Short evidence-based verdict paragraph."""
    v = comparison["votes"]
    if comparison["winner"]:
        text = (f"  Best clustering algorithm: {comparison['winner']} "
                f"({v[comparison['winner']]} of "
                f"{v['K-Means'] + v['Hierarchical']} decisive metric votes at "
                f"K = {comparison['comparison_ks']}).")
    else:
        text = ("  Result: INCONCLUSIVE. Neither algorithm wins at least two thirds "
                f"of the decisive metric votes (K-Means {v['K-Means']}, "
                f"Hierarchical {v['Hierarchical']}, ties {v['tie']}).")
    for note in comparison["notes"]:
        text += f"\n  Note: {note}"
    return text


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def compare_classification(dt_eval: dict, nb_eval: dict, dt_cv: dict,
                           nb_cv: dict, mcnemar: dict) -> dict:
    """Compare Decision Tree and Naive Bayes and decide with the priority rule."""
    names = ("Decision Tree", "Naive Bayes")
    scores = pd.DataFrame({names[0]: dt_eval["scores"], names[1]: nb_eval["scores"]}
                          ).loc[CLASSIFICATION_METRICS]
    scores["difference (DT - NB)"] = scores[names[0]] - scores[names[1]]

    dt, nb = dt_eval["scores"], nb_eval["scores"]
    recall_diff = dt["fail_recall"] - nb["fail_recall"]
    f1_diff = dt["macro_f1"] - nb["macro_f1"]

    winner, basis, status, decided_by = None, "", "inconclusive", None
    if abs(recall_diff) >= RECALL_MARGIN:
        leader = names[0] if recall_diff > 0 else names[1]
        leader_f1_gap = f1_diff if leader == names[0] else -f1_diff
        if leader_f1_gap >= -F1_TOLERANCE_FOR_RECALL_WIN:
            winner, status, decided_by = leader, "winner", "fail_recall"
            basis = (f"higher Fail-class recall (+{abs(recall_diff):.3f}) "
                     f"without a large loss in macro F1 ({leader_f1_gap:+.3f})")
        else:
            status = "trade-off"
            basis = (f"{leader} finds more failing students (+{abs(recall_diff):.3f} "
                     f"Fail recall) but has clearly lower macro F1 "
                     f"({leader_f1_gap:+.3f}), so neither dominates")
    elif abs(f1_diff) >= F1_MARGIN:
        winner, status, decided_by = (names[0] if f1_diff > 0 else names[1]), "winner", "f1_macro"
        basis = (f"Fail recall is comparable (difference {recall_diff:+.3f}); "
                 f"higher macro F1 ({abs(f1_diff):.3f} better)")
    else:
        basis = (f"Fail recall difference {recall_diff:+.3f} and macro F1 "
                 f"difference {f1_diff:+.3f} are both within the tolerance")

    # Supporting evidence for the confidence grade
    cv_f1_diff = dt_cv["f1_macro"][0] - nb_cv["f1_macro"][0]
    cv_recall_diff = dt_cv["fail_recall"][0] - nb_cv["fail_recall"][0]
    evidence = {"mcnemar_significant": mcnemar["p_value"] < 0.05}
    if winner:
        sign = 1 if winner == names[0] else -1
        cv_difference = cv_recall_diff if decided_by == "fail_recall" else cv_f1_diff
        evidence["cv_agrees"] = bool(sign * cv_difference > 0)
        points = int(evidence["mcnemar_significant"]) + int(evidence["cv_agrees"])
        confidence = {2: "strong", 1: "moderate", 0: "weak"}[points]
    else:
        evidence["cv_agrees"] = None
        confidence = "n/a"

    metric_wins = {
        n: int(sum((scores.loc[m, n] > scores.loc[m, names[1 - i]] + 1e-12)
                   for m in CLASSIFICATION_METRICS)) for i, n in enumerate(names)}

    return {"scores": scores, "winner": winner, "status": status, "basis": basis,
            "decided_by": decided_by,
            "confidence": confidence, "evidence": evidence, "mcnemar": mcnemar,
            "cv": {names[0]: dt_cv, names[1]: nb_cv},
            "cv_differences": {"f1_macro": cv_f1_diff, "fail_recall": cv_recall_diff},
            "metric_wins": metric_wins}


def classification_verdict_text(comparison: dict) -> str:
    """Short evidence-based verdict paragraph for one scenario."""
    m = comparison["mcnemar"]
    lines = []
    if comparison["status"] == "winner":
        lines.append(f"  Best classifier: {comparison['winner']} - {comparison['basis']}.")
        lines.append(f"  Confidence: {comparison['confidence']} "
                     f"(McNemar p = {m['p_value']:.4f}; cross-validation agrees: "
                     f"{comparison['evidence']['cv_agrees']}).")
    elif comparison["status"] == "trade-off":
        lines.append(f"  Result: TRADE-OFF - {comparison['basis']}.")
    else:
        lines.append(f"  Result: INCONCLUSIVE - {comparison['basis']}.")
    lines.append(f"  McNemar exact test: only DT correct = {m['only_a_correct']}, "
                 f"only NB correct = {m['only_b_correct']}, p = {m['p_value']:.4f} "
                 f"({'significant' if m['p_value'] < 0.05 else 'not significant'} "
                 "at 0.05).")
    w = comparison["metric_wins"]
    lines.append(f"  Metrics won (of {len(CLASSIFICATION_METRICS)}): Decision Tree "
                 f"{w['Decision Tree']}, Naive Bayes {w['Naive Bayes']}.")
    return "\n".join(lines)


def build_classification_report(scenario_results: dict, split_info: dict) -> str:
    """Text of classification_comparison.txt for all scenarios."""
    text = banner("CLASSIFICATION COMPARISON: DECISION TREE vs NAIVE BAYES")
    text += section("1. Evaluation design")
    text += (f"  Target: performance (Fail: G3 < 10, Pass: G3 >= 10)\n"
             f"  Split: grouped + stratified, train {split_info['train_size']} / "
             f"test {split_info['test_size']} records "
             f"(test share {split_info['test_share']:.1%}), random_state = 42.\n"
             f"  Records excluded because G3 is missing: "
             f"{split_info.get('excluded_unlabeled', 0)}\n"
             "  A student's Math and Portuguese records are always on the same side\n"
             f"  (students shared between train and test: {split_info['groups_shared']}).\n"
             "  Class distribution (Fail / Pass):\n")
    for part in ("overall", "train", "test"):
        dist = split_info[f"{part}_distribution"]
        text += f"    {part:<8} Fail {dist.get('Fail', 0):.1%}  Pass {dist.get('Pass', 0):.1%}\n"
    ratio = split_info["overall_distribution"]["Pass"] / split_info["overall_distribution"]["Fail"]
    text += (f"  Imbalance ratio Pass:Fail = {ratio:.2f}:1. Handled by stratification,\n"
             "  macro-F1 model selection, and class_weight / equal-prior candidates\n"
             "  chosen by cross-validation. No oversampling; the test set is untouched.\n"
             "  Hyper-parameters tuned with grouped stratified 5-fold CV on train only.\n")

    for number, (key, result) in enumerate(scenario_results.items(), start=2):
        cmp = result["comparison"]
        text += section(f"{number}. Scenario: {result['title']}")
        text += f"  Features ({len(result['features'])}): {', '.join(result['features'])}\n"
        if result["dropped_features"]:
            text += f"  Removed by feature selection: {result['dropped_features']}\n"

        dt = result["decision_tree"]
        text += "\n  Decision Tree - Gini vs Entropy (both tuned by CV):\n"
        text += "  " + df_to_text(result["criterion_table"]).replace("\n", "\n  ") + "\n"
        text += (f"  Selected criterion (by CV macro F1): {dt['selected_criterion']}; "
                 f"params {dt['per_criterion'][dt['selected_criterion']]['best_params']}; "
                 f"depth {result['tree_summary']['depth']}, "
                 f"leaves {result['tree_summary']['leaves']}\n")
        text += f"  Naive Bayes params: {result['naive_bayes']['best_params']}\n"

        text += "\n  Cross-validation on training set (mean +/- std):\n"
        for model, cv in cmp["cv"].items():
            text += (f"    {model:<14} macro F1 {cv['f1_macro'][0]:.4f} +/- "
                     f"{cv['f1_macro'][1]:.4f} | Fail recall {cv['fail_recall'][0]:.4f} "
                     f"+/- {cv['fail_recall'][1]:.4f} | accuracy {cv['accuracy'][0]:.4f}\n")

        text += "\n  Test-set metrics:\n"
        text += "  " + df_to_text(cmp["scores"]).replace("\n", "\n  ") + "\n"
        for model, evaluation in (("Decision Tree", result["dt_eval"]),
                                  ("Naive Bayes", result["nb_eval"])):
            text += f"\n  {model} confusion matrix:\n"
            text += "  " + evaluation["confusion_matrix"].to_string().replace("\n", "\n  ") + "\n"
            e = evaluation["errors"]
            text += (f"  Misclassifications: {e['missed_fail']} failing students "
                     f"predicted Pass (missed), {e['false_alarm']} passing students "
                     "predicted Fail (false alarms).\n")
            for course, info in e.get("by_course", {}).items():
                text += (f"    {course:<11} records {info['records']:>3}, accuracy "
                         f"{info['accuracy']:.3f}, missed fails {info['missed_fail']}, "
                         f"false alarms {info['false_alarm']}\n")
            text += f"\n  {model} classification report:\n"
            text += "  " + evaluation["report_text"].replace("\n", "\n  ") + "\n"

        text += "\n  Top Decision Tree features (importance):\n"
        for name, value in result["importance"].head(8).items():
            text += f"    {name:<22} {value:.4f}\n"
        text += f"\n  PCA fitted on training data only: {result['pca_check']['n_components']} " \
                f"components keep {result['pca_check']['variance_retained']:.1%} of variance " \
                f"(train {result['pca_check']['train_shape']}, test " \
                f"{result['pca_check']['test_shape']}).\n"
        text += "\n  Verdict:\n" + classification_verdict_text(cmp) + "\n"
    return text


# --------------------------------------------------------------------------- #
# Optimal algorithm analysis
# --------------------------------------------------------------------------- #
def build_optimal_algorithm_report(cluster_cmp: dict, kmeans: dict,
                                   hierarchical: dict, scenario_results: dict) -> str:
    """Text of optimal_algorithm_analysis.txt, built from actual results."""
    text = banner("OPTIMAL ALGORITHM ANALYSIS")
    text += ("Clustering and classification are judged separately. Their metrics\n"
             "measure different things and are never compared with each other.\n")

    # ---------------- Clustering ----------------
    text += section("PART A - Clustering: K-Means vs Hierarchical (Ward)")
    sel = cluster_cmp["selected"]
    for algorithm, row in sel.iterrows():
        text += (f"  {algorithm:<13} K={int(row['selected_k'])}  silhouette "
                 f"{row['silhouette']:.4f}  Davies-Bouldin {row['davies_bouldin']:.4f}  "
                 f"Calinski-Harabasz {row['calinski_harabasz']:.2f}  smallest cluster "
                 f"{row['min_cluster_share']:.1%}\n")
    text += "\n  Same-K head-to-head:\n"
    for _, row in cluster_cmp["head_to_head"].iterrows():
        text += (f"    K={row['k']}  {row['metric']:<18} ({row['better']} is better)  "
                 f"K-Means {row['K-Means']:.4f}  Hierarchical {row['Hierarchical']:.4f}"
                 f"  -> {row['winner']}\n")
    text += "\n" + clustering_verdict_text(cluster_cmp) + "\n"
    text += (
        "\n  Strengths and weaknesses observed:\n"
        "  * K-Means: fast, scales to large data, gives centroids that are easy to\n"
        "    describe; assumes roughly spherical clusters of similar size and\n"
        "    depends on random initialisation (controlled here with n_init=10, seed 42).\n"
        "  * Hierarchical (Ward): deterministic, the dendrogram shows the cluster\n"
        "    structure at every level; O(n^2) memory, and merges cannot be undone.\n"
        f"  * Both optimise within-cluster variance, so similar results are expected.\n"
        f"    Over the full K range, K-Means won {cluster_cmp['range_wins']['K-Means']} "
        f"K values and Hierarchical {cluster_cmp['range_wins']['Hierarchical']} "
        f"(ties {cluster_cmp['range_wins']['tie']}).\n")

    # ---------------- Classification ----------------
    text += section("PART B - Classification: Decision Tree vs Naive Bayes")
    for key, result in scenario_results.items():
        cmp = result["comparison"]
        s = cmp["scores"]
        marker = " (PRIMARY)" if key == PRIMARY_SCENARIO else " (supporting)"
        text += f"\n  Scenario: {result['title']}{marker}\n"
        for metric in ("accuracy", "fail_recall", "fail_precision", "fail_f1",
                       "macro_f1", "weighted_f1", "balanced_accuracy"):
            text += (f"    {metric:<18} DT {s.loc[metric, 'Decision Tree']:.4f}   "
                     f"NB {s.loc[metric, 'Naive Bayes']:.4f}\n")
        for model, evaluation in (("DT", result["dt_eval"]), ("NB", result["nb_eval"])):
            e = evaluation["errors"]
            text += (f"    {model} confusion: missed fails {e['missed_fail']}, "
                     f"false alarms {e['false_alarm']} "
                     f"(test Fail records: {int(evaluation['scores']['fail_support'])})\n")
        text += classification_verdict_text(cmp) + "\n"

    primary = scenario_results[PRIMARY_SCENARIO]["comparison"]
    early = scenario_results.get("early_warning", {}).get("comparison")
    text += ("\n  Strengths and weaknesses observed:\n"
             "  * Decision Tree: readable rules, handles mixed features and feature\n"
             "    interactions, supports class weighting; can overfit, so depth and\n"
             "    leaf size were tuned by cross-validation.\n"
             "  * Gaussian Naive Bayes: very fast, few parameters, stable on small data;\n"
             "    assumes independent, normally distributed features, which is violated\n"
             "    by correlated grades (G1, G2) and by 0/1 one-hot columns.\n")
    if early is not None and early["winner"] != primary["winner"]:
        text += ("  * The two scenarios disagree: the ranking depends on whether prior\n"
                 "    grades are available, so the choice should match the use case.\n")

    # ---------------- Final recommendation ----------------
    text += section("FINAL RECOMMENDATION")
    if cluster_cmp["winner"]:
        text += f"  Clustering: {cluster_cmp['winner']}.\n"
    else:
        text += ("  Clustering: no forced winner - the metrics do not separate the two\n"
                 "  algorithms clearly. Either can be used; choose by practical needs\n"
                 "  (K-Means for speed/new students, Ward for the dendrogram view).\n")
    for note in cluster_cmp["notes"]:
        text += f"    Caveat: {note}\n"

    for key, result in scenario_results.items():
        cmp = result["comparison"]
        label = "Classification" if key == PRIMARY_SCENARIO else "Early-warning use"
        if cmp["status"] == "winner":
            text += (f"  {label}: {cmp['winner']} ({cmp['confidence']} confidence) - "
                     f"{cmp['basis']}.\n")
        else:
            text += f"  {label}: no forced winner ({cmp['status']}) - {cmp['basis']}.\n"
    text += ("\n  Limitations: the test set holds about 200 records, so a difference of a\n"
             "  few students changes recall by several points; the McNemar test and the\n"
             "  cross-validation results are reported to show how stable each verdict is.\n")
    return text
