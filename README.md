# Student Performance Analysis Using Data Mining

A complete, reproducible data-mining workflow on the UCI **Student Performance** dataset:
data inspection, five preprocessing techniques, two clustering and two classification
algorithms, fair evaluation, visualisation, and evidence-based selection of the best
algorithm for each task.

Everything runs with one command: `python main.py`.

---

## 1. Objectives

1. Prepare the raw data correctly: cleaning, integration, transformation, reduction and
   discretization.
2. Discover groups of students with similar profiles (**K-Means**, **Hierarchical / Ward**).
3. Predict whether a student will **Pass** or **Fail** (G3 ≥ 10) with a **Decision Tree**
   and **Gaussian Naive Bayes**, with the emphasis on finding students at risk of failing.
4. Compare the algorithms under identical conditions and choose the best one for each task
   from measured results, without hard-coded scores or winners.

## 2. Dataset

| | |
|---|---|
| Source | UCI Machine Learning Repository, *Student Performance* (id 320) |
| Authors | P. Cortez and A. Silva, "Using Data Mining to Predict Secondary School Student Performance", 2008 |
| Files | `data/student-mat.csv` (Mathematics), `data/student-por.csv` (Portuguese language) |
| Format | semicolon-separated (`sep=';'`), 33 columns each |
| Target | `G3`, the final grade (0–20) |
| Licence | CC BY 4.0 |

The 33 attributes describe school, demographics, family, study habits, social life,
alcohol use, health, absences, and the three period grades G1, G2 and G3. About 382
students appear in both files. Their two records are kept because they describe
different subjects with different grades.

## 3. Project architecture

```text
.
├── data/                         # original datasets (read only)
│   └── noisy/                    # generated demo copy with injected noise + injection_log.csv
├── tools/inject_noise.py         # creates data/noisy/ (missing values, outliers, ...)
├── preprocessing/
│   ├── data_cleaning.py          # inspection, validity checks, documented handling
│   ├── data_integration.py       # load, add `course`, vertical pd.concat
│   ├── data_reduction.py         # training-only feature selection + PCA
│   ├── data_transformation.py    # ColumnTransformer: one-hot / ordinal / scaling
│   └── data_discretization.py    # performance label, equal-width/frequency bins
├── algorithms/
│   ├── data_split.py             # grouped + stratified 80/20 split, CV folds
│   ├── kmeans.py                 # K search, elbow, silhouette
│   ├── hierarchical.py           # Ward agglomerative, dendrogram linkage
│   ├── decision_tree.py          # Gini vs Entropy, CV tuning, rules, importance
│   └── naive_bayes.py            # GaussianNB pipeline, CV tuning
├── evaluation/
│   ├── clustering_metrics.py     # Silhouette, Davies-Bouldin, Calinski-Harabasz, profiles
│   ├── classification_metrics.py # per-class/macro/weighted metrics, McNemar test
│   └── comparison.py             # comparisons, decision rules, reports
├── analysis/data_analysis.py     # exploratory statistics and report
├── visualization/plots.py        # every chart (matplotlib + seaborn)
├── utils/                        # console/report helpers, summary builders
├── outputs/
│   ├── processed_data/           # exported CSV datasets and results
│   ├── charts/                   # PNG figures
│   └── reports/                  # text reports
├── outputs_noisy/                # same structure, results of the noisy demo run
├── config.py                     # paths, seed, feature groups, palette
├── main.py                       # runs the full 19-step workflow
├── requirements.txt
└── .gitignore
```

## 4. Installation

Requires Python 3.10 or newer.

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install the dependencies
pip install -r requirements.txt
```

Libraries: pandas, NumPy, scikit-learn, SciPy, matplotlib, seaborn.

## 5. Running

```bash
python main.py
```

The script creates the output folders, prints progress for each of the 19 steps, and
finishes with a summary.

### Data-cleaning demo with injected noise

The published dataset has no missing values, so the cleaning step has little to fix on
it. To show cleaning at work, a noisy copy can be generated and run through the same
pipeline:

```bash
python tools/inject_noise.py      # writes data/noisy/ (originals are not modified)
python main.py --data noisy       # writes results to outputs_noisy/
```

`tools/inject_noise.py` uses a fixed seed. In each file it injects:

* about 1.5% missing cells, a few of them in G3;
* 12 impossible outliers, such as age 45, G3 = 40 or health = 10;
* 4 non-numeric values (`?`, `unknown`);
* 15 inconsistently written categories (`YES`, ` no `, `Gp`);
* 4 invalid categories (`X`, `engineer`);
* 5 duplicate rows.

Every change is listed in `data/noisy/injection_log.csv`. The cleaning report
(`outputs_noisy/reports/data_cleaning_report.txt`) compares what was detected with what
was injected. Chart `01b_outliers_before_after.png` shows the outliers before and after
cleaning. A full run takes well under a minute on a laptop. Results are
reproducible because `random_state=42` is used everywhere.

## 6. Preprocessing techniques

| Technique | What is done | Why |
|---|---|---|
| **Cleaning** | Checks shape and types, fixes text formatting (spaces and the letter case of categories), removes exact duplicates with logging, and sets non-numeric, invalid and out-of-range values (checked against the UCI codebook) to missing, reporting each one. Missing values are imputed inside the pipelines (median or most frequent value; fitted on training data only for classification). Records with a missing G3 cannot be labelled, so they are used for clustering but left out of classification. Records with G3 = 0 (all with zero absences) are kept and documented as real Fail outcomes. | Shows the data is valid without deleting real records. The original files are never modified. |
| **Integration** | Adds `course` (Math / Portuguese) and stacks both files with `pd.concat`. Checks the row count, the duplicates and the cross-subject overlap. | Keeps one row per (student, subject) record, so nothing is lost. |
| **Transformation** | One-hot encoding for nominal features (`handle_unknown="ignore"`), single 0/1 columns for binary features, an explicit ordinal order for `famsize`, and StandardScaler for scale-sensitive algorithms. Everything is built with `ColumnTransformer` and `Pipeline`. Clustering and classification use separate preprocessors. | Gives correct numeric input for each algorithm. For classification, the preprocessing is fitted on the training data only. |
| **Reduction** | *Feature selection* on the training split only: mutual information with Pass/Fail, near-constant features and redundant pairs (\|ρ\| ≥ 0.9). *PCA* on the standardised clustering matrix: explained and cumulative variance plus a 2-D projection. A leakage-free PCA pipeline is fitted on the training split. | Shows which features matter and how the variance is spread. No test-set information is used. |
| **Discretization** | `performance` = Fail if G3 < 10, else Pass. `G3_band` uses equal-width bins (width 5). `age_group` uses 3 equal-width bins. `absence_level` uses equal-frequency quartile bins, with duplicate edges merged. | Gives the classification target and readable, comparable intervals. The original columns are kept. |

## 7. Algorithms

**Clustering** uses the same features for both algorithms: the student profile without
G1, G2, G3, `performance` or `course`, so academic outcomes don't shape the clusters.

* **K-Means**: K = 2…10, Elbow Method (automatic knee detection) and Silhouette Score.
  The K with the best silhouette is selected; `n_init=10`.
* **Hierarchical (Ward)**: `AgglomerativeClustering(linkage="ward")` for K = 2…10, with
  the same selection rule, and a truncated scipy dendrogram. For datasets above 5,000
  records the dendrogram is drawn from a sample.

**Classification**: target `performance`. Both models use the same split and the same
features.

* **Split**: 80/20, stratified on Pass/Fail and grouped by student, so a student's Math
  and Portuguese records never end up on opposite sides; `random_state=42`. Plain random
  splitting would let the model see a "twin" record during training.
* **Decision Tree**: Gini and Entropy are both tuned with grouped, stratified 5-fold CV on
  the training data (max_depth, min_samples_leaf, class_weight). The criterion is chosen
  by CV macro-F1, not by the test set. The outputs are a tree plot, text rules and feature
  importance.
* **Gaussian Naive Bayes**: one-hot encoding plus scaling in a pipeline, tuned with the
  same CV over `var_smoothing` and learned versus equal class priors.
* **Two scenarios**:
  * *Primary*: with the prior-period grades G1 and G2, which the task explicitly allows.
  * *Early warning*: without G1 and G2, which is closer to a real early intervention.

**Class imbalance**: Fail is the minority class. It is handled with stratification,
macro-F1 model selection, and `class_weight="balanced"` (Decision Tree) or equal priors
(Naive Bayes) as CV-selected options. Oversampling is not used, and the test set is never
resampled.

## 8. Evaluation metrics

* **Clustering**: Silhouette (higher is better), Davies-Bouldin (lower is better),
  Calinski-Harabasz (higher is better), cluster sizes, and cluster profiles. The profiles
  give standardised differences per feature, plus post-hoc outcomes that were not used
  to form the clusters.
* **Classification**: accuracy, balanced accuracy, precision, recall and F1 per class
  plus macro and weighted averages, confusion matrices, misclassification patterns (missed
  fails, false alarms, results by course), cross-validation mean ± std, and an exact
  McNemar test between the two models.

## 9. Optimal algorithm selection methodology

All decisions are computed in `evaluation/comparison.py` from the run's results.

* **Clustering**: both algorithms are compared on the same matrix at the same K (every K
  either one selected). Each metric gives one vote, and differences under 2% count as a
  tie. A winner needs at least ⅔ of the decisive votes; otherwise the result is
  reported as **inconclusive**. Clusters under 5% of the records and weak overall
  structure (silhouette < 0.25) are reported as caveats.
* **Classification**, with the priority on students at risk:
  1. A Fail-recall difference of at least 0.05 decides, as long as the leader's macro F1
     is no more than 0.05 lower. If it is lower, the result is reported as a **trade-off**.
  2. If Fail recall is comparable, a macro-F1 difference of at least 0.02 decides.
  3. Otherwise the result is **inconclusive**.

  Confidence is graded with the McNemar test and with agreement from cross-validation.
* Clustering metrics and classification metrics are never compared with each other.

## 10. Output files

| Folder | Files |
|---|---|
| `outputs/processed_data/` | `math_cleaned.csv`, `portuguese_cleaned.csv`, `integrated_data.csv`, `transformed_clustering_features.csv`, `pca_components.csv`, `discretized_data.csv`, `kmeans_cluster_assignments.csv`, `hierarchical_cluster_assignments.csv`, `clustering_k_search.csv`, `train_test_split.csv`, plus per scenario: `predictions_*.csv`, `classification_metrics_*.csv`, `feature_importance_*.csv`, `feature_relevance_*.csv` |
| `outputs/reports/` | `data_cleaning_report.txt`, `data_analysis_report.txt`, `data_preprocessing_report.txt`, `clustering_comparison.txt`, `classification_comparison.txt`, `optimal_algorithm_analysis.txt`, `final_project_summary.txt`, `decision_tree_rules_*.txt` |
| `outputs/charts/` | Missing values, feature distributions, correlation heatmap, grade distributions, Pass/Fail distribution, PCA variance (per component and cumulative), 2-D PCA, elbow, silhouette scores, K-Means clusters, dendrogram, hierarchical clusters, clustering metrics by K, clustering comparison, and per scenario: decision tree, confusion matrices, metric comparison, Gini vs Entropy, feature importance, feature relevance |

The actual experimental results are in the reports produced by each run, especially
`optimal_algorithm_analysis.txt`. They are not copied here, so this file cannot drift out
of date.

## 11. Limitations and future improvements

* **Small test set** (~200 records): a few students change recall by several points.
  Repeated grouped CV or nested CV would give tighter estimates.
* **Approximate student matching**: students are matched on the 13 UCI identity
  attributes, as the dataset authors suggest. This is not a true student ID. A missing
  identity value (as in the noisy demo) prevents a match, so some cross-course pairs
  are no longer kept on the same side of the split.
* **Weak cluster structure**: survey-style categorical data rarely forms well-separated
  groups. Clustering methods for mixed data (k-prototypes, Gower distance) could be tried.
* **Naive Bayes assumptions**: features are correlated and one-hot features are not
  Gaussian. A categorical or mixed Naive Bayes could fit the data better.
* **Prior grades dominate**: with G1 and G2 the task is close to trivial. The
  early-warning scenario is the realistic one and would benefit from more models
  (Random Forest, Gradient Boosting, Logistic Regression) and threshold tuning for Fail
  recall.
* **Single institution and period**: the results may not transfer to other schools or
  years.
