"""
Central project configuration: paths, constants and column groups.

Keeping these values in one place guarantees every module uses the same
random seed, the same feature definitions and the same output locations.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.20            # 80% train / 20% test
CV_FOLDS = 5                # folds for cross-validation on the training set
PASS_THRESHOLD = 10         # G3 >= 10 -> Pass, otherwise Fail

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MATH_FILE = DATA_DIR / "student-mat.csv"
PORTUGUESE_FILE = DATA_DIR / "student-por.csv"
CSV_SEPARATOR = ";"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
PROCESSED_DIR = OUTPUT_DIR / "processed_data"
CHARTS_DIR = OUTPUT_DIR / "charts"
REPORTS_DIR = OUTPUT_DIR / "reports"

# Data variants. "original" is the published UCI data (default). "noisy" is a
# generated copy with injected missing values, outliers and formatting errors
# (tools/inject_noise.py) used to demonstrate the cleaning step. Each variant
# writes to its own output folder so results never overwrite each other.
DATA_VARIANTS = {
    "original": {"data_dir": DATA_DIR, "output_dir": PROJECT_ROOT / "outputs"},
    "noisy": {"data_dir": DATA_DIR / "noisy", "output_dir": PROJECT_ROOT / "outputs_noisy"},
}
ACTIVE_VARIANT = "original"


def use_data_variant(name: str) -> None:
    """Point the input files and output folders at one data variant."""
    global ACTIVE_VARIANT, MATH_FILE, PORTUGUESE_FILE
    global OUTPUT_DIR, PROCESSED_DIR, CHARTS_DIR, REPORTS_DIR
    if name not in DATA_VARIANTS:
        raise ValueError(f"Unknown data variant '{name}'. Choose from {list(DATA_VARIANTS)}.")
    variant = DATA_VARIANTS[name]
    ACTIVE_VARIANT = name
    MATH_FILE = variant["data_dir"] / "student-mat.csv"
    PORTUGUESE_FILE = variant["data_dir"] / "student-por.csv"
    OUTPUT_DIR = variant["output_dir"]
    PROCESSED_DIR = OUTPUT_DIR / "processed_data"
    CHARTS_DIR = OUTPUT_DIR / "charts"
    REPORTS_DIR = OUTPUT_DIR / "reports"

# --------------------------------------------------------------------------- #
# Column definitions (from the UCI codebook, student.txt)
# --------------------------------------------------------------------------- #
TARGET_GRADE = "G3"
TARGET_CLASS = "performance"
COURSE_COLUMN = "course"
CLASS_LABELS = ["Fail", "Pass"]          # sorted order used by scikit-learn
POSITIVE_RISK_LABEL = "Fail"             # the class we most want to detect

GRADE_COLUMNS = ["G1", "G2", "G3"]

# Nominal (unordered) categorical features -> One-Hot Encoding
NOMINAL_FEATURES = ["Mjob", "Fjob", "reason", "guardian"]

# Two-valued categorical features -> One-Hot with drop="if_binary" (one 0/1 column)
BINARY_FEATURES = [
    "school", "sex", "address", "Pstatus",
    "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
]

# Genuinely ordered text categories -> Ordinal Encoding with explicit order
ORDINAL_TEXT_FEATURES = {"famsize": ["LE3", "GT3"]}   # <=3 members < >3 members

# Integer-coded ordinal scales (already ordered numbers in the source data)
ORDINAL_NUMERIC_FEATURES = [
    "Medu", "Fedu", "traveltime", "studytime",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health",
]

# True numeric counts / measurements
NUMERIC_FEATURES = ["age", "failures", "absences"]

# Valid ranges from the codebook, used by the cleaning step
VALID_NUMERIC_RANGES = {
    "age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4),
    "traveltime": (1, 4), "studytime": (1, 4), "failures": (0, 3),
    "famrel": (1, 5), "freetime": (1, 5), "goout": (1, 5),
    "Dalc": (1, 5), "Walc": (1, 5), "health": (1, 5),
    "absences": (0, 93), "G1": (0, 20), "G2": (0, 20), "G3": (0, 20),
}
VALID_CATEGORIES = {
    "school": {"GP", "MS"}, "sex": {"F", "M"}, "address": {"U", "R"},
    "famsize": {"LE3", "GT3"}, "Pstatus": {"T", "A"},
    "Mjob": {"teacher", "health", "services", "at_home", "other"},
    "Fjob": {"teacher", "health", "services", "at_home", "other"},
    "reason": {"home", "reputation", "course", "other"},
    "guardian": {"mother", "father", "other"},
    **{col: {"yes", "no"} for col in [
        "schoolsup", "famsup", "paid", "activities",
        "nursery", "higher", "internet", "romantic",
    ]},
}

# Attributes the UCI authors use (student-merge.R) to identify the same student
# in both files. Used only to keep a student's records on one side of the split.
STUDENT_IDENTITY_KEYS = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet",
]

# --------------------------------------------------------------------------- #
# Feature sets for each task
# --------------------------------------------------------------------------- #
# Student-profile features shared by every task (no grades, no target, no course).
PROFILE_FEATURES = (
    NUMERIC_FEATURES + ORDINAL_NUMERIC_FEATURES + list(ORDINAL_TEXT_FEATURES)
    + BINARY_FEATURES + NOMINAL_FEATURES
)

# Clustering: profile only. G1, G2, G3 and performance are excluded so that
# academic outcomes do not form the clusters. "course" is excluded because it is
# the source-file label, not a characteristic of the student.
CLUSTERING_FEATURES = list(PROFILE_FEATURES)

# Classification scenarios. Both algorithms always use the same feature list.
CLASSIFICATION_SCENARIOS = {
    "with_prior_grades": {
        "title": "Primary: with prior-period grades (G1, G2)",
        "features": PROFILE_FEATURES + [COURSE_COLUMN, "G1", "G2"],
    },
    "early_warning": {
        "title": "Early warning: without G1/G2",
        "features": PROFILE_FEATURES + [COURSE_COLUMN],
    },
}
PRIMARY_SCENARIO = "with_prior_grades"

# Clustering search range
CLUSTER_RANGE = range(2, 11)

# --------------------------------------------------------------------------- #
# Chart palette (validated reference palette, light mode)
# --------------------------------------------------------------------------- #
PALETTE = {
    "series": ["#257de0", "#f47230", "#00b894", "#f2a600",
               "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "pass": "#257de0",
    "fail": "#f47230",
    "text": "#191919",
    "text_secondary": "#666666",
    "grid": "#e5e5e5",
    "neutral": "#efefef",
}
