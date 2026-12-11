"""
Create a "noisy" copy of the datasets to demonstrate the Data Cleaning step.

The original files in data/ are only read. The noisy copies are written to
data/noisy/ together with injection_log.csv, which lists every change, so the
cleaning results can be checked against what was injected.

Injected problems (per file, reproducible with a fixed seed):
* missing values      : empty cells at random positions, including a few in G3
* impossible outliers : numbers outside the codebook range (age 99, absences 300,
                        G1 = 35, health = 0, ...)
* non-numeric values  : "?" / "unknown" typed into numeric columns
* inconsistent text   : valid categories in the wrong case or with extra spaces
                        ("YES", " no ", "Gp")
* invalid categories  : values that do not exist in the codebook ("X", "engineer")
* duplicate rows      : exact copies of existing records appended to the file

Usage:
    python tools/inject_noise.py
    python main.py --data noisy
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (CSV_SEPARATOR, DATA_DIR, DATA_VARIANTS, RANDOM_STATE,  # noqa: E402
                    VALID_CATEGORIES, VALID_NUMERIC_RANGES)

MISSING_RATE = 0.015          # share of all cells emptied
N_OUTLIERS = 12
N_NON_NUMERIC = 4
N_TEXT_INCONSISTENT = 15
N_INVALID_CATEGORY = 4
N_DUPLICATES = 5

# Impossible values per column (all outside the codebook limits)
OUTLIER_VALUES = {
    "age": [35, 45, 99], "absences": [150, 220, 300],
    "G1": [25, 35, -3], "G2": [24, 30, -2], "G3": [26, 40],
    "Medu": [6, 9], "Fedu": [7, 8], "studytime": [0, 7], "traveltime": [0, 9],
    "failures": [-1, 9], "famrel": [0, 8], "health": [0, 10], "goout": [0, 9],
    "Dalc": [0, 7], "Walc": [0, 8],
}
INVALID_CATEGORIES = {
    "sex": ["X"], "school": ["XYZ"], "Mjob": ["engineer"], "Fjob": ["pilot"],
    "address": ["Z"], "higher": ["maybe"], "internet": ["sometimes"],
}
NON_NUMERIC_TOKENS = ["?", "unknown"]


def _vary_text(value: str, rng: np.random.Generator) -> str:
    """Return a valid category written inconsistently."""
    variants = [value.upper(), f" {value} ", value.capitalize(), f"{value.lower()}  "]
    candidates = [v for v in variants if v != value]
    return candidates[rng.integers(len(candidates))]


def inject_noise(df: pd.DataFrame, file_name: str, seed: int) -> tuple[pd.DataFrame, list]:
    """Return a noisy copy of ``df`` and a log of every injected change."""
    rng = np.random.default_rng(seed)
    noisy = df.astype(object).copy()          # object dtype accepts any injected value
    log = []
    used_cells = set()

    def pick_cell(columns: list[str]) -> tuple[int, str]:
        """A random (row, column) not used by an earlier injection."""
        while True:
            row = int(rng.integers(len(noisy)))
            column = columns[rng.integers(len(columns))]
            if (row, column) not in used_cells:
                used_cells.add((row, column))
                return row, column

    def record(row, column, new_value, kind):
        log.append({"file": file_name, "row": row, "column": column,
                    "original": df.at[row, column], "injected": new_value, "type": kind})
        noisy.at[row, column] = new_value

    for _ in range(N_OUTLIERS):
        row, column = pick_cell(list(OUTLIER_VALUES))
        values = OUTLIER_VALUES[column]
        record(row, column, values[rng.integers(len(values))], "outlier (out of range)")

    for _ in range(N_NON_NUMERIC):
        row, column = pick_cell(list(VALID_NUMERIC_RANGES))
        record(row, column, NON_NUMERIC_TOKENS[rng.integers(2)], "non-numeric value")

    categorical = list(VALID_CATEGORIES)
    for _ in range(N_TEXT_INCONSISTENT):
        row, column = pick_cell(categorical)
        record(row, column, _vary_text(str(df.at[row, column]), rng), "inconsistent text")

    for _ in range(N_INVALID_CATEGORY):
        row, column = pick_cell(list(INVALID_CATEGORIES))
        values = INVALID_CATEGORIES[column]
        record(row, column, values[rng.integers(len(values))], "invalid category")

    n_missing = int(round(MISSING_RATE * df.size))
    for _ in range(n_missing):
        row, column = pick_cell(list(df.columns))
        record(row, column, "", "missing value")
    for entry in log:                          # empty string -> real missing cell
        if entry["type"] == "missing value":
            noisy.at[entry["row"], entry["column"]] = np.nan

    # Exact duplicates of noisy rows, appended at the end
    duplicate_rows = rng.choice(len(noisy), size=N_DUPLICATES, replace=False)
    copies = noisy.iloc[duplicate_rows]
    for source_row, new_row in zip(duplicate_rows, range(len(noisy), len(noisy) + N_DUPLICATES)):
        log.append({"file": file_name, "row": new_row, "column": "(all)",
                    "original": f"copy of row {int(source_row)}", "injected": "",
                    "type": "duplicate row"})
    noisy = pd.concat([noisy, copies], ignore_index=True)
    return noisy, log


def main() -> None:
    output_dir = DATA_VARIANTS["noisy"]["data_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    all_logs = []
    for offset, file_name in enumerate(["student-mat.csv", "student-por.csv"]):
        original = pd.read_csv(DATA_DIR / file_name, sep=CSV_SEPARATOR)
        noisy, log = inject_noise(original, file_name, RANDOM_STATE + offset)
        noisy.to_csv(output_dir / file_name, sep=CSV_SEPARATOR, index=False)
        all_logs.extend(log)
        counts = pd.Series([e["type"] for e in log]).value_counts().to_dict()
        print(f"{file_name}: {original.shape} -> {noisy.shape}; injected {counts}")
    pd.DataFrame(all_logs).to_csv(output_dir / "injection_log.csv", index=False)
    print(f"Noisy files and injection_log.csv written to {output_dir}")


if __name__ == "__main__":
    main()
