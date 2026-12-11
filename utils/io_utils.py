"""
Shared helpers for console progress messages, output folders and text reports.
"""

from datetime import datetime
from pathlib import Path

import pandas as pd

from config import CHARTS_DIR, PROCESSED_DIR, REPORTS_DIR

REPORT_WIDTH = 78


def ensure_output_dirs() -> None:
    """Create every output directory if it does not exist yet."""
    for directory in (PROCESSED_DIR, CHARTS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def print_step(number: int, title: str) -> None:
    """Print a clearly visible header for one step of the workflow."""
    print("\n" + "=" * REPORT_WIDTH)
    print(f" STEP {number:>2}: {title}")
    print("=" * REPORT_WIDTH)


def print_info(message: str) -> None:
    """Print an indented progress message."""
    print(f"   - {message}")


def save_dataframe(df: pd.DataFrame, filename: str, index: bool = False) -> Path:
    """Save a DataFrame as CSV inside outputs/processed_data/."""
    path = PROCESSED_DIR / filename
    df.to_csv(path, index=index)
    print_info(f"Saved {path.relative_to(PROCESSED_DIR.parent.parent)}")
    return path


def section(title: str) -> str:
    """Return a formatted section heading for a text report."""
    return f"\n{title}\n{'-' * len(title)}\n"


def banner(title: str) -> str:
    """Return the report banner with title and generation timestamp."""
    line = "=" * REPORT_WIDTH
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"{line}\n{title.center(REPORT_WIDTH)}\n{line}\nGenerated: {stamp}\n"


def df_to_text(df: pd.DataFrame, float_format: str = "{:.4f}", index: bool = True) -> str:
    """Render a DataFrame as plain text with consistent float formatting."""
    return df.to_string(index=index, float_format=lambda value: float_format.format(value))


def write_report(filename: str, content: str) -> Path:
    """Write a text report inside outputs/reports/."""
    path = REPORTS_DIR / filename
    path.write_text(content.rstrip() + "\n", encoding="utf-8")
    print_info(f"Saved {path.relative_to(REPORTS_DIR.parent.parent)}")
    return path
