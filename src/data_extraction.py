"""
data_extraction.py
------------------
Load and validate raw Partners Group fund data from CSV.

In a production system, this module would also parse PDFs from data/raw_reports/
using a PDF extraction pipeline (e.g., pdfplumber or camelot). For now it reads
from the pre-processed CSV and enforces schema contracts.
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schema contract
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS: list[str] = [
    "fund",
    "strategy",
    "vintage",
    "year",
    "fund_age",
    "capital_called",
    "distributions",
    "nav",
]

VALID_STRATEGIES: set[str] = {
    "Private Equity",
    "Infrastructure",
    "Private Debt",
    "Real Estate",
}

NUMERIC_COLUMNS: list[str] = [
    "vintage",
    "year",
    "fund_age",
    "capital_called",
    "distributions",
    "nav",
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Read fund data CSV and perform basic structural validation.

    Parameters
    ----------
    path:
        Absolute or relative path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Parsed DataFrame with correct dtypes applied.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If required columns are absent.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    logger.info("Loading raw data from %s", path)
    df = pd.read_csv(path)
    logger.info("Loaded %d rows × %d columns", len(df), len(df.columns))

    # Enforce numeric types early — catch malformed data here.
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    validate_schema(df)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Check that *df* conforms to the required schema contract.

    Parameters
    ----------
    df:
        DataFrame to validate.

    Raises
    ------
    ValueError
        On any schema violation.
    """
    # --- required columns -------------------------------------------------
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # --- strategy values --------------------------------------------------
    unknown = set(df["strategy"].dropna().unique()) - VALID_STRATEGIES
    if unknown:
        raise ValueError(f"Unknown strategy values: {unknown}")

    # --- vintage / year ranges --------------------------------------------
    if df["vintage"].dropna().lt(1990).any():
        raise ValueError("vintage values below 1990 detected — likely bad data")
    if df["year"].dropna().lt(1990).any():
        raise ValueError("year values below 1990 detected — likely bad data")

    # --- non-negative monetary values ------------------------------------
    for col in ("capital_called", "distributions", "nav"):
        if df[col].dropna().lt(0).any():
            raise ValueError(f"Negative values found in column '{col}'")

    # --- fund_age consistency --------------------------------------------
    computed_age = df["year"] - df["vintage"]
    mismatch = (df["fund_age"] - computed_age).abs().gt(1e-6)
    if mismatch.any():
        n = mismatch.sum()
        logger.warning("%d rows have fund_age inconsistent with year - vintage", n)

    logger.info("Schema validation passed")


def get_data_summary(df: pd.DataFrame, *, print_output: bool = True) -> dict:
    """Print and return a coverage summary by strategy and vintage.

    Parameters
    ----------
    df:
        Validated fund DataFrame.
    print_output:
        When True (default), print the summary to stdout.

    Returns
    -------
    dict
        Keys: ``'by_strategy'`` and ``'by_vintage'`` — each a pandas Series or
        DataFrame.
    """
    by_strategy = (
        df.groupby("strategy")
        .agg(
            funds=("fund", "nunique"),
            vintages=("vintage", "nunique"),
            years_covered=("year", "nunique"),
            total_called=("capital_called", "sum"),
            total_distributions=("distributions", "sum"),
            latest_nav=("nav", lambda s: df.loc[s.index, "nav"].iloc[-1] if len(s) else 0),
        )
        .round(3)
    )

    by_vintage = (
        df.groupby("vintage")
        .agg(
            funds=("fund", "nunique"),
            strategies=("strategy", "nunique"),
            total_called=("capital_called", "sum"),
            total_distributions=("distributions", "sum"),
        )
        .round(3)
    )

    if print_output:
        print("\n=== Partners Group Data Summary ===")
        print(f"\nTotal rows: {len(df)}")
        print(f"Funds: {df['fund'].nunique()}")
        print(f"Strategies: {df['strategy'].nunique()}")
        print(f"Vintage range: {int(df['vintage'].min())} – {int(df['vintage'].max())}")
        print(f"Year range: {int(df['year'].min())} – {int(df['year'].max())}")
        print("\n--- By Strategy ---")
        print(by_strategy.to_string())
        print("\n--- By Vintage ---")
        print(by_vintage.to_string())

    return {"by_strategy": by_strategy, "by_vintage": by_vintage}


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    import sys

    data_path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/partners_group_data.csv"
    data = load_raw_data(data_path)
    get_data_summary(data)
