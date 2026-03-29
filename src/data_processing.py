"""
data_processing.py
------------------
Clean and enrich raw fund data into analysis-ready structures.

All monetary values remain in CHF billions throughout.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Sanitise raw data: enforce types, fill gaps, drop malformed rows.

    Parameters
    ----------
    df:
        Raw DataFrame as returned by :func:`data_extraction.load_raw_data`.

    Returns
    -------
    pd.DataFrame
        Cleaned copy — original is not mutated.
    """
    df = df.copy()

    # --- enforce int types for index-like columns -------------------------
    for col in ("vintage", "year", "fund_age"):
        df[col] = df[col].astype("Int64")

    # --- fill monetary NaNs with 0 (absence of activity) -----------------
    for col in ("capital_called", "distributions", "nav"):
        missing = df[col].isna().sum()
        if missing:
            logger.warning("Filling %d NaN values in '%s' with 0", missing, col)
        df[col] = df[col].fillna(0.0).clip(lower=0.0)

    # --- strip accidental whitespace from string columns -----------------
    df["fund"] = df["fund"].str.strip()
    df["strategy"] = df["strategy"].str.strip()

    # --- drop rows where fund or strategy is null -----------------------
    before = len(df)
    df = df.dropna(subset=["fund", "strategy"])
    if (dropped := before - len(df)):
        logger.warning("Dropped %d rows with null fund/strategy", dropped)

    # --- sort for consistent downstream processing ----------------------
    df = df.sort_values(["fund", "year"]).reset_index(drop=True)

    logger.info("clean_data: %d rows returned", len(df))
    return df


def compute_fund_age(df: pd.DataFrame) -> pd.DataFrame:
    """(Re-)compute fund_age as year − vintage and overwrite the column.

    Useful when data arrives without a pre-computed fund_age field.
    """
    df = df.copy()
    df["fund_age"] = (df["year"] - df["vintage"]).astype("Int64")
    return df


def aggregate_by_strategy(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fund-level rows into strategy-year pseudo-funds.

    Returns a DataFrame indexed by (strategy, year) with summed monetary
    columns and weighted-average fund_age.
    """
    agg = (
        df.groupby(["strategy", "year"], as_index=False)
        .agg(
            capital_called=("capital_called", "sum"),
            distributions=("distributions", "sum"),
            nav=("nav", "sum"),
            fund_count=("fund", "nunique"),
            avg_fund_age=("fund_age", "mean"),
        )
        .round(4)
    )
    agg = agg.sort_values(["strategy", "year"]).reset_index(drop=True)
    logger.info("aggregate_by_strategy: %d strategy-year rows", len(agg))
    return agg


def compute_cumulative_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add cumulative capital_called and distributions per fund.

    Columns added
    -------------
    cum_called      : running total of capital_called within each fund
    cum_distributions: running total of distributions within each fund
    paid_in         : alias for cum_called (standard LP terminology)
    """
    df = df.copy().sort_values(["fund", "year"])

    df["cum_called"] = df.groupby("fund")["capital_called"].cumsum()
    df["cum_distributions"] = df.groupby("fund")["distributions"].cumsum()
    df["paid_in"] = df["cum_called"]

    logger.info("compute_cumulative_metrics: columns added to %d rows", len(df))
    return df


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def get_latest_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """Return the most recent year row for every fund.

    Useful for point-in-time performance snapshots.
    """
    return (
        df.sort_values("year")
        .groupby("fund", as_index=False)
        .last()
        .reset_index(drop=True)
    )


def pivot_fund_series(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Pivot *df* to a wide table: rows = year, columns = fund.

    Parameters
    ----------
    df:
        Fund-level DataFrame with 'fund' and 'year' columns.
    value_col:
        Column to use as cell values (e.g., 'nav', 'distributions').

    Returns
    -------
    pd.DataFrame
        Wide-format DataFrame filled with 0 where data is absent.
    """
    pivot = df.pivot_table(index="year", columns="fund", values=value_col, aggfunc="sum")
    pivot = pivot.fillna(0.0)
    return pivot


if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Quick smoke-test when run directly.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.data_extraction import load_raw_data

    raw = load_raw_data("data/processed/partners_group_data.csv")
    cleaned = clean_data(raw)
    with_cum = compute_cumulative_metrics(cleaned)
    strategy_agg = aggregate_by_strategy(cleaned)
    print(strategy_agg.tail(10).to_string(index=False))
