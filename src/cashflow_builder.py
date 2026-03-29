"""
cashflow_builder.py
-------------------
Construct LP cashflow series for IRR and secondaries analysis.

Convention
----------
* Capital calls  → negative cashflows (cash out of LP's pocket)
* Distributions  → positive cashflows (cash into LP's pocket)
* Terminal year  → distribution includes residual NAV (liquidation assumption)

All values in CHF billions.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core builder
# ---------------------------------------------------------------------------


def build_cashflows(fund_df: pd.DataFrame) -> dict[int, float]:
    """Build a cashflow series for a *single* fund's time-series rows.

    Parameters
    ----------
    fund_df:
        Subset of the master DataFrame for one fund, sorted by year.
        Must contain columns: ``year``, ``capital_called``, ``distributions``,
        ``nav``.

    Returns
    -------
    dict[int, float]
        Mapping of {year: net_cashflow}.  The final year's cashflow includes
        the terminal NAV as a distribution.
    """
    fund_df = fund_df.sort_values("year").copy()
    cashflows: dict[int, float] = {}

    years = fund_df["year"].tolist()
    final_year = max(years)

    for _, row in fund_df.iterrows():
        year = int(row["year"])
        cf = -float(row["capital_called"]) + float(row["distributions"])

        # Add terminal NAV in the last observed year.
        if year == final_year:
            cf += float(row["nav"])

        cashflows[year] = round(cf, 6)

    logger.debug(
        "Fund '%s': %d years, total CF = %.4f",
        fund_df["fund"].iloc[0],
        len(cashflows),
        sum(cashflows.values()),
    )
    return cashflows


def build_all_cashflows(df: pd.DataFrame) -> dict[str, dict[int, float]]:
    """Build cashflow series for every fund in *df*.

    Parameters
    ----------
    df:
        Master fund DataFrame (all funds, all years).

    Returns
    -------
    dict[str, dict[int, float]]
        ``{fund_name: {year: cashflow}}``.
    """
    all_cfs: dict[str, dict[int, float]] = {}
    for fund_name, group in df.groupby("fund"):
        all_cfs[str(fund_name)] = build_cashflows(group)

    logger.info("build_all_cashflows: built series for %d funds", len(all_cfs))
    return all_cfs


def get_cashflow_dataframe(cashflows: dict[str, dict[int, float]]) -> pd.DataFrame:
    """Convert the nested cashflow dict to a long-format DataFrame.

    Parameters
    ----------
    cashflows:
        Output of :func:`build_all_cashflows`.

    Returns
    -------
    pd.DataFrame
        Columns: ``fund``, ``year``, ``cashflow``.
        Sorted by fund then year.
    """
    records = [
        {"fund": fund, "year": year, "cashflow": cf}
        for fund, yearly in cashflows.items()
        for year, cf in yearly.items()
    ]
    df_cf = pd.DataFrame(records).sort_values(["fund", "year"]).reset_index(drop=True)
    logger.info("get_cashflow_dataframe: %d rows", len(df_cf))
    return df_cf


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------


def cashflows_as_array(
    cashflow_dict: dict[int, float], base_year: Optional[int] = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted year and cashflow arrays from a single-fund CF dict.

    Parameters
    ----------
    cashflow_dict:
        ``{year: cashflow}`` for a single fund.
    base_year:
        If provided, shift years so that *base_year* = 0 (period 0).
        Useful for IRR computation which expects period indices.

    Returns
    -------
    (years_array, cashflow_array):
        Two 1-D numpy arrays of the same length.
    """
    sorted_years = sorted(cashflow_dict.keys())
    cfs = np.array([cashflow_dict[y] for y in sorted_years], dtype=float)
    years = np.array(sorted_years, dtype=int)

    if base_year is not None:
        years = years - base_year

    return years, cfs


def cashflow_summary(cashflows: dict[str, dict[int, float]]) -> pd.DataFrame:
    """Return a per-fund summary of total drawn, distributed, and net CF.

    Useful as a quick sanity-check table.
    """
    rows = []
    for fund, yearly in cashflows.items():
        cfs = list(yearly.values())
        drawn = sum(-c for c in cfs if c < 0)
        distrib = sum(c for c in cfs if c > 0)
        rows.append(
            {
                "fund": fund,
                "total_drawn": round(drawn, 4),
                "total_distributed": round(distrib, 4),
                "net_cashflow": round(distrib - drawn, 4),
            }
        )
    return pd.DataFrame(rows).sort_values("fund").reset_index(drop=True)


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from pathlib import Path

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.data_extraction import load_raw_data
    from src.data_processing import clean_data

    raw = load_raw_data("data/processed/partners_group_data.csv")
    df = clean_data(raw)
    cfs = build_all_cashflows(df)
    cf_df = get_cashflow_dataframe(cfs)
    print(cashflow_summary(cfs).to_string(index=False))
