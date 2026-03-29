"""
performance_metrics.py
----------------------
Compute standard private equity performance metrics:
  TVPI  — Total Value to Paid-In
  DPI   — Distributions to Paid-In
  RVPI  — Residual Value to Paid-In
  IRR   — Internal Rate of Return (using numpy_financial)

All monetary values in CHF billions; IRR returned as a decimal (e.g., 0.18 = 18%).
"""

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd

try:
    import numpy_financial as npf
    _HAS_NPF = True
except ImportError:  # pragma: no cover
    _HAS_NPF = False
    warnings.warn(
        "numpy_financial not installed. IRR computation will use scipy fallback.",
        ImportWarning,
        stacklevel=2,
    )

logger = logging.getLogger(__name__)

_IRR_SENTINEL = float("nan")  # returned when IRR cannot be computed


# ---------------------------------------------------------------------------
# Scalar metrics
# ---------------------------------------------------------------------------


def compute_tvpi(paid_in: float, distributions: float, nav: float) -> float:
    """Total Value to Paid-In = (distributions + nav) / paid_in.

    Returns NaN when paid_in is zero to avoid division errors.
    """
    if paid_in <= 0:
        return float("nan")
    return (distributions + nav) / paid_in


def compute_dpi(paid_in: float, distributions: float) -> float:
    """Distributions to Paid-In = distributions / paid_in."""
    if paid_in <= 0:
        return float("nan")
    return distributions / paid_in


def compute_rvpi(paid_in: float, nav: float) -> float:
    """Residual Value to Paid-In = nav / paid_in."""
    if paid_in <= 0:
        return float("nan")
    return nav / paid_in


def compute_irr(cashflows: list[float] | np.ndarray) -> float:
    """Compute IRR for an ordered sequence of annual cashflows.

    Cashflow sign convention:
      - Capital calls   → negative
      - Distributions   → positive

    Parameters
    ----------
    cashflows:
        Ordered array of net cashflows (one entry per year).

    Returns
    -------
    float
        IRR as a decimal (e.g., 0.18).  Returns NaN when:
        - All cashflows are zero or same sign
        - numpy_financial cannot converge
        - Result is complex or undefined
    """
    cfs = np.asarray(cashflows, dtype=float)

    # Guard: need at least one negative and one positive value.
    if not (np.any(cfs < 0) and np.any(cfs > 0)):
        logger.debug("IRR undefined: cashflows are all one sign or zero")
        return _IRR_SENTINEL

    if _HAS_NPF:
        try:
            result = npf.irr(cfs)
            if np.isnan(result) or np.isinf(result):
                return _IRR_SENTINEL
            return float(result)
        except Exception as exc:
            logger.debug("numpy_financial.irr failed (%s); trying scipy", exc)

    # Scipy fallback via Brentq root-finding on NPV.
    try:
        from scipy.optimize import brentq

        def npv(rate: float) -> float:
            return float(np.sum(cfs / (1 + rate) ** np.arange(len(cfs))))

        # Attempt to bracket the root.
        result = brentq(npv, -0.999, 10.0, xtol=1e-8, maxiter=500)
        return float(result)
    except Exception as exc:
        logger.debug("scipy IRR fallback failed: %s", exc)
        return _IRR_SENTINEL


# ---------------------------------------------------------------------------
# Fund-level metrics
# ---------------------------------------------------------------------------


def compute_fund_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute TVPI, DPI, RVPI, and IRR for each fund as of its latest year.

    Parameters
    ----------
    df:
        Fund DataFrame with cumulative columns attached
        (see :func:`data_processing.compute_cumulative_metrics`).
        If cumulative columns are absent they will be computed inline.

    Returns
    -------
    pd.DataFrame
        One row per fund with columns:
        fund, strategy, vintage, latest_year, paid_in,
        cum_distributions, latest_nav, tvpi, dpi, rvpi, irr
    """
    from src.cashflow_builder import build_cashflows

    rows = []
    for fund_name, group in df.groupby("fund"):
        group = group.sort_values("year")

        paid_in = float(group["capital_called"].sum())
        cum_dist = float(group["distributions"].sum())
        latest_nav = float(group["nav"].iloc[-1])
        latest_year = int(group["year"].iloc[-1])
        strategy = group["strategy"].iloc[0]
        vintage = int(group["vintage"].iloc[0])

        tvpi = compute_tvpi(paid_in, cum_dist, latest_nav)
        dpi = compute_dpi(paid_in, cum_dist)
        rvpi = compute_rvpi(paid_in, latest_nav)

        # IRR: use LP cashflows with terminal NAV in final period.
        cf_dict = build_cashflows(group)
        cf_array = [cf_dict[y] for y in sorted(cf_dict)]
        irr = compute_irr(cf_array)

        rows.append(
            {
                "fund": fund_name,
                "strategy": strategy,
                "vintage": vintage,
                "latest_year": latest_year,
                "paid_in": round(paid_in, 4),
                "cum_distributions": round(cum_dist, 4),
                "latest_nav": round(latest_nav, 4),
                "tvpi": round(tvpi, 3) if not np.isnan(tvpi) else np.nan,
                "dpi": round(dpi, 3) if not np.isnan(dpi) else np.nan,
                "rvpi": round(rvpi, 3) if not np.isnan(rvpi) else np.nan,
                "irr": round(irr, 4) if not np.isnan(irr) else np.nan,
            }
        )

    result = pd.DataFrame(rows).sort_values(["strategy", "vintage", "fund"])
    result = result.reset_index(drop=True)
    logger.info("compute_fund_metrics: %d funds processed", len(result))
    return result


# ---------------------------------------------------------------------------
# Vintage-level metrics
# ---------------------------------------------------------------------------


def compute_vintage_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate TVPI, DPI, RVPI, and pooled IRR by vintage.

    Pooled IRR aggregates all fund cashflows within a vintage cohort into
    a single time series before computing IRR — a standard LP reporting method.

    Returns
    -------
    pd.DataFrame
        One row per vintage.
    """
    rows = []
    for vintage, group in df.groupby("vintage"):
        paid_in = float(group["capital_called"].sum())
        cum_dist = float(group["distributions"].sum())
        latest_nav = float(group.groupby("fund")["nav"].last().sum())

        tvpi = compute_tvpi(paid_in, cum_dist, latest_nav)
        dpi = compute_dpi(paid_in, cum_dist)
        rvpi = compute_rvpi(paid_in, latest_nav)

        # Pooled IRR: sum cashflows across all funds for same calendar year.
        # Re-aggregate: final year adds NAV of all funds.
        annual_cfs = (
            group.groupby("year")
            .agg(cap=("capital_called", "sum"), dist=("distributions", "sum"))
            .reset_index()
        )
        # Find latest year NAV per fund, then sum.
        latest_navs_by_year = (
            group.sort_values("year")
            .groupby("fund")["nav"]
            .last()
            .sum()
        )
        final_year = int(annual_cfs["year"].max())
        annual_cfs["cf"] = -annual_cfs["cap"] + annual_cfs["dist"]
        annual_cfs.loc[annual_cfs["year"] == final_year, "cf"] += latest_navs_by_year

        irr = compute_irr(annual_cfs["cf"].tolist())

        rows.append(
            {
                "vintage": int(vintage),
                "fund_count": group["fund"].nunique(),
                "paid_in": round(paid_in, 4),
                "cum_distributions": round(cum_dist, 4),
                "latest_nav": round(latest_nav, 4),
                "tvpi": round(tvpi, 3) if not np.isnan(tvpi) else np.nan,
                "dpi": round(dpi, 3) if not np.isnan(dpi) else np.nan,
                "rvpi": round(rvpi, 3) if not np.isnan(rvpi) else np.nan,
                "irr": round(irr, 4) if not np.isnan(irr) else np.nan,
            }
        )

    result = pd.DataFrame(rows).sort_values("vintage").reset_index(drop=True)
    logger.info("compute_vintage_metrics: %d vintages", len(result))
    return result


# ---------------------------------------------------------------------------
# Strategy-level metrics
# ---------------------------------------------------------------------------


def compute_strategy_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate TVPI, DPI, RVPI, and pooled IRR by strategy.

    Returns
    -------
    pd.DataFrame
        One row per strategy.
    """
    rows = []
    for strategy, group in df.groupby("strategy"):
        paid_in = float(group["capital_called"].sum())
        cum_dist = float(group["distributions"].sum())
        latest_nav = float(group.groupby("fund")["nav"].last().sum())

        tvpi = compute_tvpi(paid_in, cum_dist, latest_nav)
        dpi = compute_dpi(paid_in, cum_dist)
        rvpi = compute_rvpi(paid_in, latest_nav)

        annual_cfs = (
            group.groupby("year")
            .agg(cap=("capital_called", "sum"), dist=("distributions", "sum"))
            .reset_index()
        )
        latest_navs = group.sort_values("year").groupby("fund")["nav"].last().sum()
        final_year = int(annual_cfs["year"].max())
        annual_cfs["cf"] = -annual_cfs["cap"] + annual_cfs["dist"]
        annual_cfs.loc[annual_cfs["year"] == final_year, "cf"] += float(latest_navs)

        irr = compute_irr(annual_cfs["cf"].tolist())

        rows.append(
            {
                "strategy": strategy,
                "fund_count": group["fund"].nunique(),
                "vintage_count": group["vintage"].nunique(),
                "paid_in": round(paid_in, 4),
                "cum_distributions": round(cum_dist, 4),
                "latest_nav": round(latest_nav, 4),
                "tvpi": round(tvpi, 3) if not np.isnan(tvpi) else np.nan,
                "dpi": round(dpi, 3) if not np.isnan(dpi) else np.nan,
                "rvpi": round(rvpi, 3) if not np.isnan(rvpi) else np.nan,
                "irr": round(irr, 4) if not np.isnan(irr) else np.nan,
            }
        )

    result = pd.DataFrame(rows).sort_values("strategy").reset_index(drop=True)
    logger.info("compute_strategy_metrics: %d strategies", len(result))
    return result


# ---------------------------------------------------------------------------
# Time-series metrics (for J-curve and evolution charts)
# ---------------------------------------------------------------------------


def compute_metrics_over_time(df: pd.DataFrame) -> pd.DataFrame:
    """Compute TVPI, DPI, RVPI at each calendar year for each fund.

    Returns a long-format DataFrame for time-series visualisation.
    """
    rows = []
    for fund_name, group in df.groupby("fund"):
        group = group.sort_values("year")
        strategy = group["strategy"].iloc[0]
        vintage = int(group["vintage"].iloc[0])

        cum_called = 0.0
        cum_dist = 0.0

        for _, row in group.iterrows():
            cum_called += float(row["capital_called"])
            cum_dist += float(row["distributions"])
            nav = float(row["nav"])
            year = int(row["year"])
            age = int(row["fund_age"])

            tvpi = compute_tvpi(cum_called, cum_dist, nav)
            dpi = compute_dpi(cum_called, cum_dist)
            rvpi = compute_rvpi(cum_called, nav)

            rows.append(
                {
                    "fund": fund_name,
                    "strategy": strategy,
                    "vintage": vintage,
                    "year": year,
                    "fund_age": age,
                    "cum_called": round(cum_called, 4),
                    "cum_distributions": round(cum_dist, 4),
                    "nav": round(nav, 4),
                    "tvpi": round(tvpi, 3) if not np.isnan(tvpi) else np.nan,
                    "dpi": round(dpi, 3) if not np.isnan(dpi) else np.nan,
                    "rvpi": round(rvpi, 3) if not np.isnan(rvpi) else np.nan,
                }
            )

    result = pd.DataFrame(rows).sort_values(["fund", "year"]).reset_index(drop=True)
    logger.info("compute_metrics_over_time: %d rows", len(result))
    return result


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

    fund_metrics = compute_fund_metrics(df)
    print("\n=== Fund Metrics ===")
    print(fund_metrics.to_string(index=False))

    strategy_metrics = compute_strategy_metrics(df)
    print("\n=== Strategy Metrics ===")
    print(strategy_metrics.to_string(index=False))
