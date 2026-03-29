"""
secondary_pricing.py
--------------------
Secondaries purchase pricing engine.

This module simulates the economics of buying an LP interest on the
secondary market at a discount to reported NAV.  The forward IRR is
computed from the perspective of the secondary buyer:

  t=0:  -purchase_price  (cash out to acquire the LP interest)
  t>0:  projected_distributions  (cash in from underlying fund realisations)

The hurdle rate (default 12%) reflects a typical PE secondaries fund target
return.  Deals cleared above the hurdle are flagged as "invest"; below it
they are flagged as "pass".

All values in CHF billions unless otherwise noted.
Discounts are expressed as decimals (e.g., 0.15 = 15% discount to NAV).
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.performance_metrics import compute_irr

logger = logging.getLogger(__name__)

DEFAULT_DISCOUNTS: list[float] = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
DEFAULT_HURDLE: float = 0.12  # 12% net IRR


# ---------------------------------------------------------------------------
# Core pricing functions
# ---------------------------------------------------------------------------


def compute_purchase_price(nav: float, discount: float) -> float:
    """Compute the secondary purchase price.

    Parameters
    ----------
    nav:
        Current reported NAV (CHF billions).
    discount:
        Discount to NAV as a decimal.  A value of 0.15 means the buyer pays
        85 cents on the dollar of NAV.

    Returns
    -------
    float
        Purchase price in CHF billions.
    """
    if nav < 0:
        raise ValueError(f"NAV must be non-negative, got {nav}")
    if not 0.0 <= discount < 1.0:
        raise ValueError(f"Discount must be in [0, 1), got {discount}")
    price = nav * (1.0 - discount)
    logger.debug("compute_purchase_price: nav=%.4f, discount=%.2f → price=%.4f", nav, discount, price)
    return round(price, 6)


def compute_forward_irr(
    purchase_price: float,
    projected_distributions: list[float],
) -> float:
    """Compute the forward IRR for a secondary buyer.

    Parameters
    ----------
    purchase_price:
        Amount paid at t=0 (positive value; will be negated internally).
    projected_distributions:
        List of expected annual distributions starting from t=1.

    Returns
    -------
    float
        Forward IRR as a decimal (e.g., 0.18).  Returns NaN if IRR is
        indeterminate (e.g., zero distributions).
    """
    if purchase_price <= 0:
        logger.debug("compute_forward_irr: purchase_price <= 0, returning NaN")
        return float("nan")

    if not projected_distributions or all(d == 0 for d in projected_distributions):
        logger.debug("compute_forward_irr: no distributions, returning NaN")
        return float("nan")

    cashflows = [-purchase_price] + [float(d) for d in projected_distributions]
    irr = compute_irr(cashflows)
    logger.debug(
        "compute_forward_irr: price=%.4f, n_years=%d → IRR=%.4f",
        purchase_price,
        len(projected_distributions),
        irr if not np.isnan(irr) else -999,
    )
    return irr


def run_discount_sensitivity(
    nav: float,
    projected_distributions: list[float],
    discounts: Optional[list[float]] = None,
) -> pd.DataFrame:
    """Compute forward IRR across a range of purchase discounts.

    Parameters
    ----------
    nav:
        Current reported NAV.
    projected_distributions:
        Projected annual distributions (horizon implicit in list length).
    discounts:
        List of discount fractions to evaluate.  Defaults to
        ``DEFAULT_DISCOUNTS`` (0% to 30% in 5% steps).

    Returns
    -------
    pd.DataFrame
        Columns: discount, purchase_price, forward_irr, irr_pct
        Rows ordered from lowest to highest discount.
    """
    if discounts is None:
        discounts = DEFAULT_DISCOUNTS

    rows = []
    for disc in discounts:
        price = compute_purchase_price(nav, disc)
        irr = compute_forward_irr(price, projected_distributions)
        rows.append(
            {
                "discount": disc,
                "discount_pct": round(disc * 100, 1),
                "purchase_price": round(price, 4),
                "forward_irr": irr if not np.isnan(irr) else np.nan,
                "irr_pct": round(irr * 100, 2) if not np.isnan(irr) else np.nan,
            }
        )

    result = pd.DataFrame(rows)
    logger.info(
        "run_discount_sensitivity: nav=%.4f, %d discount scenarios evaluated",
        nav,
        len(discounts),
    )
    return result


def screen_investment(
    nav: float,
    fund_age: int,
    discount: float,
    hurdle_rate: float = DEFAULT_HURDLE,
    exit_multiple: float = 1.15,
) -> dict:
    """Screen a single secondary investment opportunity.

    Calls the NAV forecast module to generate projected distributions, then
    computes the forward IRR at the specified discount level.

    Parameters
    ----------
    nav:
        Current reported NAV (CHF billions).
    fund_age:
        Current age of the fund.
    discount:
        Proposed purchase discount to NAV.
    hurdle_rate:
        Minimum acceptable forward IRR (default 12%).
    exit_multiple:
        Assumed realisation multiple on remaining NAV.

    Returns
    -------
    dict
        Keys:
          nav, fund_age, discount, purchase_price,
          projected_total_distributions, forward_irr,
          hurdle_rate, decision ('invest' | 'pass' | 'indeterminate')
    """
    from src.nav_forecast import forecast_distributions

    price = compute_purchase_price(nav, discount)
    projected = forecast_distributions(nav, fund_age, exit_multiple=exit_multiple)
    total_projected = sum(projected)

    irr = compute_forward_irr(price, projected)

    if np.isnan(irr):
        decision = "indeterminate"
    elif irr >= hurdle_rate:
        decision = "invest"
    else:
        decision = "pass"

    result = {
        "nav": nav,
        "fund_age": fund_age,
        "discount": discount,
        "purchase_price": round(price, 4),
        "n_distribution_years": len(projected),
        "projected_total_distributions": round(total_projected, 4),
        "forward_irr": round(irr, 4) if not np.isnan(irr) else None,
        "forward_irr_pct": round(irr * 100, 2) if not np.isnan(irr) else None,
        "hurdle_rate": hurdle_rate,
        "decision": decision,
    }

    logger.info(
        "screen_investment: nav=%.4f, age=%d, disc=%.0f%% → IRR=%.1f%% → %s",
        nav,
        fund_age,
        discount * 100,
        (irr * 100) if not np.isnan(irr) else float("nan"),
        decision,
    )
    return result


def screen_portfolio(
    df: pd.DataFrame,
    discount: float = 0.15,
    hurdle_rate: float = DEFAULT_HURDLE,
    exit_multiple: float = 1.15,
) -> pd.DataFrame:
    """Screen all active funds in *df* at a uniform discount level.

    Active funds are those whose latest year NAV > 0.

    Parameters
    ----------
    df:
        Fund master DataFrame.
    discount:
        Purchase discount applied uniformly.
    hurdle_rate:
        Minimum acceptable forward IRR.
    exit_multiple:
        NAV realisation multiple.

    Returns
    -------
    pd.DataFrame
        One row per active fund with screening results.
    """
    rows = []
    for fund_name, group in df.groupby("fund"):
        group = group.sort_values("year")
        latest = group.iloc[-1]
        current_nav = float(latest["nav"])

        if current_nav <= 0:
            continue

        fund_age = int(latest["fund_age"])
        strategy = latest["strategy"]
        vintage = int(latest["vintage"])

        result = screen_investment(current_nav, fund_age, discount, hurdle_rate, exit_multiple)
        result["fund"] = fund_name
        result["strategy"] = strategy
        result["vintage"] = vintage
        rows.append(result)

    if not rows:
        return pd.DataFrame()

    result_df = pd.DataFrame(rows)
    cols_order = [
        "fund", "strategy", "vintage", "fund_age", "nav",
        "discount", "purchase_price", "n_distribution_years",
        "projected_total_distributions", "forward_irr", "forward_irr_pct",
        "hurdle_rate", "decision",
    ]
    result_df = result_df[[c for c in cols_order if c in result_df.columns]]
    result_df = result_df.sort_values(["strategy", "fund"]).reset_index(drop=True)

    invest_count = (result_df["decision"] == "invest").sum()
    logger.info(
        "screen_portfolio: %d funds screened, %d pass hurdle at %.0f%% discount",
        len(result_df),
        invest_count,
        discount * 100,
    )
    return result_df


def build_full_sensitivity_matrix(
    df: pd.DataFrame,
    discounts: Optional[list[float]] = None,
    exit_multiple: float = 1.15,
) -> pd.DataFrame:
    """Compute forward IRR for every active fund across all discount levels.

    Parameters
    ----------
    df:
        Fund master DataFrame.
    discounts:
        Discount levels to evaluate.

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns:
        fund, strategy, vintage, fund_age, nav,
        discount, purchase_price, forward_irr
    """
    from src.nav_forecast import forecast_distributions

    if discounts is None:
        discounts = DEFAULT_DISCOUNTS

    rows = []
    for fund_name, group in df.groupby("fund"):
        group = group.sort_values("year")
        latest = group.iloc[-1]
        current_nav = float(latest["nav"])

        if current_nav <= 0:
            continue

        fund_age = int(latest["fund_age"])
        strategy = latest["strategy"]
        vintage = int(latest["vintage"])
        projected = forecast_distributions(current_nav, fund_age, exit_multiple)

        for disc in discounts:
            price = compute_purchase_price(current_nav, disc)
            irr = compute_forward_irr(price, projected)
            rows.append(
                {
                    "fund": fund_name,
                    "strategy": strategy,
                    "vintage": vintage,
                    "fund_age": fund_age,
                    "nav": current_nav,
                    "discount": disc,
                    "purchase_price": round(price, 4),
                    "forward_irr": irr if not np.isnan(irr) else np.nan,
                    "forward_irr_pct": round(irr * 100, 2) if not np.isnan(irr) else np.nan,
                }
            )

    result = pd.DataFrame(rows)
    logger.info(
        "build_full_sensitivity_matrix: %d fund×discount combinations",
        len(result),
    )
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

    print("\n=== Portfolio Screen @ 15% Discount ===")
    screen = screen_portfolio(df, discount=0.15)
    print(screen[["fund", "strategy", "vintage", "fund_age", "nav",
                   "forward_irr_pct", "decision"]].to_string(index=False))

    print("\n=== Sensitivity: PG_PE_2020_VI ===")
    from src.nav_forecast import forecast_distributions
    nav_ex = 4.58
    age_ex = 4
    projected_ex = forecast_distributions(nav_ex, age_ex)
    sens = run_discount_sensitivity(nav_ex, projected_ex)
    print(sens.to_string(index=False))
