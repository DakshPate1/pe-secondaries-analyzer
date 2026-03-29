"""
nav_forecast.py
---------------
Project residual NAV into future distribution schedules.

Methodology
-----------
The forecast assumes that a fund's remaining NAV will be distributed over a
horizon determined by current fund age, applying an exit multiple to reflect
continued value creation.  Distributions are front-loaded using a declining
weight schedule (geometric decay), which is consistent with how mature PE
managers return capital — earlier realisations are typically larger.

Exit horizon rules
------------------
* fund_age < 5  → 8-year exit horizon
* 5 <= fund_age < 8 → 5-year exit horizon
* fund_age >= 8 → 3-year exit horizon

All values in CHF billions.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Geometric decay factor applied to distribution weights.
# Higher values make distributions more front-loaded.
_DEFAULT_DECAY = 0.70


def _exit_horizon(fund_age: int) -> int:
    """Return the expected number of years until full distribution.

    Parameters
    ----------
    fund_age:
        Current age of the fund in years (year - vintage).
    """
    if fund_age < 5:
        return 8
    elif fund_age < 8:
        return 5
    else:
        return 3


def _declining_weights(n: int, decay: float = _DEFAULT_DECAY) -> np.ndarray:
    """Produce normalised front-loaded weights for *n* periods.

    Uses a geometric decay: w_t = decay^(t-1), then normalised to sum to 1.

    Parameters
    ----------
    n:
        Number of distribution periods.
    decay:
        Geometric ratio between successive periods (0 < decay < 1).
        A value closer to 1 gives a flatter schedule; closer to 0 is more
        front-loaded.

    Returns
    -------
    np.ndarray
        1-D array of length *n* summing to 1.
    """
    if n <= 0:
        return np.array([])
    weights = decay ** np.arange(n)
    return weights / weights.sum()


def forecast_distributions(
    nav: float,
    fund_age: int,
    exit_multiple: float = 1.15,
    years_to_exit: Optional[int] = None,
    decay: float = _DEFAULT_DECAY,
) -> list[float]:
    """Project future annual distributions from a fund's current NAV.

    Parameters
    ----------
    nav:
        Current NAV (CHF billions).
    fund_age:
        Current fund age in years.
    exit_multiple:
        Expected realisation multiple on remaining NAV (default 1.15 = 15%
        further appreciation above current marks, conservative for mature PE).
    years_to_exit:
        Override the automatic horizon calculation.
    decay:
        Weight decay factor for the distribution schedule.

    Returns
    -------
    list[float]
        Annual projected distributions starting from (current year + 1),
        summing to approximately ``nav * exit_multiple``.
    """
    if nav <= 0:
        return []

    horizon = years_to_exit if years_to_exit is not None else _exit_horizon(fund_age)
    if horizon <= 0:
        return [round(nav * exit_multiple, 6)]

    total = nav * exit_multiple
    weights = _declining_weights(horizon, decay)
    distributions = [round(float(total * w), 6) for w in weights]

    logger.debug(
        "forecast_distributions: nav=%.4f, age=%d, horizon=%d yr, total=%.4f",
        nav,
        fund_age,
        horizon,
        total,
    )
    return distributions


def build_nav_forecast_df(df: pd.DataFrame, exit_multiple: float = 1.15) -> pd.DataFrame:
    """Build projected distribution schedules for every fund in *df*.

    Uses each fund's most-recent NAV and fund_age snapshot.

    Parameters
    ----------
    df:
        Fund master DataFrame.
    exit_multiple:
        Applied uniformly across all funds.  In practice this would vary by
        strategy and fund maturity.

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns:
        fund, strategy, vintage, current_year, current_nav, fund_age,
        horizon, forecast_year, projected_distribution
    """
    rows = []

    for fund_name, group in df.groupby("fund"):
        group = group.sort_values("year")
        latest = group.iloc[-1]

        current_year = int(latest["year"])
        current_nav = float(latest["nav"])
        fund_age = int(latest["fund_age"])
        strategy = latest["strategy"]
        vintage = int(latest["vintage"])

        if current_nav <= 0:
            logger.debug("Fund '%s' has zero NAV — skipping forecast", fund_name)
            continue

        horizon = _exit_horizon(fund_age)
        projected = forecast_distributions(current_nav, fund_age, exit_multiple)

        for offset, dist_amount in enumerate(projected, start=1):
            rows.append(
                {
                    "fund": fund_name,
                    "strategy": strategy,
                    "vintage": vintage,
                    "current_year": current_year,
                    "current_nav": round(current_nav, 4),
                    "fund_age": fund_age,
                    "horizon": horizon,
                    "forecast_year": current_year + offset,
                    "projected_distribution": round(dist_amount, 6),
                }
            )

    result = pd.DataFrame(rows)
    if result.empty:
        logger.warning("build_nav_forecast_df: no active funds found")
        return result

    result = result.sort_values(["fund", "forecast_year"]).reset_index(drop=True)
    logger.info(
        "build_nav_forecast_df: %d fund schedules, %d total rows",
        result["fund"].nunique(),
        len(result),
    )
    return result


def summarise_forecast_by_strategy(forecast_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate projected distributions by strategy and forecast year.

    Parameters
    ----------
    forecast_df:
        Output of :func:`build_nav_forecast_df`.

    Returns
    -------
    pd.DataFrame
        Wide-format table: rows = forecast_year, columns = strategy.
    """
    pivot = forecast_df.pivot_table(
        index="forecast_year",
        columns="strategy",
        values="projected_distribution",
        aggfunc="sum",
    ).fillna(0.0)
    pivot.columns.name = None
    return pivot.round(4)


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
    forecast = build_nav_forecast_df(df)
    print(forecast.head(20).to_string(index=False))
    print("\n--- Forecast by Strategy ---")
    print(summarise_forecast_by_strategy(forecast).to_string())
