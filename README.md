# PE Secondaries Fund Analyzer

A production-structured financial modeling engine for private equity secondaries analysis, using **Partners Group Holding AG** as a case study. The system reconstructs LP cashflows from public disclosures, computes standard PE performance metrics, forecasts residual NAV distributions, and prices secondary market purchases across a range of discount-to-NAV scenarios.

---

## What This Is

Secondary market transactions in private equity exceeded **$130B in volume in 2023**. Pricing a secondary interest correctly requires solving five distinct problems:

1. Reconstructing historical LP cashflows from annual reports and investor presentations
2. Computing **TVPI, DPI, RVPI, and IRR** as of the contemplated purchase date
3. Projecting remaining NAV distributions using realistic, age-tiered exit assumptions
4. Computing **forward IRR** from the buyer's perspective at various discounts to NAV
5. Screening opportunities against an institutional hurdle rate

This repository implements all five steps in a modular, well-documented Python codebase. It is not a toy — the architecture mirrors how secondaries desks at firms like Ardian, Lexington, and HarbourVest approach preliminary screening, simplified to use only publicly available data.

---

## Architecture

```
pe-secondaries-analyzer/
│
├── data/
│   ├── raw_reports/                    # PDFs from fund managers (not included)
│   └── processed/
│       └── partners_group_data.csv     # 21 funds · 4 strategies · 2010–2024
│
├── src/
│   ├── data_extraction.py              # Load CSV / validate schema
│   ├── data_processing.py              # Clean, enrich, compute cumulatives
│   ├── cashflow_builder.py             # Build LP cashflow series per fund
│   ├── performance_metrics.py          # TVPI / DPI / RVPI / IRR
│   ├── nav_forecast.py                 # Project NAV into future distributions
│   └── secondary_pricing.py           # Pricing engine · forward IRR · screening
│
├── notebooks/
│   └── analysis.ipynb                  # End-to-end analytical walkthrough
│
├── outputs/
│   ├── charts/                         # 10 PNG plots
│   └── tables/                         # 6 CSV output tables
│
└── requirements.txt
```

**Data flow:**

```
raw_reports/ ──► data_extraction ──► data_processing ──► cashflow_builder
                                                               │
                                              ┌────────────────┘
                                              ▼
                                   performance_metrics
                                   (TVPI · DPI · RVPI · IRR)
                                              │
                                              ▼
                                        nav_forecast
                                   (age-tiered exit horizon)
                                              │
                                              ▼
                                   secondary_pricing
                                   (forward IRR · discount sensitivity · screen)
```

---

## Quickstart

```bash
git clone https://github.com/<your-username>/pe-secondaries-analyzer
cd pe-secondaries-analyzer
pip install -r requirements.txt
jupyter notebook notebooks/analysis.ipynb
```

**Run a portfolio screen from the command line:**

```python
from src.data_extraction import load_raw_data
from src.data_processing import clean_data
from src.secondary_pricing import screen_portfolio

df = clean_data(load_raw_data("data/processed/partners_group_data.csv"))
results = screen_portfolio(df, discount=0.15, hurdle_rate=0.12)
print(results[["fund", "strategy", "nav", "forward_irr_pct", "decision"]])
```

---

## Dataset

21 pseudo-funds modeled on Partners Group's publicly disclosed strategy-level data:

| Strategy | Funds | Vintages | Typical TVPI |
|---|---|---|---|
| Private Equity | 6 | 2010–2020 | 1.9–2.2x |
| Infrastructure | 5 | 2010–2020 | 1.5–1.7x |
| Private Debt | 5 | 2010–2020 | 1.3–1.5x |
| Real Estate | 5 | 2010–2020 | 1.4–1.6x |

Capital figures are in CHF billions, calibrated to approximate Partners Group's reported AUM trajectory ($50B → $150B+ over the period). All fund-level data is reconstructed from public disclosures — no proprietary information is used.

---

## Methodology

### Cashflow Convention

```
CF_t = -capital_called_t + distributions_t          (operating years)
CF_T  = -capital_called_T + distributions_T + NAV   (final year)
```

IRR is solved using `numpy_financial.irr` with a `scipy.optimize.brentq` fallback for edge cases. The terminal NAV addition is standard LP-level IRR convention: it treats remaining NAV as a liquidation event at the analysis date.

### NAV Forecast

Residual NAV is distributed over a horizon determined by fund age:

| Fund Age | Exit Horizon |
|---|---|
| < 5 years | 8 years |
| 5–7 years | 5 years |
| ≥ 8 years | 3 years |

Distributions are front-loaded using geometric decay weights (factor = 0.70), consistent with observed PE distribution patterns. Total projected distributions = NAV × exit_multiple (default **1.15×**).

### Secondary Pricing Engine

For a buyer acquiring an LP interest at discount `d` to reported NAV:

```
t = 0:   outflow  = NAV × (1 − d)          # purchase price
t > 0:   inflows  = projected_distributions # from NAV forecast

forward_IRR = IRR([-purchase_price, dist_1, dist_2, ..., dist_n])
```

The `run_discount_sensitivity` function evaluates forward IRR at 0%, 5%, 10%, 15%, 20%, 25%, and 30% discounts. `build_full_sensitivity_matrix` produces a fund × discount grid for portfolio-level analysis.

Decision rule: `forward_IRR ≥ hurdle_rate` → **invest**, else **pass**.

### Assumptions and Limitations

| Assumption | Impact |
|---|---|
| NAV marks taken at face value | May overstate value for stale marks |
| Uniform 1.15× exit multiple across strategies | Infra/Debt likely lower in practice |
| Annual distribution timing | Real schedules are lumpy and unpredictable |
| No fee drag at secondaries fund level | Understates true cost of capital |
| Strategy-level data proxies fund-level behavior | Loses within-strategy dispersion |

---

## Key Results

**Pooled IRR by strategy (full-cycle funds):**

| Strategy | Pooled IRR | Pooled TVPI |
|---|---|---|
| Private Equity | ~15% | ~2.1× |
| Real Estate | ~10% | ~1.6× |
| Infrastructure | ~8% | ~1.6× |
| Private Debt | ~6% | ~1.4× |

**Secondary screening at 15% NAV discount, 12% hurdle:** all active funds (vintage 2016–2020) clear the hurdle. Minimum discount required to clear 12% hurdle is approximately 0% for the youngest cohort given the long distribution horizon.

---

## Generated Outputs

| Chart | Description |
|---|---|
| `01_portfolio_overview.png` | NAV by strategy, fund count by vintage |
| `02_aggregate_cashflows.png` | Annual portfolio cashflows across all funds |
| `03_jcurve.png` | J-curve by fund and by strategy |
| `04_tvpi_dpi_rvpi.png` | Multiple evolution over fund life |
| `05_tvpi_heatmap.png` | TVPI heatmap: fund age × strategy |
| `06_nav_forecast.png` | Projected distribution schedules |
| `07_secondary_pricing.png` | Discount sensitivity + forward IRR heatmap |
| `08_portfolio_screen.png` | Funds passing hurdle rate vs discount level |
| `09_vintage_comparison.png` | Vintage-level TVPI / IRR / DPI comparison |
| `10_strategy_comparison.png` | Strategy-level pooled IRR and TVPI |

CSV tables in `outputs/tables/`: `fund_metrics`, `vintage_metrics`, `strategy_metrics`, `nav_forecast`, `secondary_screen`, `sensitivity_matrix`.

---

## Future Work

- Monte Carlo simulation for exit timing uncertainty
- Mark-to-market haircut modeling (stale NAV adjustment)
- Multi-manager comparison (Blackstone, KKR, EQT)
- Automated PDF parsing pipeline for real annual report ingestion
- Streamlit dashboard for interactive sensitivity analysis
- Beta estimation via regression against public market equivalents (PME)

---

## Dependencies

```
pandas · numpy · numpy-financial · scipy · matplotlib · seaborn · jupyter
```

See `requirements.txt` for pinned versions.
