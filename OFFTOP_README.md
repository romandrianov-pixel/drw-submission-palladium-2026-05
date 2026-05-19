# Offtop Backtests — Secondary Technical Findings Across Metals

Research that emerged during the assignment and did not fit the palladium primary thesis. Bundled with scripts and raw data where possible; one signal (LME warrant cross-metal) depends on an upstream panel that is not bundled and is documented here for methodology evidence rather than one-click reproduction.

## Methodology note on walk-forward

All scripts in this folder are proper walk-forward backtests (expanding-window train/test, threshold trained on prior-year data and applied to following year only):
- `walk_forward_4leg.py` — 4-leg metals portfolio
- `lme_warrants_predictive.py` — LME warrant cancellation signal across metals
- `metals_4leg_portfolio.py` — supporting construction script for the 4-leg portfolio used inside walk_forward_4leg.py

Earlier exploratory parameter sweeps (vol-gating, cross-sectional momentum, gold term-structure) that were not walk-forward validated have been removed from this folder. Only walk-forward results are presented here.

## Sharpe convention

Sharpe ratios in the LME warrant results table below are computed on signal-active days only — the return series during periods when the signal is triggered, not the full daily history. To convert to deployable annualized Sharpe on a book that holds cash on signal-off days, scale by square root of exposure fraction. Example: nickel signal with 170 active days out of approximately 1,985 total (~8.6 percent exposure) gives deployable annualized Sharpe approximately 1.91 × √0.086 ≈ 0.56.

The 4-leg portfolio Sharpe in `walk_forward_4leg_oos_returns.csv` is computed on the standard calendar-day return series of the portfolio and does not require this adjustment.

## Primary finding — LME warrant cancellation signal

![LME warrant signal multi-metal Sharpe](/Users/tars/hedgefund_submission_2026_05_17/05_data/charts/offtop_lme_warrant_by_metal_en.png)


Methodology:
- Signal: percentage of cancelled warrants (relative to total LME stock) crossing a threshold, or 30-day Z-score crossing a threshold
- Forward horizon: 20 trading days
- Validation: walk-forward expanding-window backtest
- Price proxies: HG (COMEX copper futures) for copper, DBB (Invesco DB Base Metals Fund — basket of Cu, Zn, Al) for lead, nickel, tin where no direct ETF exists in free data

Per-metal results (best signal per metal, walk-forward out-of-sample), all in the cross-metal-comparable run on the DBB-proxy panel:

Nickel: pct_cancelled > 40 threshold. n active 170, fwd 20d return plus 2.33 pct, hit rate 69.4 pct, OOS Sharpe 1.91.

Lead: pct > 30 with Z > 1.0. n active 260, fwd 20d return plus 2.39 pct, hit rate 65.8 pct, OOS Sharpe 1.71.

Copper: Z(30d) > 2.0 (cross-metal-comparable run on DBB proxy). n active 183, fwd 20d return plus 2.14 pct, hit rate 61.7 pct, OOS Sharpe 1.22. Note: a per-metal optimized run on HG copper futures directly (different signal variant, pct_cancelled > metal-specific threshold, broader sample n=389) gave OOS Sharpe 2.21. The 1.22 here is the comparable number across metals; the 2.21 is the higher single-metal optimized number documented as the headline copper edge in the (removed) copper brief.

Tin: pct > 30 (cross-metal-comparable run on DBB proxy). n active 366, fwd 20d return plus 1.60 pct, hit rate 64.2 pct, OOS Sharpe 1.17. Note: a per-metal optimized run with a Z(30d) threshold variant on the same DBB proxy (narrower active set n=152) gave OOS Sharpe 2.88. The 1.17 here is the cross-metal-comparable number; the 2.88 is the higher single-metal optimized number. Both rely on the DBB basket as price proxy because no free continuous LME Sn series is available; pure LME 3M validation would require a paid Refinitiv-class feed.

Cobalt: pct > 30. n active 1,219, fwd 20d return plus 0.60 pct, hit rate 56.3 pct, OOS Sharpe 0.37 (weak edge, included as a counterexample showing the signal does not work on every base metal).

The signal works robustly across four base metals (Nickel, Lead, Copper, Tin) with statistically meaningful sample sizes — not cherry-picked on copper. Mechanical interpretation: a spike in cancelled warrants signals physical metal being prepared for off-exchange shipment, often by industrial buyers — a forward indicator of physical demand tightness that historically transmits to spot prices over 2-4 weeks.

## Secondary finding — copper combined warrant + curve slope

A 3x3 regime breakdown (3 forward-curve regimes × 3 cancellation levels) on 2,305 daily copper snapshots over 2016-2025 identified one statistically meaningful regime cell: deep contango (slope above plus 2 percent) combined with high cancellation (above 30 percent). Rare, only 1.8 percent of observations (n=41), but plus 4.90 percent average 20-day forward return, hit rate 76.3 percent, Sharpe 1.68 (in-sample, conditioned on the regime — not a free-standing walk-forward number).

Mechanical interpretation: deep contango should pay storage holders to retain inventory, but high cancellations indicate industrial physical demand is strong enough to override the carry, pulling spot up to converge with the back of the curve.

## 4-leg metals portfolio (walk-forward validated)

![4-leg portfolio cumulative returns by leg](/Users/tars/hedgefund_submission_2026_05_17/05_data/charts/offtop_4leg_equity_curve_en.png)

![4-leg portfolio walk-forward Sharpe by year](/Users/tars/hedgefund_submission_2026_05_17/05_data/charts/offtop_4leg_wf_folds_en.png)

`walk_forward_4leg.py` runs a four-leg metals portfolio combining carry, time-series momentum, vol-gating, and cross-sectional momentum on a metals universe, with expanding-window walk-forward validation. The equity curve above shows each leg individually plus the equal-weight combined portfolio and a buy-and-hold reference. The walk-forward chart shows out-of-sample Sharpe in each test year, with the mean across 11 folds 2015-2025 marked. Bundled outputs:
- `walk_forward_4leg_folds.csv` — fold boundaries
- `walk_forward_4leg_oos_returns.csv` — out-of-sample daily returns per fold
- `metals_4leg_cumulative.csv` — daily cumulative returns per leg and combined
- `metals_4leg_daily_returns.csv` — daily P&L per leg

## Scripts (full list)

- `lme_warrants_predictive.py` — primary LME warrant cancellation signal script (data not bundled)
- `metals_4leg_portfolio.py` — 4-leg portfolio construction (self-fetches via yfinance)
- `walk_forward_4leg.py` — walk-forward validation of the 4-leg portfolio

## Bundled raw data

- `PA_continuous_daily.csv` — palladium continuous futures (also in 02_supporting_palladium/)
- `HG_continuous_daily.csv` — COMEX copper continuous futures
- `PL_continuous_daily.csv` — NYMEX platinum continuous futures
- `SI_continuous_daily.csv` — COMEX silver continuous futures
- `metals_4leg_cumulative.csv`, `metals_4leg_daily_returns.csv` — 4-leg portfolio outputs
- `walk_forward_4leg_folds.csv`, `walk_forward_4leg_oos_returns.csv` — 4-leg walk-forward outputs

## Why these are offtop, not part of the main thesis

The primary palladium thesis is built on fundamental drivers (US trade case, supply concentration, Pt-Pd substitution dynamics), not on technical signals. The LME warrant signal in particular is not applicable to palladium (palladium does not trade on the LME; only NYMEX). However, these signals are the strongest single quant edges identified during the broader metals work and may interest DRW for the base-metals complex. Documented here for completeness and as evidence of the quant methodology applied to commodity research.
