# Scripts and Data in the Archive — Inventory

All Python scripts use Python 3.11 and standard packages (pandas, numpy, matplotlib, yfinance, reportlab, PIL).

**IMPORTANT — paths and reproducibility.** Most scripts in this archive use absolute paths from the original development environment (`/Users/tars/...`) for both input data and chart output. A reviewer who wants to re-run them will need to edit two constants per script (the input CSV path and the `OUT_DIR` output directory). The bundled CSVs in each folder are the inputs each script expects, under the original folder names. This is a deliberate trade-off: the original development paths are preserved for traceability, in exchange for a small porting step. See per-script notes below for which scripts read which bundled file.

## 01_thesis/ (deliverables only)
- `palladium_part_1_2.pdf` — primary palladium thesis (Part 1 + Part 2 of the assignment)
- `part_3_essay.pdf` — non-finance observation essay (Part 3 of the assignment)

## 02_supporting_palladium/

### Scripts
- `recalc_pa_seasonality_futures.py` — loads the continuous PA futures series and computes monthly compound returns. Reads `data_PA_continuous_daily.csv` bundled in this folder. To run, edit the hardcoded input path at the top to point to `./data_PA_continuous_daily.csv` and set `OUT_DIR` to a writable directory. Outputs `palladium_seasonality.png` (Russian labels) and `palladium_seasonality_en.png` (English) plus a CSV table of monthly means and medians.
- `full_wf_matrix.py` — walk-forward matrix script that produced the 17-strategy x 5-metal performance table cited in the palladium brief Section 5. Expanding-window train/test, threshold trained on prior-year data and applied to following year only. **Input data not bundled** — script references continuous metals data, CFTC ZIP files, and an LME panel that live on the original development machine. Documented here for methodology transparency; for the bundled-data subset see `04_offtop_backtests/`.

### Data
- `data_PA_continuous_daily.csv` — palladium continuous futures, daily OHLCV plus open interest and contract identifier. Construction: back-adjusted, panama-style stitching from individual quarterly contracts (PAH/PAM/PAU/PAZ for March/June/September/December), rolling on the day before first notice / open interest crossover. ~2,358 trading days from December 2016 to May 2026.

### Charts
- `charts/palladium_cost_curve_2026_en.png` — palladium 2026 cost curve with supply-demand balance
- `charts/palladium_seasonality_en.png` — average monthly returns from PA continuous futures, 9-10 observations per month over 2017-2026
- `charts/palladium_positioning_evolution_en.png` — twin-axis open interest and net non-commercial position 2018-2026 (illustrative approximation, not the bundled CFTC source)
- `charts/palladium_strategies_table_en.png` — summary of 7 tested quant strategies as a matplotlib table

## 03_alternative_ideas/
Contains `considered_alternatives.pdf` — short note on copper, tin, and platinum: why these were analyzed in parallel but not pitched as Part 1. No full briefs (copper and tin briefs were removed before submission after identifying internal errors that would not have been worth the time to fix in the available window).

## 04_offtop_backtests/

### Scripts (all walk-forward validated)
- `lme_warrants_predictive.py` — primary script for the LME warrant cancellation signal. Loads daily multi-metal warrant data, computes thresholds and Z-scores, runs walk-forward backtest for each metal. **Input data not bundled** (LME daily panel construction is upstream of this archive). The script is included as methodology evidence; results in the OFFTOP_README PDF are from the original run on a panel that lives on the development machine.
- `metals_4leg_portfolio.py` — supporting construction script for the 4-leg metals portfolio. Self-fetches via `yfinance.download(...)`; needs network and a one-line `OUT_DIR` edit.
- `walk_forward_4leg.py` — walk-forward expanding-window validation of the 4-leg portfolio with proper out-of-sample testing. Self-fetches via yfinance.

### Data
- `PA_continuous_daily.csv` — palladium continuous futures (same as in `02_supporting_palladium/`, duplicated here for self-contained reproduction of the cross-metal context).
- `HG_continuous_daily.csv` — COMEX copper continuous futures.
- `PL_continuous_daily.csv` — NYMEX platinum continuous futures.
- `SI_continuous_daily.csv` — COMEX silver continuous futures.
- `metals_4leg_cumulative.csv` — daily cumulative returns of the 4-leg portfolio per leg and combined.
- `metals_4leg_daily_returns.csv` — daily P&L of each leg, full series.
- `walk_forward_4leg_folds.csv` — fold boundaries for walk-forward validation.
- `walk_forward_4leg_oos_returns.csv` — out-of-sample daily returns per fold.

### Deliverable
- `OFFTOP_README.pdf` — summary of secondary technical findings: LME warrant multi-metal signal table with explicit per-metal vs cross-metal-comparable distinction, methodology, and walk-forward caveats.

## Reproducibility quick-start (with path edits)

```bash
# Edit recalc_pa_seasonality_futures.py: change SRC and OUT_DIR to your paths
cd 02_supporting_palladium
python3 recalc_pa_seasonality_futures.py

# 4-leg portfolio walk-forward (self-fetches via yfinance, needs network)
cd ../04_offtop_backtests
python3 walk_forward_4leg.py
```

For full reproduction of the LME warrant signal across all metals, the upstream daily LME warrant panel construction (~1,985 days, parsed from biweekly LME stock reports) is not bundled in this archive due to size and licensing; the methodology and parsed-output tables in `OFFTOP_README.pdf` document the result.
