# DRW Global Macro Analyst — Take-Home Submission

*Submission date: 19 May 2026*

**Public repository (browsable, markdown + scripts + raw data):** github.com/romandrianov-pixel/drw-submission-palladium-2026-05

## Preamble

My background spans multiple commodity asset classes and proprietary volatility strategies. I currently work on the carbon desk at SEFE (Securing Energy For Europe), with prior experience on the natural gas desk. Before SEFE, I worked as an analyst and trader of volatility — primarily VIX and equity options — for private clients and a family office.

Strategy development has been a continuous side pursuit. My existing core strategy ("Ultimate") is a multi-asset global macro framework anchored in volatility signals and executed via futures on each leg, not ETFs:

- **VIX leg** — short a rebalanced basket of the front-month and second-month VIX futures (VX1 and VX2), weighted to maintain stable constant-maturity exposure through each roll. Composite regime filter gates the leg risk-on only when several factors align: SKEW Z-score on rolling window (tail-risk proxy) plus DXY rate-of-change (dollar momentum) plus RSP vs SPY breadth plus variance risk premium (VIX minus realized vol). Tail hedge in long VIX futures during stress regimes.
- **Gold leg** — vol-gated long GC (gold futures) entry, signal: GVZ (gold-implied vol) in the lower quartile of the historical distribution. Near-zero correlation with the VIX leg on daily returns.
- **Treasury leg** — long-short ZB (Treasury bond futures); long when MOVE-index implied bond vol is low, short when MOVE is elevated above ~100. Adds further orthogonality.

Each leg uses futures rather than ETFs for capital efficiency: zero borrowing cost (margin-based), no ETF expense ratios, and T-bill carry on unposted margin. Tested similar volatility-index logic on silver (SVZ) and oil (OVX) — both have tradeable signal but added too little marginal Sharpe to include in the core book.

The combined 3-leg futures portfolio runs at moderate target leverage (1x to 3x, dynamic, scaled up during drawdowns / anti-fragile) and delivers walk-forward out-of-sample Sharpe around 1.6, CAGR approximately 31 percent, and max drawdown approximately minus 17 percent over the 2010-2026 backtest. The strategy is currently in calibration on Darwinex for external track record (started May 11, 2026). Detailed statistics, equity curves, and code can be shared separately on request — not bundled here to keep this submission focused on the metals work.

Industrial metals were the one major asset class I had never systematically analyzed within my framework. This DRW take-home assignment was the natural occasion to apply the approach (top-down macro + bottom-up fundamentals + quant validation) to a new class.

## Submission structure

This archive contains the following directories:

### 01_thesis/
Primary thesis on **palladium** (PA). My commitment for Part 1 and Part 2 of the assignment.
- `palladium_part_1_2.pdf` — main brief (English)
- `part_3_essay.pdf` — non-finance observation (Part 3 of assignment)

### 02_supporting_palladium/
All scripts, raw data, and charts used in the palladium analysis. Each script is documented in `SCRIPTS.pdf`. All scripts use absolute output paths; edit `OUT_DIR` for your environment.

### 03_alternative_ideas/
`considered_alternatives.pdf` — short note covering three other metals analyzed in parallel (copper, tin, platinum), why each was considered, and why none were submitted as Part 1.

Short version: copper has the strongest quant edge but is not niche and direction aligns with consensus (long, not contrarian); tin fits the niche criterion better than any other LME base metal but its main quant signal needs paid-data validation on pure LME Sn rather than the DBB basket proxy used in the original test; platinum is an interesting Pt-Pd substitution play but the palladium contrarian-against-consensus angle is sharper with a more datable catalyst.

### 04_offtop_backtests/
Walk-forward-validated secondary findings across the broader metals complex. The two backtests included — multi-metal LME warrant cancellation signal and a 4-leg metals portfolio — both use expanding-window train/test methodology. Earlier exploratory parameter sweeps (vol-gating, cross-sectional momentum, gold term-structure) that were in-sample only have been removed from this folder to keep the OOS evidence clean. See `OFFTOP_README.pdf` inside.

## Why palladium is the primary thesis

Palladium meets all three DRW criteria simultaneously:
1. **Niche** — single PGM with bearish consensus inside a precious-metals complex otherwise crowded long. Spec positioning historically low. Mid-tier market depth ($10-15B annual NYMEX notional). Tin is more literally niche, but liquidity is too thin for prop-style sizing.
2. **Shift in outlook over 6-12 months** — Johnson Matthey May 2026 report flipped palladium to surplus for first time after 5 years of deficits. This is the bearish consensus to bet against. Three independent positive triggers can reverse it (US ITC final injury vote mid-June, further Norilsk production downside, gradual Pt-Pd substitution reversal). Asymmetric setup.
3. **Implementable** — NYMEX PA futures provide 5-8K contracts/day of liquidity, supporting reasonable book sizing. Cost-curve floor at $1,100-1,200 limits downside. Single dominant catalyst (ITC vote) has hard calendar date.

Copper has stronger quant edge but is not niche and direction aligns with consensus — fails the "shift in outlook" criterion. Tin has strongest niche fit but liquidity ceiling caps actionable sizing and quant edge requires further validation.

## Approach and data limitations

This submission was prepared exclusively on publicly available free data sources (Trading Economics, Barchart public pages, LBMA fixes from lppm.com, Johnson Matthey PDF, palladium continuous futures, Federal Register filings, CFTC COT reports, Norilsk Nickel investor releases, CME daily bulletins).

The constraint is acknowledged: an institutional setup with paid data (OptionMetrics IvyDB for full options history, Polygon premium for tick-level options data, Wood Mackenzie / CRU for real-time mine cost curves, Orbital Insight / Planet Labs for satellite-derived warehouse and mine activity, IHS Markit Powertrain for vehicle-level substitution analytics, premium maritime tracking for sanctioned PGM cargo flows) would enable additional alpha layers around the same drivers — particularly around options-derived signals (skew, put-call ratio, term structure of volatility), upstream physical intelligence (mine production, vessel routing), and regional dealer premia (NYMEX vs LBMA vs Shanghai vs Tokyo spreads at daily resolution).

## Reproducibility note

Most Python scripts in supporting folders use absolute paths from the development environment for both input data and output charts; a reviewer who wants to re-run them will typically need to edit two constants per script (the input CSV path and `OUT_DIR`). The bundled CSVs are the inputs each script expects. The `walk_forward_4leg.py` and related metals-portfolio scripts self-fetch via `yfinance` and only need a writable `OUT_DIR`. The LME warrant predictive script (`lme_warrants_predictive.py`) references an upstream daily LME panel that is not bundled due to size and licensing; it is included as methodology evidence rather than as a one-click reproduction. Required packages: pandas, numpy, matplotlib, yfinance, reportlab, PIL. Tested with Python 3.11.

## Contact

Roma Andrianov
romandrianov@gmail.com
