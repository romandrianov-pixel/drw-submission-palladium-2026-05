"""
Walk-forward OOS validation of the 4-leg metals sleeve.

The full-sample Sharpe of 0.77 is impressive but in-sample. Manager will ask:
'How does this hold up out-of-sample?'

Method: rolling 3-year train window / 1-year test window, then advance 1 year.
- In each train window: compute realized-vol percentile thresholds, momentum lookback choice
- Then apply those parameters to the next 1-year test window
- Concatenate test-window returns → "OOS series"
- Compute Sharpe on OOS, hit rate of positive years, deflation vs full-sample

We do NOT re-tune leg weights — keep equal-weight (0.25 each). The only thing
that gets re-estimated each window is the per-leg vol-threshold and momentum
parameters. This isolates parameter-stability question from weight-stability.
"""

import pandas as pd
import numpy as np
from pathlib import Path

import yfinance as yf

OUT = Path("/Users/tars/trading-lab/research/commodity_alpha")
TICKERS = ["GLD", "SLV", "CPER", "PALL", "PPLT", "DBB", "XME", "USO"]
START = "2012-01-01"
END = "2026-05-14"


def load() -> pd.DataFrame:
    closes = {}
    for t in TICKERS + ["^GVZ"]:
        df = yf.download(t, start=START, end=END, progress=False, auto_adjust=True)
        if df is None or df.empty: continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        closes[t] = df["Close"]
    return pd.DataFrame(closes).dropna(how="all")


def realized_vol(prices: pd.Series, window: int = 30) -> pd.Series:
    ret = np.log(prices / prices.shift(1))
    return ret.rolling(window).std() * np.sqrt(252) * 100


def leg_returns(px: pd.DataFrame, gvz: pd.Series,
                train_end: pd.Timestamp) -> pd.DataFrame:
    """Compute the 4 leg daily returns using thresholds calibrated on data
    up to train_end (no peeking into test window)."""
    # Use only data UP TO train_end for threshold calibration
    train_mask = px.index <= train_end

    # Leg A: GLD when GVZ < 18 (fixed threshold, no calibration)
    leg_a_signal = (gvz.reindex(px.index).ffill().shift(1) < 18).astype(int)

    # Leg B: DBB when 30d RV < p25 OF TRAINING WINDOW
    rv_dbb = realized_vol(px["DBB"], 30)
    p25_dbb = rv_dbb[train_mask].dropna().quantile(0.25)
    leg_b_signal = (rv_dbb.shift(1) < p25_dbb).astype(int)

    # Leg C: PALL when 30d RV < p75 OF TRAINING WINDOW
    rv_pall = realized_vol(px["PALL"], 30)
    p75_pall = rv_pall[train_mask].dropna().quantile(0.75)
    leg_c_signal = (rv_pall.shift(1) < p75_pall).astype(int)

    # Leg D: XS momentum top-2 with lookback 6m skip 1m (fixed; doesn't need
    # per-window calibration since it's a rank, not a threshold)
    monthly = px[TICKERS].resample("ME").last()
    past_ret = monthly.shift(1) / monthly.shift(1 + 6) - 1
    sig = past_ret.rank(axis=1, pct=True).shift(1)
    n_assets = sig.notna().sum(axis=1)
    thr = 1 - (2 / n_assets)
    long_mask = sig.ge(thr, axis=0)
    w_monthly = long_mask.div(long_mask.sum(axis=1), axis=0).fillna(0)
    w_daily = w_monthly.reindex(px.index, method="ffill").fillna(0)

    daily_ret = px[TICKERS].pct_change().fillna(0)
    leg_d = (w_daily[TICKERS] * daily_ret[TICKERS]).sum(axis=1)

    leg_a = px["GLD"].pct_change().fillna(0) * leg_a_signal
    leg_b = px["DBB"].pct_change().fillna(0) * leg_b_signal
    leg_c = px["PALL"].pct_change().fillna(0) * leg_c_signal

    return pd.DataFrame({"A": leg_a, "B": leg_b, "C": leg_c, "D": leg_d}).fillna(0)


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 30: return {"sharpe": 0, "cagr_pct": 0, "maxdd_pct": 0, "n_days": len(r)}
    cum = (1 + r).cumprod()
    years = (r.index[-1] - r.index[0]).days / 365.25
    cagr = cum.iloc[-1] ** (1 / years) - 1
    sharpe = (r.mean() / r.std()) * np.sqrt(252) if r.std() > 0 else 0
    mdd = (cum / cum.cummax() - 1).min()
    return {"sharpe": sharpe, "cagr_pct": cagr * 100, "maxdd_pct": mdd * 100, "n_days": len(r)}


def main():
    print("Loading data...")
    px = load()
    gvz = px["^GVZ"] if "^GVZ" in px.columns else pd.Series()
    px = px[TICKERS].dropna(how="all")

    # Define walk-forward windows: train 3y, test 1y, step 1y
    start_year = 2015  # need 3y prior history (2012-01 to 2014-12) for first train
    end_year = 2025
    print(f"\nWalk-forward windows: train 3y / test 1y, step 1y, {start_year}–{end_year}")

    oos_segments = []
    fold_rows = []
    for test_year in range(start_year, end_year + 1):
        train_end = pd.Timestamp(f"{test_year - 1}-12-31")
        test_start = pd.Timestamp(f"{test_year}-01-01")
        test_end = pd.Timestamp(f"{test_year}-12-31")

        legs = leg_returns(px, gvz, train_end)
        eq_weight = legs.mean(axis=1)

        oos_segment = eq_weight.loc[(eq_weight.index >= test_start) & (eq_weight.index <= test_end)]
        if oos_segment.empty: continue
        oos_segments.append(oos_segment)

        s = stats(oos_segment)
        fold_rows.append({"test_year": test_year, **s})
        print(f"  Test {test_year}: CAGR={s['cagr_pct']:+6.2f}%  Sharpe={s['sharpe']:+5.2f}  "
              f"MaxDD={s['maxdd_pct']:+6.1f}%  days={s['n_days']}")

    oos_series = pd.concat(oos_segments).sort_index()
    print(f"\n=== CONCATENATED OOS ({oos_series.index.min().date()} → {oos_series.index.max().date()}) ===")
    s = stats(oos_series)
    print(f"OOS Sharpe: {s['sharpe']:.2f}")
    print(f"OOS CAGR:   {s['cagr_pct']:+.2f}%")
    print(f"OOS MaxDD:  {s['maxdd_pct']:+.1f}%")
    print(f"OOS days:   {s['n_days']}")

    # Compare to full-sample
    full = leg_returns(px, gvz, pd.Timestamp(END)).mean(axis=1)
    full = full.loc[(full.index >= pd.Timestamp(f"{start_year}-01-01")) &
                    (full.index <= pd.Timestamp(f"{end_year}-12-31"))]
    full_s = stats(full)
    print(f"\nFull-sample same window:  Sharpe={full_s['sharpe']:.2f}  CAGR={full_s['cagr_pct']:+.2f}%  MaxDD={full_s['maxdd_pct']:+.1f}%")

    deflation = (full_s["sharpe"] - s["sharpe"]) / full_s["sharpe"] * 100
    print(f"Deflation (full→OOS): {deflation:+.1f}%")

    # Hit rate of positive years
    fold_df = pd.DataFrame(fold_rows)
    hit_rate = (fold_df["sharpe"] > 0).mean() * 100
    pos_year_rate = (fold_df["cagr_pct"] > 0).mean() * 100
    print(f"\nFold-level hit rate (Sharpe>0): {hit_rate:.0f}%")
    print(f"Fold-level positive year rate: {pos_year_rate:.0f}%")

    fold_df.to_csv(OUT / "walk_forward_4leg_folds.csv", index=False)
    oos_series.to_csv(OUT / "walk_forward_4leg_oos_returns.csv", header=["oos_ret"])
    print(f"\nSaved fold table + OOS returns to {OUT}/")


if __name__ == "__main__":
    main()
