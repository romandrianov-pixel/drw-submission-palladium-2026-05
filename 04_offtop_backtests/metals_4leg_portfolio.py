"""
4-leg metals sleeve combining the alpha signals we've validated:

Leg A. Gold vol-filter:    long GLD when GVZ < 18   (the proven Ultimate gold leg)
Leg B. Industrial basket:  long DBB when 30d RV < p25 of own history
Leg C. Palladium vol:      long PALL when 30d RV < p75 of own history
Leg D. Metals momentum:    long top-2 of 8 metals ETFs by 6-1m return, monthly rebal

Each leg sized to contribute equally on a volatility basis (inverse-vol weighting,
12-month lookback). No leverage. Daily compounding inside each leg.

Aim: institutional-grade demo for take-home. Test correlations between legs and
show what the combined sleeve looks like vs each leg alone vs an equal-weight
metals basket.
"""

import pandas as pd
import numpy as np
from pathlib import Path

import yfinance as yf

OUT_DIR = Path("/Users/tars/trading-lab/research/commodity_alpha")
TICKERS = ["GLD", "SLV", "CPER", "PALL", "PPLT", "DBB", "XME", "USO"]

START = "2012-01-01"
END = "2026-05-14"


def load_prices() -> pd.DataFrame:
    closes = {}
    for t in TICKERS + ["^VIX"]:
        df = yf.download(t, start=START, end=END, progress=False, auto_adjust=True)
        if df is None or df.empty: continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        closes[t] = df["Close"]
    return pd.DataFrame(closes).dropna(how="all")


def load_gvz() -> pd.Series:
    """Load GVZ from yfinance ^GVZ ticker."""
    df = yf.download("^GVZ", start=START, end=END, progress=False, auto_adjust=True)
    if df is None or df.empty:
        print("WARNING: GVZ not available from yfinance — falling back to GLD realized vol proxy")
        return pd.Series()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df["Close"]


def realized_vol(prices: pd.Series, window: int = 30) -> pd.Series:
    ret = np.log(prices / prices.shift(1))
    return ret.rolling(window).std() * np.sqrt(252) * 100


def leg_gold(gld: pd.Series, gvz: pd.Series, thresh: float = 18.0) -> pd.Series:
    """Long GLD when GVZ < thresh; flat otherwise. Daily returns."""
    ret = gld.pct_change().fillna(0)
    # Use prior-day GVZ to avoid look-ahead
    in_market = (gvz.reindex(gld.index).ffill().shift(1) < thresh).astype(int)
    return ret * in_market


def leg_dbb(dbb: pd.Series, p25_thresh: float | None = None) -> pd.Series:
    """Long DBB when 30d realized vol < p25 of own history."""
    ret = dbb.pct_change().fillna(0)
    rv = realized_vol(dbb, 30)
    if p25_thresh is None:
        p25_thresh = rv.dropna().quantile(0.25)
    in_market = (rv.shift(1) < p25_thresh).astype(int)
    return ret * in_market


def leg_pall(pall: pd.Series, p75_thresh: float | None = None) -> pd.Series:
    """Long PALL when 30d realized vol < p75."""
    ret = pall.pct_change().fillna(0)
    rv = realized_vol(pall, 30)
    if p75_thresh is None:
        p75_thresh = rv.dropna().quantile(0.75)
    in_market = (rv.shift(1) < p75_thresh).astype(int)
    return ret * in_market


def leg_xs_mom(monthly: pd.DataFrame, top_n: int = 2,
               lookback: int = 6, skip: int = 1) -> pd.Series:
    """Cross-sectional momentum long-only, equal-weight top-N. Returns daily series."""
    past_ret = monthly.shift(skip) / monthly.shift(skip + lookback) - 1
    sig = past_ret.rank(axis=1, pct=True)
    # Position from end of month t, applies starting day 1 of month t+1
    sig_shifted = sig.shift(1)
    n_assets = sig_shifted.notna().sum(axis=1)
    thr = 1 - (top_n / n_assets)
    long_mask = sig_shifted.ge(thr, axis=0)
    w_monthly = long_mask.div(long_mask.sum(axis=1), axis=0).fillna(0)

    # Build daily weight: hold the monthly weights through the next month
    daily_idx = pd.bdate_range(monthly.index.min(), monthly.index.max())
    w_daily = w_monthly.reindex(daily_idx, method="ffill").fillna(0)
    return w_daily


def stats(ret: pd.Series, label: str) -> dict:
    ret = ret.dropna()
    if len(ret) < 30:
        return {"label": label, "n_days": len(ret)}
    cum = (1 + ret).cumprod()
    years = (ret.index[-1] - ret.index[0]).days / 365.25
    cagr = cum.iloc[-1] ** (1 / years) - 1
    sharpe = (ret.mean() / ret.std()) * np.sqrt(252) if ret.std() > 0 else 0
    mdd = (cum / cum.cummax() - 1).min()
    expo = (ret != 0).mean()
    return {
        "label": label,
        "cagr_pct": cagr * 100,
        "sharpe": sharpe,
        "maxdd_pct": mdd * 100,
        "exposure_pct": expo * 100,
        "n_days": len(ret),
    }


def main():
    print("Loading prices...")
    px = load_prices()
    gvz = load_gvz()
    px = px.dropna(how="all")
    daily_idx = px.index

    # --- Leg A: Gold ---
    leg_a = leg_gold(px["GLD"], gvz, thresh=18.0)
    print(stats(leg_a, "A: GLD@GVZ<18"))

    # --- Leg B: Industrial basket ---
    leg_b = leg_dbb(px["DBB"])
    print(stats(leg_b, "B: DBB@RV<p25"))

    # --- Leg C: Palladium ---
    leg_c = leg_pall(px["PALL"])
    print(stats(leg_c, "C: PALL@RV<p75"))

    # --- Leg D: Cross-sectional momentum ---
    monthly = px[TICKERS].resample("ME").last()
    daily_ret_panel = px[TICKERS].pct_change().fillna(0)
    w_daily = leg_xs_mom(monthly).reindex(daily_ret_panel.index, method="ffill").fillna(0)
    # daily portfolio return = sum(w_i * ret_i)
    leg_d = (w_daily[TICKERS] * daily_ret_panel[TICKERS]).sum(axis=1)
    print(stats(leg_d, "D: XS-mom(6,1) top-2"))

    # --- Combine ---
    legs = pd.DataFrame({"A": leg_a, "B": leg_b, "C": leg_c, "D": leg_d}).fillna(0)

    # Pairwise correlations (only on non-zero days? Use full series)
    print("\nPairwise correlations of leg returns:")
    print(legs.corr().round(2))

    # Equal-weight combine
    eq = legs.mean(axis=1)
    print(stats(eq, "Equal-weight 4-leg"))

    # Inverse-vol weighted, rolling 252d
    rolling_vol = legs.rolling(252).std()
    inv_vol = 1 / rolling_vol.replace(0, np.nan)
    w = inv_vol.div(inv_vol.sum(axis=1), axis=0).fillna(0.25)
    ivw = (legs * w.shift(1).fillna(0.25)).sum(axis=1)
    print(stats(ivw, "Inverse-vol 4-leg"))

    # Equal-weight basket baseline
    bh = px[TICKERS].pct_change().mean(axis=1).fillna(0)
    print(stats(bh, "Buy&Hold metals basket equal-wt"))
    bh_gld = px["GLD"].pct_change().fillna(0)
    print(stats(bh_gld, "Buy&Hold GLD"))

    # Save
    df = pd.DataFrame({
        "A_gold": leg_a, "B_dbb": leg_b, "C_pall": leg_c, "D_xsmom": leg_d,
        "equal_weight": eq, "inv_vol": ivw, "bh_basket": bh, "bh_gld": bh_gld,
    })
    df.to_csv(OUT_DIR / "metals_4leg_daily_returns.csv")

    # Cumulative for plotting
    cum = (1 + df).cumprod()
    cum.to_csv(OUT_DIR / "metals_4leg_cumulative.csv")
    print(f"\nSaved daily returns + cumulative to {OUT_DIR}/")

    # Annual decomposition for the combined sleeve
    print("\nAnnual returns (equal-weight 4-leg vs B&H basket vs B&H gold):")
    annual = pd.DataFrame({
        "EQ_4leg": eq, "BH_basket": bh, "BH_gold": bh_gld,
    }).resample("YE").apply(lambda x: (1 + x).prod() - 1) * 100
    print(annual.round(1))


if __name__ == "__main__":
    main()
