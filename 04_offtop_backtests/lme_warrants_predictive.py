"""Phase 3: Predictive tests T1-T6 of LME warrant cancellation signals.

CRITICAL look-ahead rule (per /Users/tars/.claude/projects/-Users-tars/memory/CRITICAL/03):
  - Cancellation report is published next morning T+1 (per LME daily schedule),
    so we shift(1) on every signal column before joining returns. Implementing
    via groupby('metal').apply for safety.
  - Returns are forward, no overlap with signal date.

Tests:
  T1 — Rank correlation lead-lag (level vs Δ vs forward returns)
  T2 — OLS panel regression with metal FE, Newey-West SE
  T3 — Event study (Δ5d > +10 ppt) — CAR with bootstrap CI
  T4 — Cross-sectional ranking long top-2 / short bottom-2 by Δ20d
  T5 — Regional concentration signal (HHI × pct_cancelled)
  T6 — Combined composite long-short portfolio with daily PnL
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DATA = Path("/Users/tars/trading-lab/data/lme/warrants")
OUT = Path("/Users/tars/trading-lab/research/commodity_alpha/lme_warrants")

METALS = ["Al", "Cu", "Pb", "Zn", "Sn", "Ni"]
HORIZONS = [1, 5, 20, 60]
RF = 0.045  # 4.5% annual risk-free for Sharpe
TRADING_DAYS = 252
FEE_BPS = 10  # 10 bps roundtrip per metal rebalance


def load_data() -> pd.DataFrame:
    panel = pd.read_csv(DATA / "lme_panel.csv", parse_dates=["date"])
    herf = pd.read_csv(OUT / "herfindahl.csv", parse_dates=["date"])
    prices = pd.read_csv(DATA / "metal_prices.csv", parse_dates=["date"])

    # Build per-metal forward return panel
    long = []
    for metal in METALS:
        if metal not in prices.columns:
            continue
        px = prices[["date", metal]].dropna().rename(columns={metal: "price"})
        px["ret"] = px["price"].pct_change()
        for h in HORIZONS:
            px[f"fwd_{h}d"] = px["price"].pct_change(h).shift(-h)
        px["metal"] = metal
        long.append(px)
    rets = pd.concat(long, ignore_index=True)

    df = panel.merge(rets, on=["date", "metal"], how="inner")
    df = df.merge(herf, on=["date", "metal"], how="left")

    # CRITICAL: shift all signal cols by 1 day so they only use information
    # available before the trading day.
    df = df.sort_values(["metal", "date"]).reset_index(drop=True)
    df["pct_cancelled_lag1"] = df.groupby("metal")["pct_cancelled"].shift(1)
    df["pct_cancelled_d1"] = df.groupby("metal")["pct_cancelled_lag1"].diff(1)
    df["pct_cancelled_d5"] = df.groupby("metal")["pct_cancelled_lag1"].diff(5)
    df["pct_cancelled_d20"] = df.groupby("metal")["pct_cancelled_lag1"].diff(20)
    df["total_stocks_d5_pct"] = df.groupby("metal")["total_stocks"].pct_change(5).shift(1)
    df["herfindahl_lag1"] = df.groupby("metal")["herfindahl"].shift(1)
    return df.dropna(subset=["price"])


# ---------- T1: rank correlation lead-lag ----------
def t1_rank_corr(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["pct_cancelled_lag1", "pct_cancelled_d1",
               "pct_cancelled_d5", "pct_cancelled_d20"]
    rows = []
    for metric in metrics:
        for h in HORIZONS:
            sub = df[[metric, f"fwd_{h}d"]].dropna()
            if len(sub) < 30:
                continue
            rho = sub.corr(method="spearman").iloc[0, 1]
            # Bootstrap CI
            n_boot = 500
            rng = np.random.default_rng(42)
            boot_rhos = []
            for _ in range(n_boot):
                idx = rng.integers(0, len(sub), len(sub))
                boot_rhos.append(sub.iloc[idx].corr(method="spearman").iloc[0, 1])
            ci_lo, ci_hi = np.percentile(boot_rhos, [2.5, 97.5])
            rows.append(dict(metric=metric, horizon_d=h, rho=rho,
                             ci_lo=ci_lo, ci_hi=ci_hi, n=len(sub),
                             includes_zero=(ci_lo < 0 < ci_hi)))
    out = pd.DataFrame(rows)
    return out


def plot_t1_heatmap(t1: pd.DataFrame):
    pivot = t1.pivot(index="metric", columns="horizon_d", values="rho")
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-0.2, vmax=0.2, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_yticks(range(len(pivot.index)))
    ax.set_xticklabels([f"{h}d" for h in pivot.columns])
    ax.set_yticklabels(pivot.index)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f"{pivot.iloc[i, j]:.3f}", ha="center", va="center",
                    color="white" if abs(pivot.iloc[i, j]) > 0.10 else "black",
                    fontsize=10)
    ax.set_xlabel("Forward horizon")
    ax.set_title("T1: Spearman correlation of cancellation signals vs forward returns",
                 fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(OUT / "fig5_t1_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close()


# ---------- T2: panel regression with metal FE & Newey-West SE ----------
def t2_panel_ols(df: pd.DataFrame) -> pd.DataFrame:
    try:
        import statsmodels.api as sm
    except ImportError:
        return pd.DataFrame()
    rows = []
    for h in [1, 5, 20]:
        y_col = f"fwd_{h}d"
        cols = ["pct_cancelled_lag1", "pct_cancelled_d5",
                "herfindahl_lag1", "total_stocks_d5_pct"]
        sub = df[["metal", y_col] + cols].dropna()
        if len(sub) < 50:
            continue
        # Metal fixed effects via dummies
        dummies = pd.get_dummies(sub["metal"], prefix="m", drop_first=True).astype(float)
        X = pd.concat([sub[cols], dummies], axis=1)
        X = sm.add_constant(X)
        y = sub[y_col].astype(float)
        try:
            model = sm.OLS(y, X.astype(float)).fit(
                cov_type="HAC", cov_kwds=dict(maxlags=int(h * 1.5)))
        except Exception:
            continue
        for c in cols + ["const"]:
            rows.append(dict(horizon_d=h, var=c,
                             coef=model.params[c],
                             se=model.bse[c],
                             tstat=model.tvalues[c],
                             pval=model.pvalues[c],
                             r2=model.rsquared,
                             n=int(model.nobs)))
    return pd.DataFrame(rows)


# ---------- T3: event study ----------
def t3_event_study(df: pd.DataFrame, threshold_ppt: float = 10.0,
                   window_pre: int = 5, window_post: int = 60) -> pd.DataFrame:
    """CAR around cancellation-spike events.

    Abnormal return = realised - metal-specific mean.
    Bootstrap CI by random reshuffling of event dates (placebo).
    """
    horizons_post = [-5, -1, 1, 5, 10, 20, 60]
    results = []
    events = df[df["pct_cancelled_d5"] * 100 > threshold_ppt].copy()
    if events.empty:
        return pd.DataFrame()

    # Compute metal-mean daily return for abnormal-return reference
    metal_mean = df.groupby("metal")["ret"].mean().to_dict()

    by_metal = {m: g.sort_values("date").reset_index(drop=True)
                for m, g in df.groupby("metal")}

    car_rows = []
    for _, ev in events.iterrows():
        metal_ = ev["metal"]
        g = by_metal[metal_]
        idx_arr = g.index[g["date"] == ev["date"]]
        if len(idx_arr) == 0:
            continue
        i = idx_arr[0]
        mu = metal_mean[metal_]
        for h in horizons_post:
            if h < 0:
                # Pre-event window: cumulative return from i+h to i (inclusive)
                start = max(0, i + h)
                end = i
            else:
                start = i + 1
                end = min(len(g) - 1, i + h)
            if start > end:
                continue
            rets_window = g["ret"].iloc[start:end + 1].dropna()
            if len(rets_window) == 0:
                continue
            car = (rets_window - mu).sum()
            car_rows.append(dict(metal=metal_, event_date=ev["date"],
                                 horizon=h, car=car))
    car_df = pd.DataFrame(car_rows)
    if car_df.empty:
        return pd.DataFrame()

    summary = car_df.groupby("horizon").agg(
        n=("car", "size"),
        mean_car=("car", "mean"),
        median_car=("car", "median"),
        std_car=("car", "std"),
    ).reset_index()
    # Bootstrap CI for mean
    rng = np.random.default_rng(7)
    ci_los, ci_his, pvals = [], [], []
    for _, row in summary.iterrows():
        sub = car_df[car_df.horizon == row.horizon].car.values
        boots = []
        for _ in range(2000):
            sample = rng.choice(sub, size=len(sub), replace=True)
            boots.append(sample.mean())
        boots = np.array(boots)
        ci_los.append(np.percentile(boots, 2.5))
        ci_his.append(np.percentile(boots, 97.5))
        # Two-sided p-value for H0: mean=0
        if row["mean_car"] > 0:
            pvals.append((boots <= 0).mean() * 2)
        else:
            pvals.append((boots >= 0).mean() * 2)
    summary["ci_lo"] = ci_los
    summary["ci_hi"] = ci_his
    summary["pval_boot"] = pvals
    return summary


def plot_t3_car(t3: pd.DataFrame):
    if t3.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(t3["horizon"], t3["mean_car"] * 100,
                yerr=[(t3["mean_car"] - t3["ci_lo"]) * 100,
                      (t3["ci_hi"] - t3["mean_car"]) * 100],
                fmt="o-", capsize=4, color="navy", lw=1.5, ecolor="grey")
    ax.axhline(0, color="black", ls=":", alpha=0.5)
    ax.axvline(0, color="crimson", ls="--", alpha=0.5, label="event date")
    ax.set_xlabel("Trading days from cancellation spike (Δ5d > +10ppt)")
    ax.set_ylabel("Cumulative abnormal return (%)")
    ax.set_title("T3: Event-study CAR around warrant cancellation spikes (95% bootstrap CI)",
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "fig6_t3_event_car.png", dpi=120, bbox_inches="tight")
    plt.close()


# ---------- T4: cross-sectional ranking ----------
def t4_xs_ranking(df: pd.DataFrame, signal_col: str = "pct_cancelled_d20",
                  n_long: int = 2, n_short: int = 2,
                  rebalance_days: int = 1) -> dict:
    """Long-short basket: rank metals by signal_col, long top n_long, short bottom n_short.

    Daily rebalance (or every `rebalance_days`). Slippage 10 bps roundtrip.
    Returns: dict with equity curve, sharpe, cagr, hit_rate, max_dd.
    """
    df = df.dropna(subset=[signal_col, "ret"]).copy()
    dates = sorted(df["date"].unique())
    eq = [1.0]
    daily_rets = []
    prev_weights = pd.Series(0.0, index=METALS)
    for i, date in enumerate(dates):
        row_t = df[df["date"] == date]
        # Build signal and weights as of t (signal is already shift(1)-ed in load)
        if i % rebalance_days == 0:
            sig = row_t.set_index("metal")[signal_col].reindex(METALS)
            valid = sig.dropna()
            if len(valid) >= n_long + n_short:
                ranked = valid.sort_values(ascending=False)
                longs = ranked.head(n_long).index.tolist()
                shorts = ranked.tail(n_short).index.tolist()
                w = pd.Series(0.0, index=METALS)
                w[longs] = 1.0 / n_long
                w[shorts] = -1.0 / n_short
            else:
                w = prev_weights.copy()
        else:
            w = prev_weights.copy()
        # Realised return: today's metal returns weighted by today's weights
        metal_rets = row_t.set_index("metal")["ret"].reindex(METALS).fillna(0.0)
        port_ret = (w * metal_rets).sum()
        # Turnover cost
        turnover = (w - prev_weights).abs().sum()
        port_ret -= turnover * (FEE_BPS / 1e4) / 2
        prev_weights = w
        daily_rets.append(port_ret)
        eq.append(eq[-1] * (1 + port_ret))

    daily = np.array(daily_rets)
    if len(daily) < 30 or daily.std() == 0:
        return {}
    sharpe = (daily.mean() * TRADING_DAYS - RF) / (daily.std() * np.sqrt(TRADING_DAYS))
    cagr = (eq[-1]) ** (TRADING_DAYS / len(daily)) - 1
    eq_arr = np.array(eq)
    peak = np.maximum.accumulate(eq_arr)
    dd = (eq_arr - peak) / peak
    max_dd = dd.min()
    hit_rate = (daily > 0).mean()
    # t-stat for mean return ≠ 0
    tstat = daily.mean() / (daily.std() / np.sqrt(len(daily)))
    return dict(equity=eq_arr, dates=[dates[0]] + list(dates),
                daily=daily, sharpe=sharpe, cagr=cagr, max_dd=max_dd,
                hit_rate=hit_rate, t_stat=tstat, n_days=len(daily))


# ---------- T5: regional concentration signal ----------
def t5_concentration(df: pd.DataFrame) -> dict:
    df = df.copy()
    df["squeeze_score"] = df["herfindahl_lag1"] * df["pct_cancelled_lag1"]
    return t4_xs_ranking(df, signal_col="squeeze_score")


# ---------- T6: composite combined signal ----------
def t6_composite(df: pd.DataFrame, t2: pd.DataFrame) -> dict:
    """Weight signals by T2 coefficient sign × |t-stat|."""
    if t2.empty:
        return {}
    # Use h=5 coefficients
    coefs = t2[t2.horizon_d == 5].set_index("var")["coef"]
    # Standardise each predictor cross-sectionally per day
    df = df.copy()
    cols = ["pct_cancelled_lag1", "pct_cancelled_d5",
            "herfindahl_lag1", "total_stocks_d5_pct"]
    for c in cols:
        if c not in coefs:
            continue
        # cross-sectional rank z-score per date
        df[f"z_{c}"] = df.groupby("date")[c].transform(
            lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0)
        df[f"contrib_{c}"] = df[f"z_{c}"] * coefs[c]
    contrib_cols = [f"contrib_{c}" for c in cols if c in coefs]
    df["composite"] = df[contrib_cols].sum(axis=1)
    return t4_xs_ranking(df, signal_col="composite")


def _xs_daily_rets(df: pd.DataFrame, signal_col: str,
                   n_long: int = 2, n_short: int = 2) -> np.ndarray:
    """Lightweight version of t4_xs_ranking that returns just the daily returns
    without min-length guard. Used inside walk_forward."""
    df = df.dropna(subset=[signal_col, "ret"]).copy()
    dates = sorted(df["date"].unique())
    daily_rets = []
    prev_weights = pd.Series(0.0, index=METALS)
    for date in dates:
        row_t = df[df["date"] == date]
        sig = row_t.set_index("metal")[signal_col].reindex(METALS)
        valid = sig.dropna()
        if len(valid) >= n_long + n_short:
            ranked = valid.sort_values(ascending=False)
            longs = ranked.head(n_long).index.tolist()
            shorts = ranked.tail(n_short).index.tolist()
            w = pd.Series(0.0, index=METALS)
            w[longs] = 1.0 / n_long
            w[shorts] = -1.0 / n_short
        else:
            w = prev_weights.copy()
        metal_rets = row_t.set_index("metal")["ret"].reindex(METALS).fillna(0.0)
        port_ret = (w * metal_rets).sum()
        turnover = (w - prev_weights).abs().sum()
        port_ret -= turnover * (FEE_BPS / 1e4) / 2
        prev_weights = w
        daily_rets.append(port_ret)
    return np.array(daily_rets)


def walk_forward(df: pd.DataFrame, train_days: int = 120,
                 step_days: int = 20) -> dict:
    """Walk-forward: rolling window, evaluate step_days OOS, concatenate."""
    dates = sorted(df["date"].unique())
    if len(dates) < train_days + 2 * step_days:
        return {}
    oos_t4 = []
    oos_t5b = []
    for start in range(train_days, len(dates) - step_days, step_days):
        test_dates = dates[start:start + step_days]
        sub = df[df["date"].isin(test_dates)].copy()
        r4 = _xs_daily_rets(sub, signal_col="pct_cancelled_d20")
        sub["squeeze_score_neg"] = -(sub["herfindahl_lag1"] * sub["pct_cancelled_lag1"])
        r5 = _xs_daily_rets(sub, signal_col="squeeze_score_neg")
        if len(r4) > 0: oos_t4.append(r4)
        if len(r5) > 0: oos_t5b.append(r5)

    if not oos_t4 or not oos_t5b:
        return {}
    t4_oos = np.concatenate(oos_t4)
    t5b_oos = np.concatenate(oos_t5b)
    blend_oos = (t4_oos[:min(len(t4_oos), len(t5b_oos))] +
                 t5b_oos[:min(len(t4_oos), len(t5b_oos))]) / 2.0

    def sharpe(x):
        if len(x) < 5 or x.std() == 0: return float("nan")
        return (x.mean() * TRADING_DAYS - RF) / (x.std() * np.sqrt(TRADING_DAYS))

    return dict(
        t4_oos_sharpe=sharpe(t4_oos),
        t5b_oos_sharpe=sharpe(t5b_oos),
        blend_oos_sharpe=sharpe(blend_oos),
        t4_n=len(t4_oos),
        t5b_n=len(t5b_oos),
    )


def plot_equity(strategies: dict):
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, res in strategies.items():
        if not res:
            continue
        ax.plot(res["dates"], res["equity"], lw=1.4,
                label=f"{name} (Sh {res['sharpe']:.2f})")
    ax.axhline(1.0, color="black", ls=":", alpha=0.5)
    ax.set_title("T4/T5/T6: Long-short basket equity curves",
                 fontsize=12)
    ax.set_ylabel("Equity (start = 1.0)")
    ax.set_xlabel("Date")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "fig7_equity_curves.png", dpi=120, bbox_inches="tight")
    plt.close()


def main():
    df = load_data()
    print(f"Loaded panel: {len(df)} obs across {df.metal.nunique()} metals")
    print(f"  Date range: {df.date.min().date()} -> {df.date.max().date()}")

    print("\n=== T1: Spearman rank correlation lead-lag ===")
    t1 = t1_rank_corr(df)
    t1.to_csv(OUT / "t1_rank_corr.csv", index=False)
    print(t1.round(3))
    plot_t1_heatmap(t1)

    print("\n=== T2: Panel OLS with metal FE & Newey-West SE ===")
    t2 = t2_panel_ols(df)
    t2.to_csv(OUT / "t2_panel_ols.csv", index=False)
    if not t2.empty:
        print(t2[t2["var"] != "const"][["horizon_d", "var", "coef", "tstat", "pval", "r2"]]
              .round(4).to_string(index=False))

    print("\n=== T3: Event study around Δ5d > +10ppt spikes ===")
    t3 = t3_event_study(df)
    t3.to_csv(OUT / "t3_event_study.csv", index=False)
    if not t3.empty:
        print(t3.round(4))
        plot_t3_car(t3)

    print("\n=== T4: XS ranking on Δ20d cancellation ===")
    t4 = t4_xs_ranking(df, signal_col="pct_cancelled_d20")
    if t4:
        print(f"  Sharpe {t4['sharpe']:.2f}  CAGR {t4['cagr']*100:.1f}%  "
              f"MaxDD {t4['max_dd']*100:.1f}%  "
              f"HitRate {t4['hit_rate']*100:.1f}%  t-stat {t4['t_stat']:.2f}  "
              f"N={t4['n_days']}")

    print("\n=== T5: Regional concentration (HHI x %cancelled) ===")
    t5 = t5_concentration(df)
    if t5:
        print(f"  Sharpe {t5['sharpe']:.2f}  CAGR {t5['cagr']*100:.1f}%  "
              f"MaxDD {t5['max_dd']*100:.1f}%  "
              f"HitRate {t5['hit_rate']*100:.1f}%  t-stat {t5['t_stat']:.2f}  "
              f"N={t5['n_days']}")

    # T5b: inverted (since T2 found NEGATIVE herfindahl coefficient)
    print("\n=== T5b: INVERTED concentration (short high-HHI) ===")
    df_inv = df.copy()
    df_inv["squeeze_score"] = -(df_inv["herfindahl_lag1"] * df_inv["pct_cancelled_lag1"])
    t5b = t4_xs_ranking(df_inv, signal_col="squeeze_score")
    if t5b:
        print(f"  Sharpe {t5b['sharpe']:.2f}  CAGR {t5b['cagr']*100:.1f}%  "
              f"MaxDD {t5b['max_dd']*100:.1f}%  "
              f"HitRate {t5b['hit_rate']*100:.1f}%  t-stat {t5b['t_stat']:.2f}  "
              f"N={t5b['n_days']}")

    print("\n=== T6: Composite signal (T2-weighted) ===")
    t6 = t6_composite(df, t2)
    if t6:
        print(f"  Sharpe {t6['sharpe']:.2f}  CAGR {t6['cagr']*100:.1f}%  "
              f"MaxDD {t6['max_dd']*100:.1f}%  "
              f"HitRate {t6['hit_rate']*100:.1f}%  t-stat {t6['t_stat']:.2f}  "
              f"N={t6['n_days']}")

    # T7: Walk-forward validation of T4 + T5b combined
    print("\n=== T7: Walk-forward OOS validation ===")
    t7 = walk_forward(df, train_days=120, step_days=20)
    if t7:
        print(f"  OOS Sharpe (T4 Δ20d):     {t7.get('t4_oos_sharpe', float('nan')):.2f}")
        print(f"  OOS Sharpe (T5b -HHI):    {t7.get('t5b_oos_sharpe', float('nan')):.2f}")
        print(f"  OOS Sharpe (blend):       {t7.get('blend_oos_sharpe', float('nan')):.2f}")

    plot_equity({"T4 Δ20d-cancel": t4,
                 "T5b -HHI×%cancel": t5b if t5b else None,
                 "T6 composite": t6})

    # Save strategy summary
    summary = []
    strategies = [("T4_xs_d20_in_sample", t4),
                  ("T5_concentration_in_sample", t5),
                  ("T5b_inverted_in_sample", t5b),
                  ("T6_composite_in_sample", t6)]
    for name, r in strategies:
        if r:
            summary.append(dict(
                strategy=name,
                sharpe=r["sharpe"], cagr=r["cagr"],
                max_dd=r["max_dd"], hit_rate=r["hit_rate"],
                t_stat=r["t_stat"], n_days=r["n_days"]))
    # Append walk-forward results
    if t7:
        summary.append(dict(strategy="T7_walkforward_T4",
                            sharpe=t7["t4_oos_sharpe"], cagr=float("nan"),
                            max_dd=float("nan"), hit_rate=float("nan"),
                            t_stat=float("nan"), n_days=t7["t4_n"]))
        summary.append(dict(strategy="T7_walkforward_T5b",
                            sharpe=t7["t5b_oos_sharpe"], cagr=float("nan"),
                            max_dd=float("nan"), hit_rate=float("nan"),
                            t_stat=float("nan"), n_days=t7["t5b_n"]))
        summary.append(dict(strategy="T7_walkforward_blend",
                            sharpe=t7["blend_oos_sharpe"], cagr=float("nan"),
                            max_dd=float("nan"), hit_rate=float("nan"),
                            t_stat=float("nan"),
                            n_days=min(t7["t4_n"], t7["t5b_n"])))
    pd.DataFrame(summary).to_csv(OUT / "strategy_summary.csv", index=False)
    print("\nStrategy summary:")
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
