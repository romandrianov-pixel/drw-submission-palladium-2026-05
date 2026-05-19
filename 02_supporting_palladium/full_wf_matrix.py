"""
PROPER EXPANDING-WINDOW WALK-FORWARD on ALL strategies × ALL metals.

For each strategy:
  - Train: years 0 to Y-1 → pick best threshold from candidate set
  - Test:  year Y only → apply that threshold
  - Concatenate all OOS years → final OOS Sharpe

Reports: IS Sharpe (parameter mined full sample) | OOS Sharpe (true WF) | Deflation
This is what we SHOULD have done from the start.
"""
import pandas as pd
import numpy as np
import zipfile
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# Load all data
# ============================================================
PRICE_PATHS = {
    "HG": "/Users/tars/trading-lab/data/barchart_refined/metals/HG_continuous_daily.csv",
    "SI": "/Users/tars/trading-lab/data/barchart_refined/metals/SI_continuous_daily.csv",
    "GC": "/Users/tars/trading-lab/data/gold_futures/gc_continuous_1h.csv",
    "PL": "/Users/tars/trading-lab/data/barchart_refined/metals/PL_continuous_daily.csv",
    "PA": "/Users/tars/trading-lab/data/barchart_refined/metals/PA_continuous_daily.csv",
}

def load_price(path):
    df = pd.read_csv(path)
    dt = "Date" if "Date" in df.columns else ("date" if "date" in df.columns else "datetime")
    px = "Close" if "Close" in df.columns else "close"
    df[dt] = pd.to_datetime(df[dt])
    df = df.sort_values(dt).set_index(dt)
    if path.endswith("_1h.csv"):
        df = df[px].resample("D").last().dropna().to_frame(px)
    df["ret"] = df[px].pct_change(fill_method=None)
    return df.dropna(subset=["ret"])[[px, "ret"]].rename(columns={px: "px"})

prices = {m: load_price(p) for m, p in PRICE_PATHS.items()}

# LME warrant panel (only base metals — PGM NOT on LME)
lme = pd.read_csv("/Users/tars/trading-lab/data/lme/real_data_strategy_full_panel.csv", index_col=0, parse_dates=True)

# CFTC
def load_cftc(metal_keywords):
    all_data = []
    for year in range(2010, 2027):
        zf = Path(f"/Users/tars/trading-lab/data/cftc_cot/deacot{year}.zip")
        if not zf.exists():
            continue
        with zipfile.ZipFile(zf) as z:
            with z.open("annual.txt") as f:
                df = pd.read_csv(f, low_memory=False)
                all_data.append(df)
    full = pd.concat(all_data, ignore_index=True)
    mask = full["Market and Exchange Names"].fillna("").str.upper().str.contains("|".join(metal_keywords))
    for exc in ["MICRO", "GASOLINE", "MINI", "OPTIONS", "E-MINI"]:
        mask &= ~full["Market and Exchange Names"].fillna("").str.upper().str.contains(exc)
    cot = full[mask].copy()
    cot["date"] = pd.to_datetime(cot["As of Date in Form YYYY-MM-DD"]) + pd.Timedelta(days=3)  # +3d publish lag
    cot = cot.sort_values("date").drop_duplicates("date", keep="first").reset_index(drop=True)
    for cat, prefix in [("nc", "Noncommercial"), ("comm", "Commercial"), ("nr", "Nonreportable")]:
        cot[f"{cat}_long"] = pd.to_numeric(cot[f"{prefix} Positions-Long (All)"], errors="coerce")
        cot[f"{cat}_short"] = pd.to_numeric(cot[f"{prefix} Positions-Short (All)"], errors="coerce")
        cot[f"{cat}_net"] = cot[f"{cat}_long"] - cot[f"{cat}_short"]
        cot[f"{cat}_z"] = (cot[f"{cat}_net"] - cot[f"{cat}_net"].rolling(260).mean()) / cot[f"{cat}_net"].rolling(260).std()
    return cot.set_index("date")

CFTC_KW = {"HG": ["COPPER", "HIGH GRADE"], "SI": ["SILVER"], "GC": ["GOLD"], "PL": ["PLATINUM"], "PA": ["PALLADIUM"]}
cftc = {m: load_cftc(kw) for m, kw in CFTC_KW.items()}

print(f"Loaded prices for {list(prices.keys())}")
print(f"LME panel cols: {[c for c in lme.columns if c.startswith('pct_can')]}")
print(f"LME panel range: {lme.index.min().date()} - {lme.index.max().date()}")

# ============================================================
# Helpers
# ============================================================
def sharpe(s):
    s = s.dropna()
    if len(s) < 50 or s.std() == 0: return np.nan
    return s.mean()/s.std()*np.sqrt(252)

def metrics(s):
    s = s.dropna()
    if len(s) < 50 or s.std() == 0: return None
    eq = (1+s).cumprod()
    cagr = eq.iloc[-1]**(252/len(s)) - 1
    sh = s.mean()/s.std()*np.sqrt(252)
    maxdd = ((eq/eq.cummax())-1).min()
    return {"Sharpe": sh, "CAGR_pct": cagr*100, "MaxDD_pct": maxdd*100, "n": len(s)}

# ============================================================
# Expanding-window WF wrapper
# ============================================================
def expanding_wf(signal_func, returns, min_train_years=3, params_grid=None):
    """
    signal_func(train_data, test_data, param) -> (pos_series for test window)
    returns: full ret series
    params_grid: list of params to grid-search on train
    Returns concatenated OOS strategy series + chosen param per year.
    """
    years = sorted(returns.index.year.unique())
    all_oos = pd.Series(0.0, index=returns.index)
    chosen = []
    for test_y in years[min_train_years:]:
        train_data = returns[returns.index.year < test_y]
        test_data = returns[returns.index.year == test_y]
        if len(train_data) < 250 or len(test_data) < 50:
            continue
        best_param = None
        best_sh = -999
        for p in params_grid:
            try:
                pos_train = signal_func(train_data, train_data, p)
                strat_train = (pos_train.shift(1) * train_data).dropna()
                sh = sharpe(strat_train)
                if sh > best_sh:
                    best_sh = sh
                    best_param = p
            except Exception:
                continue
        if best_param is None:
            continue
        chosen.append({"year": test_y, "param": best_param, "is_sharpe": best_sh})
        try:
            pos_test = signal_func(train_data, test_data, best_param)
            strat_test = (pos_test.shift(1) * test_data).dropna()
            all_oos.loc[strat_test.index] = strat_test
        except Exception:
            continue
    return all_oos.loc[all_oos != 0], chosen

# ============================================================
# STRATEGIES (signal functions)
# ============================================================

# 1. CFTC NC contrarian (Z-thresh choice)
def cftc_nc_contrarian(train_ret, test_ret, z_thresh, cftc_data):
    """Build position for test window, signal uses train+test history of CFTC z."""
    cot_z = cftc_data["nc_z"].groupby(cftc_data.index).last()
    # Reindex to test_ret.index
    z_aligned = cot_z.reindex(test_ret.index).ffill()
    pos = pd.Series(0.0, index=test_ret.index)
    pos[z_aligned > z_thresh] = -1.0
    pos[z_aligned < -z_thresh] = 1.0
    return pos

# 2. CFTC COMM contrarian
def cftc_comm_contrarian(train_ret, test_ret, z_thresh, cftc_data):
    cot_z = cftc_data["comm_z"].groupby(cftc_data.index).last()
    z_aligned = cot_z.reindex(test_ret.index).ffill()
    pos = pd.Series(0.0, index=test_ret.index)
    pos[z_aligned < -z_thresh] = -1.0
    pos[z_aligned > z_thresh] = 1.0
    return pos

# 3. Vol-gating (percentile)
def vol_gating(train_ret, test_ret, pct):
    """Threshold = train percentile; long when current vol < threshold."""
    rv_train = train_ret.rolling(20).std() * np.sqrt(252)
    thr = rv_train.dropna().quantile(pct)
    rv_test = test_ret.rolling(20).std() * np.sqrt(252)
    pos = pd.Series(0.0, index=test_ret.index)
    pos[rv_test < thr] = 1.0
    return pos

# 4. Seasonality (best month long, worst short)
def seasonality(train_ret, test_ret, mode):
    monthly = train_ret.groupby(train_ret.index.month).mean()
    best = monthly.idxmax()
    worst = monthly.idxmin()
    pos = pd.Series(0.0, index=test_ret.index)
    months = test_ret.index.month
    if mode == "LS":
        pos[months == best] = 1.0
        pos[months == worst] = -1.0
    else:  # long only
        pos[months == best] = 1.0
    return pos

# 5. LME warrant (only base metals — PGM N/A)
def lme_warrant_pct(train_ret, test_ret, threshold, lme_col):
    pct = lme[lme_col].reindex(test_ret.index).ffill()
    pos = pd.Series(0.0, index=test_ret.index)
    pos[pct > threshold] = 1.0
    return pos

def lme_warrant_z(train_ret, test_ret, z_thresh, lme_col):
    pct = lme[lme_col]
    # Use 30d rolling z (computed on full available data, lag with ffill is OK)
    z = (pct - pct.rolling(30).mean()) / pct.rolling(30).std()
    z_aligned = z.reindex(test_ret.index).ffill()
    pos = pd.Series(0.0, index=test_ret.index)
    pos[z_aligned > z_thresh] = 1.0
    return pos

# ============================================================
# RUN WALK-FORWARD ON ALL STRATEGIES × ALL METALS
# ============================================================
results = []

for metal in ["HG", "SI", "GC", "PL", "PA"]:
    print(f"\n{'='*70}\n[{metal}] running WF strategies\n{'='*70}")
    px = prices[metal]
    ret = px["ret"]
    cftc_m = cftc[metal]

    # Buy-and-hold baseline (full sample)
    m_bh = metrics(ret)
    results.append({"metal": metal, "strategy": "Buy-and-Hold (full sample)",
                    "is_sharpe": m_bh["Sharpe"] if m_bh else np.nan,
                    "oos_sharpe": m_bh["Sharpe"] if m_bh else np.nan,
                    "deflation": 0, "n": m_bh["n"] if m_bh else 0,
                    "maxdd": m_bh["MaxDD_pct"] if m_bh else np.nan})

    # 1. CFTC NC contrarian WF
    sig_func = lambda tr, te, p: cftc_nc_contrarian(tr, te, p, cftc_m)
    oos, chosen = expanding_wf(sig_func, ret, params_grid=[1.0, 1.5, 2.0])
    is_func = lambda tr, te, p: cftc_nc_contrarian(tr, te, p, cftc_m)
    # In-sample best (parameter-mined full sample)
    is_best = -999
    for p in [1.0, 1.5, 2.0]:
        pos = is_func(ret, ret, p)
        sh = sharpe((pos.shift(1) * ret).dropna())
        if pd.notna(sh) and sh > is_best:
            is_best = sh
    m_oos = metrics(oos)
    if m_oos:
        results.append({"metal": metal, "strategy": "CFTC NC contrarian WF (+3d shift)",
                        "is_sharpe": is_best, "oos_sharpe": m_oos["Sharpe"],
                        "deflation": (m_oos["Sharpe"]/is_best - 1) if is_best != 0 else 0,
                        "n": m_oos["n"], "maxdd": m_oos["MaxDD_pct"]})
        print(f"  CFTC NC: IS={is_best:+.3f} OOS={m_oos['Sharpe']:+.3f}")

    # 2. CFTC COMM contrarian WF
    sig_func = lambda tr, te, p: cftc_comm_contrarian(tr, te, p, cftc_m)
    oos, _ = expanding_wf(sig_func, ret, params_grid=[1.0, 1.5, 2.0])
    is_best = -999
    for p in [1.0, 1.5, 2.0]:
        pos = sig_func(ret, ret, p)
        sh = sharpe((pos.shift(1) * ret).dropna())
        if pd.notna(sh) and sh > is_best:
            is_best = sh
    m_oos = metrics(oos)
    if m_oos:
        results.append({"metal": metal, "strategy": "CFTC COMM contrarian WF (+3d shift)",
                        "is_sharpe": is_best, "oos_sharpe": m_oos["Sharpe"],
                        "deflation": (m_oos["Sharpe"]/is_best - 1) if is_best != 0 else 0,
                        "n": m_oos["n"], "maxdd": m_oos["MaxDD_pct"]})
        print(f"  CFTC COMM: IS={is_best:+.3f} OOS={m_oos['Sharpe']:+.3f}")

    # 3. Vol gating WF
    sig_func = vol_gating
    oos, _ = expanding_wf(sig_func, ret, params_grid=[0.25, 0.33, 0.50, 0.67, 0.75])
    is_best = -999
    for p in [0.25, 0.33, 0.50, 0.67, 0.75]:
        pos = sig_func(ret, ret, p)
        sh = sharpe((pos.shift(1) * ret).dropna())
        if pd.notna(sh) and sh > is_best:
            is_best = sh
    m_oos = metrics(oos)
    if m_oos:
        results.append({"metal": metal, "strategy": "Vol-gating long (low vol) WF",
                        "is_sharpe": is_best, "oos_sharpe": m_oos["Sharpe"],
                        "deflation": (m_oos["Sharpe"]/is_best - 1) if is_best != 0 else 0,
                        "n": m_oos["n"], "maxdd": m_oos["MaxDD_pct"]})
        print(f"  VolGate: IS={is_best:+.3f} OOS={m_oos['Sharpe']:+.3f}")

    # 4. Seasonality WF (long-only best month)
    sig_func = lambda tr, te, p: seasonality(tr, te, p)
    oos, _ = expanding_wf(sig_func, ret, params_grid=["LS", "Long"])
    is_best = -999
    for p in ["LS", "Long"]:
        pos = sig_func(ret, ret, p)
        sh = sharpe((pos.shift(1) * ret).dropna())
        if pd.notna(sh) and sh > is_best:
            is_best = sh
    m_oos = metrics(oos)
    if m_oos:
        results.append({"metal": metal, "strategy": "Seasonality month-of-year WF",
                        "is_sharpe": is_best, "oos_sharpe": m_oos["Sharpe"],
                        "deflation": (m_oos["Sharpe"]/is_best - 1) if is_best != 0 else 0,
                        "n": m_oos["n"], "maxdd": m_oos["MaxDD_pct"]})
        print(f"  Seasonal: IS={is_best:+.3f} OOS={m_oos['Sharpe']:+.3f}")

# 5. LME warrant — applied to copper (HG futures direct proxy)
print(f"\n{'='*70}\n[LME warrant signals — multi-metal cross-validated]\n{'='*70}")
LME_METALS = [("HG", "pct_can_COP"), ("DBB-Lead", "pct_can_LEA"), ("DBB-Nickel", "pct_can_NIC"),
              ("DBB-Tin", "pct_can_TIN"), ("DBB-Aluminum", "pct_can_ALU")]
for proxy_name, lme_col in LME_METALS:
    if lme_col not in lme.columns:
        print(f"  {proxy_name}: column {lme_col} missing")
        continue
    # Use HG ret for copper, DBB ETF return for others
    if proxy_name == "HG":
        ret_proxy = prices["HG"]["ret"]
    else:
        # DBB basket — try yfinance via cache or skip if unavailable
        try:
            import yfinance as yf
            dbb = yf.download("DBB", start="2016-01-01", end="2026-05-20", progress=False)
            dbb_ret = dbb["Close"].pct_change(fill_method=None).dropna()
            if hasattr(dbb_ret, 'squeeze'):
                dbb_ret = dbb_ret.squeeze()
            ret_proxy = dbb_ret
        except Exception as e:
            print(f"  {proxy_name}: yfinance failed {e}")
            continue

    common_idx = ret_proxy.index.intersection(lme[lme_col].dropna().index)
    ret_aligned = ret_proxy.reindex(common_idx).dropna()
    if len(ret_aligned) < 500:
        print(f"  {proxy_name}: insufficient overlap {len(ret_aligned)}")
        continue

    sig_func = lambda tr, te, p: lme_warrant_pct(tr, te, p, lme_col)
    oos, _ = expanding_wf(sig_func, ret_aligned, params_grid=[20, 30, 40, 50])
    is_best = -999
    for p in [20, 30, 40, 50]:
        pos = sig_func(ret_aligned, ret_aligned, p)
        sh = sharpe((pos.shift(1) * ret_aligned).dropna())
        if pd.notna(sh) and sh > is_best:
            is_best = sh
    m_oos = metrics(oos)
    if m_oos:
        results.append({"metal": proxy_name, "strategy": "LME warrant pct>thresh WF",
                        "is_sharpe": is_best, "oos_sharpe": m_oos["Sharpe"],
                        "deflation": (m_oos["Sharpe"]/is_best - 1) if is_best != 0 else 0,
                        "n": m_oos["n"], "maxdd": m_oos["MaxDD_pct"]})
        print(f"  {proxy_name} LME pct: IS={is_best:+.3f} OOS={m_oos['Sharpe']:+.3f} (n={m_oos['n']})")

    # Also Z-threshold variant
    sig_func = lambda tr, te, p: lme_warrant_z(tr, te, p, lme_col)
    oos, _ = expanding_wf(sig_func, ret_aligned, params_grid=[1.0, 1.5, 2.0])
    is_best = -999
    for p in [1.0, 1.5, 2.0]:
        pos = sig_func(ret_aligned, ret_aligned, p)
        sh = sharpe((pos.shift(1) * ret_aligned).dropna())
        if pd.notna(sh) and sh > is_best:
            is_best = sh
    m_oos = metrics(oos)
    if m_oos:
        results.append({"metal": proxy_name, "strategy": "LME warrant Z(30d)>thresh WF",
                        "is_sharpe": is_best, "oos_sharpe": m_oos["Sharpe"],
                        "deflation": (m_oos["Sharpe"]/is_best - 1) if is_best != 0 else 0,
                        "n": m_oos["n"], "maxdd": m_oos["MaxDD_pct"]})
        print(f"  {proxy_name} LME Z: IS={is_best:+.3f} OOS={m_oos['Sharpe']:+.3f}")

# ============================================================
# Output table
# ============================================================
df = pd.DataFrame(results)
df = df.sort_values("oos_sharpe", ascending=False)
df["is_sharpe"] = df["is_sharpe"].round(3)
df["oos_sharpe"] = df["oos_sharpe"].round(3)
df["deflation"] = (df["deflation"] * 100).round(1)
df["maxdd"] = df["maxdd"].round(1)
df.to_csv("/tmp/full_wf_matrix.csv", index=False)

print("\n\n" + "="*100)
print("FULL WALK-FORWARD MATRIX — sorted by OOS Sharpe")
print("="*100)
print(f"{'Metal':12s} {'Strategy':40s} {'IS':>7s} {'OOS':>7s} {'Defl%':>7s} {'MaxDD%':>8s} {'n':>5s}")
print("-"*100)
for _, row in df.iterrows():
    print(f"{row['metal']:12s} {row['strategy'][:40]:40s} {row['is_sharpe']:+7.3f} {row['oos_sharpe']:+7.3f} "
          f"{row['deflation']:+7.1f} {row['maxdd']:+8.1f} {row['n']:5.0f}")

print(f"\nSaved /tmp/full_wf_matrix.csv")
print("Done.")
