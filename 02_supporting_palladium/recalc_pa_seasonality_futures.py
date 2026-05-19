"""Recalculate palladium seasonality using REAL futures continuous data (not ETF)."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

OUT_DIR = "/Users/tars/hedgefund_submission_2026_05_17/05_data/charts"
os.makedirs(OUT_DIR, exist_ok=True)

# Source: palladium continuous futures (back-adjusted, panama-style stitched)
SRC = "/Users/tars/trading-lab/data/barchart_refined/metals/PA_continuous_daily.csv"
df = pd.read_csv(SRC, parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

print(f"Loaded {len(df)} rows, {df['Date'].min()} to {df['Date'].max()}")

df["ret"] = df["Close"].pct_change()
df["month"] = df["Date"].dt.month
df["year"] = df["Date"].dt.year

# Compound monthly returns within each year-month
monthly = df.groupby(["year", "month"])["ret"].apply(lambda x: (1 + x).prod() - 1).reset_index()
monthly.columns = ["year", "month", "ret"]

# Filter to 2010+ for consistency with earlier ETF version
monthly_filt = monthly[monthly["year"] >= 2010].copy()

avg = monthly_filt.groupby("month")["ret"].agg(["mean", "median", "count"]).reset_index()
avg["mean_pct"] = avg["mean"] * 100
avg["median_pct"] = avg["median"] * 100

months_ru = ["Янв", "Фев", "Мар", "Апр", "Май", "Июн", "Июл", "Авг", "Сен", "Окт", "Ноя", "Дек"]
months_en = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
avg["name_ru"] = [months_ru[m-1] for m in avg["month"]]
avg["name_en"] = [months_en[m-1] for m in avg["month"]]

print("\nReal PA continuous futures seasonality (2017-2026):")
print(avg[["month", "name_en", "mean_pct", "median_pct", "count"]].to_string(index=False))

def make_chart(returns, names, lang, outpath):
    fig, ax = plt.subplots(figsize=(11, 5))
    colors = ["#2d7a2d" if r > 1.5 else "#d23434" if r < -0.8 else "#888888" for r in returns]
    bars = ax.bar(names, returns, color=colors, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, returns):
        h = bar.get_height()
        va = "bottom" if val >= 0 else "top"
        offset = 0.15 if val >= 0 else -0.15
        ax.text(bar.get_x() + bar.get_width()/2, h + offset, f"{val:+.1f}%", ha="center", va=va, fontsize=10, fontweight="bold")
    ax.axhline(y=0, color="black", linewidth=0.8)
    if lang == "ru":
        ax.set_xlabel("Месяц", fontsize=11)
        ax.set_ylabel("Средняя месячная доходность (%)", fontsize=11)
        ax.set_title("Сезональность палладия — средние месячные доходности фьючерсов PA continuous 2017-2026\n(зелёные — сильные месяцы >+1.5%, красные — слабые <−0.8%)", fontsize=12, pad=14)
        strong_lbl = "Сильные"
        weak_lbl = "Слабые"
        neutral_lbl = "Нейтральные"
    else:
        ax.set_xlabel("Month", fontsize=11)
        ax.set_ylabel("Average monthly return (%)", fontsize=11)
        ax.set_title("Palladium seasonality — average monthly returns from PA continuous futures 2017-2026\n(green = strong months >+1.5%, red = weak months <−0.8%)", fontsize=12, pad=14)
        strong_lbl = "Strong"
        weak_lbl = "Weak"
        neutral_lbl = "Neutral"
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(min(returns) - 1, max(returns) + 1)
    strong = [m for m, r in zip(names, returns) if r > 1.5]
    weak = [m for m, r in zip(names, returns) if r < -0.8]
    sp = mpatches.Patch(color="#2d7a2d", label=f"{strong_lbl}: {', '.join(strong) if strong else 'none'}")
    wp = mpatches.Patch(color="#d23434", label=f"{weak_lbl}: {', '.join(weak) if weak else 'none'}")
    np_ = mpatches.Patch(color="#888888", label=neutral_lbl)
    ax.legend(handles=[sp, wp, np_], loc="best", fontsize=9, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(outpath, dpi=140, bbox_inches="tight")
    print(f"Saved: {outpath}")
    plt.close()

returns = avg["mean_pct"].values
make_chart(returns, avg["name_ru"].values, "ru", os.path.join(OUT_DIR, "palladium_seasonality.png"))
make_chart(returns, avg["name_en"].values, "en", os.path.join(OUT_DIR, "palladium_seasonality_en.png"))

# Save aggregated table for documentation
avg[["month", "name_en", "mean_pct", "median_pct", "count"]].to_csv(
    "/Users/tars/hedgefund_submission_2026_05_17/05_data/charts/pa_seasonality_table.csv", index=False
)
print("Done.")
