"""Exploratory Data Analysis (EDA): where the patterns on the EDA slide come from.
Run:  python eda.py --csv PJMRTO_hourly.csv --col PJMRTO_MW --out eda_outputs
      python eda.py --csv PJME_hourly.csv   --col PJME_MW   --out eda_outputs
Prints data-quality checks and summary statistics, and saves the three EDA charts
(average load by hour of day, by weekday and by month) plus the tables behind them.
"""
import argparse, os
import pandas as pd
import matplotlib.pyplot as plt
from forecaster import load

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

def quality(csv):
    raw = pd.read_csv(csv, sep=None, engine="python", encoding="utf-8-sig")
    raw.columns = [c.strip() for c in raw.columns]
    t = pd.to_datetime(raw.iloc[:, 0]); v = raw.iloc[:, 1]
    uniq = t.drop_duplicates()
    span = int((uniq.max() - uniq.min()).total_seconds() // 3600) + 1
    return {"raw rows": len(raw), "blank demand values": int(v.isna().sum()),
            "duplicate timestamps": int(t.duplicated().sum()),
            "missing hours (gaps in the hourly series)": span - len(uniq),
            "first timestamp": str(t.min()), "last timestamp": str(t.max())}

def eda_tables(s):
    return (s.groupby(s.index.hour).mean(), s.groupby(s.index.day_of_week).mean(), s.groupby(s.index.month).mean())

def eda_figure(s):
    h, d, m = eda_tables(s)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].plot(h.index, h.values, color="#A4161A", lw=2); ax[0].set_title("Average load by hour of day"); ax[0].set_xlabel("Hour"); ax[0].set_ylabel("MW")
    ax[1].bar(DAYS, d.values, color=["#A4161A"] * 5 + ["#888"] * 2); ax[1].set_title("Average load by weekday"); ax[1].set_ylim(d.min() * 0.9, d.max() * 1.03)
    ax[2].bar(range(1, 13), m.values, color="#A4161A"); ax[2].set_title("Average load by month"); ax[2].set_xlabel("Month")
    ax[2].set_xticks(range(1, 13)); ax[2].set_ylim(m.min() * 0.9, m.max() * 1.03)
    fig.tight_layout(); return fig

def facts(s):
    h, d, m = eda_tables(s)
    return {"lowest hour": f"{h.idxmin()} ({h.min():,.0f} MW)", "peak hour": f"{h.idxmax()} ({h.max():,.0f} MW)",
            "weekday average": f"{d[:5].mean():,.0f} MW", "weekend average": f"{d[5:].mean():,.0f} MW",
            "weekend is lower by": f"{(1 - d[5:].mean() / d[:5].mean()) * 100:.1f}%",
            "highest months": ", ".join(f"{k} ({v:,.0f})" for k, v in m.sort_values(ascending=False).head(3).items()),
            "lowest month": f"{m.idxmin()} ({m.min():,.0f} MW)"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", default="PJMRTO_hourly.csv"); ap.add_argument("--col", default="PJMRTO_MW")
    ap.add_argument("--out", default="eda_outputs"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    print("\nDATA QUALITY CHECKS"); [print(f"  {k}: {v}") for k, v in quality(a.csv).items()]
    s = load(a.csv, a.col)[a.col]
    print("\nSUMMARY STATISTICS (MW)"); print(s.describe().round(0).to_string())
    print("\nPATTERNS FOUND"); [print(f"  {k}: {v}") for k, v in facts(s).items()]
    name = os.path.splitext(os.path.basename(a.csv))[0]
    fig = eda_figure(s); fig.savefig(f"{a.out}/{name}_eda.png", dpi=130)
    h, d, m = eda_tables(s)
    pd.DataFrame({"hour": h.index, "avg_MW": h.values.round(0)}).to_csv(f"{a.out}/{name}_by_hour.csv", index=False)
    pd.DataFrame({"weekday": DAYS, "avg_MW": d.values.round(0)}).to_csv(f"{a.out}/{name}_by_weekday.csv", index=False)
    pd.DataFrame({"month": m.index, "avg_MW": m.values.round(0)}).to_csv(f"{a.out}/{name}_by_month.csv", index=False)
    print(f"\nSaved charts and tables in {a.out}/")