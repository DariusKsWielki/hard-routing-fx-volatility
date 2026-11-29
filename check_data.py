"""Data checks for one asset: number of hourly bars, date range, duplicates and gaps.

Reads the hourly OHLC file (before feature construction; duplicates are counted here) and the
feature file used by the experiments, and writes results[/ASSET]/data_check.csv plus a per-year
table data_check_by_year.csv.

Gap classes (timestamps are EST without daylight saving; the FX week runs Sun 17:00 - Fri 17:00):
  weekend gap : a gap that starts on Friday or Saturday and ends on Saturday, Sunday or Monday
  intraweek   : any other step longer than one hour

    python check_data.py --asset EURUSD
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mtr import config as C


def gap_stats(dt):
    d = pd.to_datetime(dt).sort_values().reset_index(drop=True)
    step = d.diff().dt.total_seconds() / 3600
    start = d.shift()
    weekend = (start.dt.dayofweek >= 4) & (d.dt.dayofweek.isin([5, 6, 0])) & (step > 1)
    intra = (step > 1) & ~weekend
    return dict(gaps_weekend=int(weekend.sum()), gaps_intraweek=int(intra.sum()),
                gaps_intraweek_over_3h=int((intra & (step > 3)).sum()),
                gaps_intraweek_over_24h=int((intra & (step > 24)).sum()),
                missing_hours_intraweek=float((step[intra] - 1).sum()),
                longest_intraweek_gap_h=float(step[intra].max()) if intra.any() else 0.0,
                longest_intraweek_gap_start=str(start[intra][step[intra].idxmax()]) if intra.any() else "",
                longest_gap_h=float(step.max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asset", default=C.DEFAULT_ASSET)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--ohlc", default=None, help="default: data/<asset>_1h_ohlc.csv (skipped if missing)")
    ap.add_argument("--out", default=None)
    a = C.apply_asset(ap.parse_args())
    ohlc = Path(a.ohlc or f"data/{a.asset.lower()}_1h_ohlc.csv")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    if ohlc.exists():
        o = pd.read_csv(ohlc, parse_dates=["DateTime"])
        bad = ((o.High < o[["Open", "Close"]].max(1)) | (o.Low > o[["Open", "Close"]].min(1)) |
               (o[["Open", "High", "Low", "Close"]] <= 0).any(axis=1))
        rows.append(dict(file=str(ohlc), stage="hourly OHLC", n_hours=len(o),
                         first=str(o.DateTime.min()), last=str(o.DateTime.max()),
                         duplicates=int(o.DateTime.duplicated().sum()), ohlc_inconsistent=int(bad.sum()),
                         **gap_stats(o.DateTime)))
    f = pd.read_csv(a.csv, parse_dates=["DateTime"])
    r = np.diff(np.log(f.Close.values))
    rows.append(dict(file=a.csv, stage="feature file", n_hours=len(f),
                     first=str(f.DateTime.min()), last=str(f.DateTime.max()),
                     duplicates=int(f.DateTime.duplicated().sum()), nan_cells=int(f.isna().sum().sum()),
                     abs_return_max=float(np.abs(r).max()), abs_return_max_at=str(f.DateTime.iloc[1 + np.abs(r).argmax()]),
                     returns_over_2pct=int((np.abs(r) > 0.02).sum()), return_kurtosis=float(pd.Series(r).kurt()),
                     **gap_stats(f.DateTime)))
    res = pd.DataFrame(rows)
    res.insert(0, "asset", a.asset.upper())
    res.to_csv(out / "data_check.csv", index=False)
    by_year = f.groupby(f.DateTime.dt.year).size().rename("hours").reset_index().rename(columns={"DateTime": "year"})
    by_year.to_csv(out / "data_check_by_year.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.T.to_string(header=False))
    print(by_year.T.to_string(header=False))
    print(f"Saved to {out / 'data_check.csv'}")


if __name__ == "__main__":
    main()
