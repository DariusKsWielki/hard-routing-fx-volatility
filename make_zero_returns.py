"""Share of hourly log-returns that are exactly zero (descriptive; no model is trained).

The log-HAR regressor log(|r_t| + eps), the realised-volatility features and the 24-hour target
log(sqrt(mean r^2) + eps) all add eps = 1e-6 (mtr/data.py, mtr/training.py) so that a zero return
does not give log(0). This script reports how often that constant matters.

Output: results/zero_returns.csv
  asset, n_hours, share_zero_r (all hours), n_test_hours, share_zero_r_test (test periods of C.WINDOWS),
  share_zero_rv24_test (24-hour windows with all returns zero, test periods)
"""
import numpy as np
import pandas as pd

from mtr import config as C
from mtr.data import load_data

EPS = 1e-6
ASSETS = ["GBPUSD", "EURUSD", "USDJPY", "EURGBP"]

rows = []
for a in ASSETS:
    _, _, TG, info = load_data(C.asset_paths(a)[0])
    r, d = info["r"][1:], pd.to_datetime(info["dates"][1:])
    test = np.zeros(len(d), bool)
    for ts, te in C.WINDOWS:
        test |= (d >= pd.Timestamp(ts)) & (d < pd.Timestamp(te))
    rv = TG["rv24"][1:]
    rows.append(dict(asset=a, n_hours=len(r), share_zero_r=float(np.mean(r == 0)),
                     n_test_hours=int(test.sum()), share_zero_r_test=float(np.mean(r[test] == 0)),
                     share_zero_rv24_test=float(np.nanmean(rv[test] <= np.log(EPS) + 1e-12)),
                     eps=EPS))
out = pd.DataFrame(rows)
out.to_csv(C.OUT / "zero_returns.csv", index=False)
print(out.to_string(index=False))
