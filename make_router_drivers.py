"""Descriptive analysis of the router's decisions (not pre-registered; no hypothesis tests).

For the four currency pairs, seeds 3-5 and both targets: the share of forecasts routed to the
Transformer by hour of day (UTC-5, no DST, as in the data), by volatility tercile (training
thresholds, as in the regime analysis), in the top ATR decile and in the 2022 mini-budget window;
and whether the router's choice lines up with the expert that actually had the lower squared error
(mean loss difference Mamba - Transformer among forecasts routed to each expert).

    python make_router_drivers.py
Writes results/router_drivers.csv and results/router_by_hour.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from mtr import config as C
from mtr.data import load_data, prepare_window
from mtr.stats import make_regimes

ASSETS = ["GBPUSD", "EURUSD", "EURGBP", "USDJPY"]
SEEDS = C.CONFIRMATORY_SEEDS


def main():
    rows, hours = [], []
    for asset in ASSETS:
        csv, out = C.asset_paths(asset)
        out = Path(out)
        df, feat, TG, info = load_data(csv)
        featv_raw = feat.values.astype(float)
        for target in C.TARGETS:
            U, LD, R, HR = [], [], {}, []
            for w in range(len(C.WINDOWS)):
                W = prepare_window(featv_raw, TG, info, target, w)
                te, yt = W["te"], W["y_std"][W["te"]]
                hy = [np.load(out / "preds" / f"{target}_w{w}_Hybrid_s{s}.npz") for s in SEEDS]
                use = np.mean([h["use"] for h in hy], 0)               # share of seeds routing to T
                pm = np.mean([np.load(out / "preds" / f"{target}_w{w}_Mamba_s{s}.npz")["pred"] for s in SEEDS], 0)
                pt = np.mean([np.load(out / "preds" / f"{target}_w{w}_Transformer_s{s}.npz")["pred"] for s in SEEDS], 0)
                U.append(use)
                LD.append((pm - yt) ** 2 - (pt - yt) ** 2)            # > 0: Transformer was better
                for k, m in make_regimes(info, te, W["train_rows"]).items():
                    R.setdefault(k, []).append(m)
                HR.append(pd.to_datetime(info["dates"][te + 1]).hour.values)
            U, LD, HR = np.concatenate(U), np.concatenate(LD), np.concatenate(HR)
            R = {k: np.concatenate(v) for k, v in R.items()}
            base = dict(asset=asset, target=target)
            rows.append(dict(base, group="all", n=len(U), trans_usage=U.mean()))
            for k in ["vol_low", "vol_mid", "vol_high", "atr_top10", "mini_budget_2022",
                      "sess_asia_00-07", "sess_london_07-12", "sess_overlap_12-16", "sess_ny_16-21",
                      "sess_late_21-24", "monday", "friday"]:
                m = R[k]
                if m.sum():
                    rows.append(dict(base, group=k, n=int(m.sum()), trans_usage=U[m].mean()))
            toT, toM = U > 0.5, U <= 0.5
            rows.append(dict(base, group="routed_to_T", n=int(toT.sum()), trans_usage=np.nan,
                             mean_lossdiff_M_minus_T=LD[toT].mean() if toT.any() else np.nan,
                             share_T_better=(LD[toT] > 0).mean() if toT.any() else np.nan))
            rows.append(dict(base, group="routed_to_M", n=int(toM.sum()), trans_usage=np.nan,
                             mean_lossdiff_M_minus_T=LD[toM].mean() if toM.any() else np.nan,
                             share_T_better=(LD[toM] > 0).mean() if toM.any() else np.nan))
            for h in range(24):
                m = HR == h
                hours.append(dict(base, hour=h, n=int(m.sum()), trans_usage=U[m].mean()))
    r, h = pd.DataFrame(rows), pd.DataFrame(hours)
    r.to_csv(C.OUT / "router_drivers.csv", index=False)
    h.to_csv(C.OUT / "router_by_hour.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(r.round(4).to_string(index=False))
    print(h.pivot_table(index="hour", columns=["asset", "target"], values="trans_usage").round(2).to_string())


if __name__ == "__main__":
    main()
