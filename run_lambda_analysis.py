"""Analysis of the pre-registered attention-usage penalty experiment (PREREG_lambda.md).

Reads only cached forecasts in results[/ASSET]/lambda/preds (24-hour target, seeds 3-5) and writes
results/lambda_summary.csv: for every market and lambda (0 = the unpenalised hybrid) the Transformer
usage, the expected MFLOP at L = 48, relative MSE and DM tests against the Transformer, Mamba, expert
averaging and the unpenalised hybrid, and the pre-registered hypotheses L1-L3 (Holm correction over the
three penalised lambdas within each hypothesis and market).

    python run_lambda_analysis.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from mtr import config as C
from mtr.data import load_data, prepare_window
from mtr.stats import dm_test, ni_pvalue, holm

ASSETS = ["GBPUSD", "EURUSD", "USDJPY", "EURGBP"]
SEEDS = [3, 4, 5]
TG = "rv24"
LAMS = [("Hybrid", 0.0), ("Hybrid_l0.001", 0.001), ("Hybrid_l0.003", 0.003), ("Hybrid_l0.01", 0.01)]


def main():
    fba = pd.read_csv(C.OUT / "flops_by_asset.csv")
    f = fba[(fba.N == 48) & (fba.target == TG)].iloc[0]
    cm, ct = float(f.Mamba_MFLOP), float(f.Transformer_MFLOP)
    router = float(f.Hybrid_MFLOP) - ((1 - f.trans_usage) * cm + f.trans_usage * ct)
    rows = []
    for asset in ASSETS:
        csv, out = C.asset_paths(asset)
        lam_dir = Path(out) / "lambda"
        df, feat, TGc, info = load_data(csv)
        featv_raw = feat.values.astype(float)
        P, Y, U, H = {}, [], {}, None
        for w in range(len(C.WINDOWS)):
            W = prepare_window(featv_raw, TGc, info, TG, w)
            H = W["H"]
            Y.append(W["y_std"][W["te"]])
            for m in ["Mamba", "Transformer"] + [m for m, _ in LAMS]:
                z = [np.load(lam_dir / "preds" / f"{TG}_w{w}_{m}_s{s}.npz") for s in SEEDS]
                P.setdefault(m, []).append(np.mean([q["pred"] for q in z], 0))
                if m.startswith("Hybrid"):
                    # as in run_main.py: mean over the (window, seed) runs of the share routed to the Transformer
                    U.setdefault(m, []).extend(float(np.mean(q["use"])) for q in z)
        y = np.concatenate(Y)
        pr = {m: np.concatenate(v) for m, v in P.items()}
        pr["AvgMT"] = (pr["Mamba"] + pr["Transformer"]) / 2
        L = {m: (v - y) ** 2 for m, v in pr.items()}
        mse = {m: float(v.mean()) for m, v in L.items()}
        for m, lam in LAMS:
            u = float(np.mean(U[m]))
            r = dict(asset=asset, lam=lam, model=m, trans_usage=u, MFLOP=router + (1 - u) * cm + u * ct,
                     MFLOP_Transformer=ct, MFLOP_AvgMT=float(f.AvgMT_MFLOP), MSE=mse[m])
            for c in ["Transformer", "Mamba", "AvgMT", "Hybrid"]:
                if c == m:
                    continue
                _, st, p = dm_test(L[m], L[c], H)
                r[f"vs_{c}_rel_pct"] = 100 * (mse[m] / mse[c] - 1)
                r[f"vs_{c}_DM"], r[f"vs_{c}_p"] = st, p
            r["p_NI_2pct_vs_T"] = ni_pvalue(L[m], L["Transformer"], H, 0.02)
            r["p_NI_05pct_vs_T"] = ni_pvalue(L[m], L["Transformer"], H, 0.005)
            rows.append(r)
    R = pd.DataFrame(rows)
    R["saving_vs_Transformer_pct"] = 100 * (1 - R.MFLOP / R.MFLOP_Transformer)
    R["saving_vs_AvgMT_pct"] = 100 * (1 - R.MFLOP / R.MFLOP_AvgMT)
    # pre-registered hypotheses (penalised lambdas only; Holm over the three lambdas per market)
    for c in ["L2_p_holm", "L2_05_p_holm", "L3_p_holm"]:
        R[c] = np.nan
    for a in ASSETS:
        i = R[(R.asset == a) & (R.lam > 0)].index
        R.loc[i, "L2_p_holm"] = holm(R.loc[i, "p_NI_2pct_vs_T"])
        R.loc[i, "L2_05_p_holm"] = holm(R.loc[i, "p_NI_05pct_vs_T"])
        R.loc[i, "L3_p_holm"] = holm(R.loc[i, "vs_Mamba_p"])
        us = R[R.asset == a].sort_values("lam").trans_usage.values
        R.loc[R.asset == a, "L1_monotone"] = bool(np.all(np.diff(us) < 0))
    R["L2"] = R.L2_p_holm < 0.05
    R["L2_05"] = R.L2_05_p_holm < 0.05
    R["L3"] = (R.L3_p_holm < 0.05) & (R.vs_Mamba_rel_pct < 0)
    R[["L2", "L2_05", "L3"]] = R[["L2", "L2_05", "L3"]].astype(object)
    R.loc[R.lam == 0, ["L2", "L2_05", "L3"]] = np.nan
    R.to_csv(C.OUT / "lambda_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(R[["asset", "lam", "trans_usage", "MFLOP", "saving_vs_Transformer_pct", "saving_vs_AvgMT_pct", "MSE",
             "vs_Transformer_rel_pct", "vs_Transformer_p", "vs_Mamba_rel_pct", "vs_AvgMT_rel_pct",
             "L1_monotone", "L2", "L2_05", "L3"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
