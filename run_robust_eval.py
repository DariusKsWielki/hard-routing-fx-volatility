"""Robustness of the 24-hour evaluation to the target clipping, and forecast-bias (Mincer-Zarnowitz) tests.

Reads only cached out-of-sample forecasts (as run_econ.py: seed averages of seeds 3-5, GARCH-type forecasts,
numpy baselines) and trains nothing; the existing results are not modified.

In the main analysis the standardised target is clipped to +/- CLIP_Z (as in training). Here every model is also
evaluated against the UNCLIPPED standardised target (y - mu) / sd, with the same forecasts, and
  results/robust_unclipped.csv  per market: share of clipped test targets, MSE (clipped / unclipped) of every model,
                                relative MSE of the hybrid vs every model on the unclipped target, DM p-value
                                (two-sided, HAC/HLN) and Holm-adjusted p-value over the comparisons of the market
  results/har_monthly.csv       HAR with an added monthly (528-hour) component (log-HAR, ridge as the HAR baseline of
                                mtr.training.numpy_baselines), compared with the hybrid and the original HAR
                                (clipped target, as in the main analysis)
  results/mz_regressions.csv    Mincer-Zarnowitz regressions y = a + b f (unclipped target), Newey-West standard
                                errors (lag 2H), Wald test of a = 0 and b = 1

    python run_robust_eval.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from mtr import config as C
from mtr.data import load_data, prepare_window
from mtr.stats import dm_test, holm
from run_econ import window_forecasts, MODELS

ASSETS = ["GBPUSD", "EURUSD", "USDJPY", "EURGBP"]
SEEDS = [3, 4, 5]
TG = "rv24"
MZ_MODELS = ["Hybrid", "Transformer", "Mamba", "AvgMT", "HAR", "PatchTST", "GARCH_S", "EGARCH_S"]


def har_monthly(info, y_std, tr, te):
    """log-HAR of mtr.training.numpy_baselines plus a 528-hour (22 trading days) realised-volatility component."""
    r = info["r"]
    rv528 = np.log(np.sqrt(pd.Series(r ** 2).rolling(528, min_periods=120).mean().bfill().values) + 1e-6)
    har = np.c_[np.log(info["ar"] + 1e-6), info["rv24_hist"], info["rv120_hist"], rv528]
    mu, sd = har[tr].mean(0), har[tr].std(0) + 1e-9
    A = np.c_[np.ones(len(tr)), (har[tr] - mu) / sd]
    B = np.c_[np.ones(len(te)), (har[te] - mu) / sd]
    beta = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ y_std[tr])
    return B @ beta


def main():
    rows, mz, hm = [], [], []
    for asset in ASSETS:
        csv, out = C.asset_paths(asset)
        df, feat, TGc, info = load_data(csv)
        featv_raw = feat.values.astype(float)
        P, Yc, Yu = {}, [], []
        for w in range(len(C.WINDOWS)):
            W = prepare_window(featv_raw, TGc, info, TG, w)
            te = W["te"]
            H = W["H"]
            Yc.append(W["y_std"][te])
            Yu.append((TGc[TG][te] - W["mu"]) / W["sd"])
            F, _ = window_forecasts(Path(out), TG, w, W, info, SEEDS)
            for m in MODELS:
                P.setdefault(m, []).append(F[m])
            P.setdefault("HAR_M", []).append(har_monthly(info, W["y_std"], W["tr_fit"], te))
        yc, yu = np.concatenate(Yc), np.concatenate(Yu)
        assert np.all(np.isfinite(yu)), "non-finite unclipped target"
        pr = {m: np.concatenate(v) for m, v in P.items()}
        clip_share = float(np.mean(np.abs(yu) > C.CLIP_Z))
        Lu = {m: (p - yu) ** 2 for m, p in pr.items()}
        Lc = {m: (p - yc) ** 2 for m, p in pr.items()}
        R = []
        for m in MODELS:
            r = dict(asset=asset, model=m, clip_share=clip_share, n=len(yu), clip_hi=int(np.sum(yu > C.CLIP_Z)),
                     clip_lo=int(np.sum(yu < -C.CLIP_Z)), MSE_clipped=float(Lc[m].mean()),
                     MSE_unclipped=float(Lu[m].mean()))
            if m != "Hybrid":
                _, st, p = dm_test(Lu["Hybrid"], Lu[m], H)
                r.update(hyb_vs_rel_pct_unclipped=100 * (Lu["Hybrid"].mean() / Lu[m].mean() - 1), DM=st, p=p,
                         hyb_vs_rel_pct_clipped=100 * (Lc["Hybrid"].mean() / Lc[m].mean() - 1))
            R.append(r)
        R = pd.DataFrame(R)
        k = R.model != "Hybrid"
        R.loc[k, "p_holm"] = holm(R.loc[k, "p"])
        R["rank_unclipped"] = R.MSE_unclipped.rank().astype(int)
        R["rank_clipped"] = R.MSE_clipped.rank().astype(int)
        rows.append(R)
        for c in ["HAR", "HAR_M"]:
            _, st, p = dm_test(Lc["Hybrid"], Lc[c], H)
            hm.append(dict(asset=asset, comparison=f"Hybrid vs {c}", rel_pct=100 * (Lc["Hybrid"].mean() / Lc[c].mean() - 1),
                           DM=st, p=p))
        _, st, p = dm_test(Lc["HAR_M"], Lc["HAR"], H)
        hm.append(dict(asset=asset, comparison="HAR_M vs HAR", rel_pct=100 * (Lc["HAR_M"].mean() / Lc["HAR"].mean() - 1),
                       DM=st, p=p))
        lag = 2 * H
        for m in MZ_MODELS:
            X = sm.add_constant(pr[m])
            fit = sm.OLS(yu, X).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
            Rm, q = np.eye(2), np.array([0.0, 1.0])
            d = Rm @ fit.params - q
            stat = float(d @ np.linalg.solve(Rm @ fit.cov_params() @ Rm.T, d))
            mz.append(dict(asset=asset, model=m, a=fit.params[0], b=fit.params[1], se_a=fit.bse[0], se_b=fit.bse[1],
                           R2=fit.rsquared, mean_error=float(np.mean(yu - pr[m])),
                           wald=stat, p_wald=float(stats.chi2.sf(stat, 2)),
                           p_b_eq_1=float(2 * stats.norm.sf(abs((fit.params[1] - 1) / fit.bse[1])))))
    R = pd.concat(rows, ignore_index=True)
    R.to_csv(C.OUT / "robust_unclipped.csv", index=False)
    Hm = pd.DataFrame(hm)
    Hm.to_csv(C.OUT / "har_monthly.csv", index=False)
    print(Hm.round(4).to_string(index=False))
    M = pd.DataFrame(mz)
    M.to_csv(C.OUT / "mz_regressions.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.drop_duplicates("asset")[["asset", "n", "clip_hi", "clip_lo", "clip_share"]].to_string(index=False))
    print(R[R.model.isin(["Transformer", "Mamba", "AvgMT", "ValSelect", "StaticHybrid", "HAR", "PatchTST",
                          "GARCH_S", "EGARCH_S"])][["asset", "model", "hyb_vs_rel_pct_clipped",
                                                    "hyb_vs_rel_pct_unclipped", "p", "p_holm"]]
          .round(4).to_string(index=False))
    print(R[R.model == "Hybrid"][["asset", "rank_clipped", "rank_unclipped"]].to_string(index=False))
    print(M.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
