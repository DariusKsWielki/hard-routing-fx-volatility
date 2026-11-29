"""Economic evaluation (Value-at-Risk) and Model Confidence Set, as fixed in the analysis plan written before it was run.

Reads only cached out-of-sample forecasts (preds, preds_extended, preds_garch; seed averages) and
trains nothing. Per asset it writes results[/ASSET]/econ/:
  V_backtests.csv  hit rate, Kupiec / Christoffersen p-values and mean tick loss, every model and case
  V_mcs.csv        90% Model Confidence Set membership and MCS p-values for every loss
  V_dm_tick.csv    DM tests (HAC) of the tick loss, Hybrid vs every other model
and over all assets results/econ_summary.csv with the hypotheses E1-E4 (GBPUSD, EURUSD, EURGBP).

    python run_econ.py --assets GBPUSD EURUSD EURGBP USDJPY
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from arch.bootstrap import MCS
from scipy import stats

from mtr import config as C
from mtr.data import load_data, prepare_window
from mtr.garch import t_abs_mean
from mtr.stats import dm_test, holm
from mtr.training import numpy_baselines

MODELS = ["Mamba", "Transformer", "Hybrid", "StaticHybrid", "AvgMT", "ValSelect", "Ridge", "HAR",
          "PatchTST", "DLinear", "NLinear", "GARCH", "EGARCH", "GARCH_S", "EGARCH_S"]
EXTENDED = ["StaticHybrid", "PatchTST", "DLinear", "NLinear"]
GARCHS = ["GARCH", "EGARCH", "GARCH_S", "EGARCH_S"]
ALPHAS = [0.01, 0.05]
HYP_ASSETS = ["GBPUSD", "EURUSD", "EURGBP"]
MCS_SIZE, MCS_REPS = 0.10, 1000
BLOCK = {"abs": 24, "rv24": 48}
FLOOR = 0.1


def window_forecasts(out, target, w, W, info, seeds):
    """Seed-averaged forecasts of every model (standardised scale) for window w."""
    te, va, y_std = W["te"], W["va"], W["y_std"]
    P, PV = {}, {}
    for m in ["Mamba", "Transformer", "Hybrid"]:
        o = [np.load(out / "preds" / f"{target}_w{w}_{m}_s{s}.npz") for s in seeds]
        P[m] = np.mean([x["pred"] for x in o], 0)
        PV[m] = np.mean([x["pred_va"] for x in o], 0)
    for m in EXTENDED:
        P[m] = np.mean([np.load(out / "preds_extended" / f"{target}_w{w}_{m}_s{s}.npz")["pred"] for s in seeds], 0)
    vm = {m: np.mean((PV[m] - y_std[va]) ** 2) for m in ["Mamba", "Transformer"]}
    P["ValSelect"] = P[min(vm, key=vm.get)]
    P["AvgMT"] = 0.5 * (P["Mamba"] + P["Transformer"])
    nb = numpy_baselines(W["featv"], info, y_std, W["tr_fit"], te, target)
    P["Ridge"], P["HAR"] = nb["Ridge"], nb["HAR"]
    nu = None
    for g in GARCHS:
        z = np.load(out / "preds_garch" / f"{target}_w{w}_{g}.npz", allow_pickle=False)
        P[g] = pd.Series(z["pred"]).where(lambda s: np.isfinite(s)).ffill().bfill().values
        if g == "GARCH_S":
            nu = float(dict(zip(z["param_names"], z["params"]))["nu"])
    return {m: P[m] for m in MODELS}, nu


def tick(R, var, a):
    hit = (R < -var).astype(float)
    return (a - hit) * (R + var), hit


def ll(k0, k1, p):
    """Bernoulli log-likelihood of k0 zeros and k1 ones with probability p (0 log 0 = 0)."""
    return (k0 * np.log(1 - p) if k0 else 0.0) + (k1 * np.log(p) if k1 else 0.0)


def kupiec(hit, a):
    n, x = len(hit), int(hit.sum())
    return float(stats.chi2.sf(-2 * (ll(n - x, x, a) - ll(n - x, x, x / n)), 1))


def christoffersen(hit, a):
    h = hit.astype(int)
    a0, a1 = h[:-1], h[1:]
    n00, n01 = np.sum((a0 == 0) & (a1 == 0)), np.sum((a0 == 0) & (a1 == 1))
    n10, n11 = np.sum((a0 == 1) & (a1 == 0)), np.sum((a0 == 1) & (a1 == 1))
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    lr_ind = -2 * (ll(n00 + n10, n01 + n11, p) - ll(n00, n01, p01) - ll(n10, n11, p11))
    p_ind = float(stats.chi2.sf(lr_ind, 1))
    n, x = len(h), h.sum()
    lr_uc = -2 * (ll(n - x, x, a) - ll(n - x, x, x / n))
    return p_ind, float(stats.chi2.sf(lr_uc + lr_ind, 2))


def run_asset(asset, seeds):
    csv, out = C.asset_paths(asset)
    out = Path(out)
    od = out / "econ"
    od.mkdir(parents=True, exist_ok=True)
    df, feat, TG, info = load_data(csv)
    featv_raw = feat.values.astype(float)
    r = info["r"]
    cs = np.r_[0, np.cumsum(r)]
    loss = {}                     # loss name -> model -> list of arrays over windows
    sub = {}                      # case -> model -> list of non-overlapping hit arrays
    nfloor = {}
    for target in C.TARGETS:
        for w in range(len(C.WINDOWS)):
            W = prepare_window(featv_raw, TG, info, target, w)
            te, mu, sd = W["te"], W["mu"], W["sd"]
            yt, y_raw = W["y_std"][te], TG[target][te]
            P, nu = window_forecasts(out, target, w, W, info, seeds)
            for m, p in P.items():
                loss.setdefault(f"{target}|MSE", {}).setdefault(m, []).append((p - yt) ** 2)
                if target == "rv24":
                    s2 = np.exp(2 * (p * sd + mu))
                    ratio = np.exp(2 * y_raw) / s2
                    loss.setdefault("rv24|QLIKE", {}).setdefault(m, []).append(ratio - np.log(ratio) - 1)
                raw = p * sd + mu
                if target == "abs":
                    fl = raw < FLOOR * mu
                    sig = np.maximum(raw, FLOOR * mu) / t_abs_mean(nu)
                    zq = {a: -stats.t.ppf(a, nu) * np.sqrt((nu - 2) / nu) for a in ALPHAS}
                    R, hz, keep = r[te + 1], "1h", np.ones(len(te), bool)
                else:
                    fl = np.zeros(len(te), bool)
                    sig = np.sqrt(24) * (np.exp(raw) - 1e-6)
                    zq = {a: -stats.norm.ppf(a) for a in ALPHAS}
                    R, hz = cs[te + 25] - cs[te + 1], "24h"
                    keep = np.zeros(len(te), bool)
                    keep[::24] = True
                nfloor[(hz, m)] = nfloor.get((hz, m), 0) + int(fl.sum())
                for a in ALPHAS:
                    case = f"VaR{hz}_{int(a * 100)}pct"
                    tl, hit = tick(R, zq[a] * sig, a)
                    loss.setdefault(f"{case}|tick", {}).setdefault(m, []).append(tl)
                    sub.setdefault(case, {}).setdefault(m, []).append(hit[keep])
            print(f"  {asset} {target} w{w} done")

    bt, mcs_rows, dm_rows = [], [], []
    for case, d in sub.items():
        a = int(case.split("_")[1][:-3]) / 100
        hz = case[3:].split("_")[0]
        for m, hs in d.items():
            h = np.concatenate(hs)
            row = dict(asset=asset, case=case, model=m, n=len(h), hits=int(h.sum()), hit_rate=h.mean(),
                       p_kupiec=kupiec(h, a), n_floored=nfloor[(hz, m)],
                       mean_tick=np.concatenate(loss[f"{case}|tick"][m]).mean())
            if hz == "1h":
                row["p_ind"], row["p_cc"] = christoffersen(h, a)
            bt.append(row)
    for key, d in loss.items():
        L = pd.DataFrame({m: np.concatenate(v) for m, v in d.items()})
        bad = [m for m in L.columns if not np.isfinite(L[m].values).all()]
        if bad:                   # a model without finite forecasts is left out
            print(f"  {asset} {key}: excluded (non-finite losses): {bad}")
            L = L.drop(columns=bad)
        H = 1 if (key.startswith("abs") or key.startswith("VaR1h")) else 24
        blk = BLOCK["abs"] if H == 1 else BLOCK["rv24"]
        # a model whose losses are identical to an earlier model's (ValSelect choosing the same
        # expert in every window) enters the MCS once and inherits that model's result
        dup = {m: next((u for u in L.columns[:i] if np.array_equal(L[u].values, L[m].values)), None)
               for i, m in enumerate(L.columns)}
        U = [m for m in L.columns if dup[m] is None]
        mc = MCS(L[U].values, size=MCS_SIZE, reps=MCS_REPS, block_size=blk, method="r",
                 bootstrap="stationary", seed=0)
        mc.compute()
        pv = mc.pvalues.iloc[:, 0]
        inc = {U[i] for i in mc.included}
        for m in L.columns:
            src = dup[m] or m
            mcs_rows.append(dict(asset=asset, loss=key, model=m, mean_loss=L[m].mean(),
                                 in_mcs90=src in inc, mcs_p=float(pv.loc[U.index(src)]),
                                 duplicate_of=dup[m] or ""))
        if key.endswith("|tick"):
            for m in L.columns:
                if m == "Hybrid":
                    continue
                md, st, p = dm_test(L["Hybrid"].values, L[m].values, H)
                dm_rows.append(dict(asset=asset, loss=key, A="Hybrid", B=m, rel_diff_pct=100 * md / L[m].mean(),
                                    DM=st, p=p))
    bt, mcs_rows, dm_rows = pd.DataFrame(bt), pd.DataFrame(mcs_rows), pd.DataFrame(dm_rows)
    bt.to_csv(od / "V_backtests.csv", index=False)
    mcs_rows.to_csv(od / "V_mcs.csv", index=False)
    dm_rows.to_csv(od / "V_dm_tick.csv", index=False)
    return bt, mcs_rows, dm_rows


def summary(res):
    rows = []
    for asset, (bt, mc, dm) in res.items():
        h = mc[mc.model == "Hybrid"].set_index("loss")
        for key in h.index:
            case = key.split("|")[0]
            r = dict(asset=asset, hypothesis_asset=asset in HYP_ASSETS, loss=key,
                     Hybrid_in_mcs90=bool(h.loc[key, "in_mcs90"]), Hybrid_mcs_p=h.loc[key, "mcs_p"],
                     mcs_size=int(mc[(mc.loss == key)].in_mcs90.sum()))
            if key.endswith("|tick"):
                g = dm[(dm.loss == key) & (dm.B == "GARCH_S")].iloc[0]
                b = bt[(bt.case == case) & (bt.model == "Hybrid")].iloc[0]
                r.update(vs_GARCH_S_rel_diff_pct=g.rel_diff_pct, vs_GARCH_S_p=g.p, hit_rate=b.hit_rate,
                         p_kupiec=b.p_kupiec, p_cc=b.get("p_cc", np.nan))
            rows.append(r)
    s = pd.DataFrame(rows)
    t = s[s.loss.str.endswith("|tick") & s.hypothesis_asset].index
    s["vs_GARCH_S_p_holm"] = np.nan
    s.loc[t, "vs_GARCH_S_p_holm"] = holm(s.loc[t, "vs_GARCH_S_p"].values)
    s["E1"] = np.where(s.loss.str.endswith("|MSE"), s.Hybrid_in_mcs90, np.nan)
    tk = s.loss.str.endswith("|tick")
    s["E2"] = np.where(tk, s.Hybrid_in_mcs90, np.nan)
    s["E3"] = np.where(tk, (s.vs_GARCH_S_p_holm < 0.05) & (s.vs_GARCH_S_rel_diff_pct < 0), np.nan)
    s["E4"] = np.where(tk, s.p_kupiec >= 0.05, np.nan)
    s.to_csv(C.OUT / "econ_summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(s.round(4).to_string(index=False))
    hy = s[s.hypothesis_asset]
    for e, n in [("E1", "|MSE"), ("E2", "|tick"), ("E3", "|tick"), ("E4", "|tick")]:
        x = hy[hy.loss.str.endswith(n)][e].astype(bool)
        print(f"{e}: {x.sum()}/{len(x)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", nargs="+", default=HYP_ASSETS)
    ap.add_argument("--seeds", type=int, nargs="+", default=C.CONFIRMATORY_SEEDS)
    args = ap.parse_args()
    t0 = time.time()
    res = {a: run_asset(a, args.seeds) for a in args.assets}
    summary(res)
    print(f"done | {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
