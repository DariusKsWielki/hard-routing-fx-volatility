"""Volatility benchmarks and alternative loss functions (run after run_main.py and run_extended.py).

  * GARCH(1,1) and EGARCH(1,1) with Student-t innovations on hourly returns, estimated on the
    training period of each window and run through the test period with fixed parameters
    (mtr/garch.py); GARCH_S / EGARCH_S are the same models after an hour-of-day volatility
    adjustment estimated on the training period;
  * losses: MSE on the standardised target (as in the main tables) for both targets,
    MAE for y_abs and QLIKE for y_rv24:
        sigma2_hat = exp(2 * (pred * sd + mu)),  sigma2 = exp(2 * y),
        QLIKE = sigma2 / sigma2_hat - log(sigma2 / sigma2_hat) - 1;
  * Diebold-Mariano tests with HAC variance on the loss differences, non-inferiority at 0.5% and 2%,
    Holm correction within each (target, loss) family.

Neural forecasts are the seed averages of the cached forecasts (results[/ASSET]/preds and
preds_extended); GARCH forecasts are cached in preds_garch.

    python run_benchmarks.py --seeds 3 4 5
    python run_benchmarks.py --asset EURUSD --seeds 3 4 5
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mtr import config as C
from mtr.data import load_data, prepare_window
from mtr.garch import garch_forecasts, to_target
from mtr.stats import dm_test, ni_pvalue, holm
from mtr.training import numpy_baselines

GARCH_MODELS = {"GARCH": ("GARCH", False), "EGARCH": ("EGARCH", False),
                "GARCH_S": ("GARCH", True), "EGARCH_S": ("EGARCH", True)}
COMPARATORS = ["Mamba", "Transformer", "StaticHybrid", "AvgMT", "ValSelect", "HAR"] + list(GARCH_MODELS)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asset", default=C.DEFAULT_ASSET)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=C.CONFIRMATORY_SEEDS)
    ap.add_argument("--targets", nargs="+", default=C.TARGETS)
    return C.apply_asset(ap.parse_args())


def qlike(pred_std, y_raw, mu, sd):
    s2_hat = np.exp(2 * (pred_std * sd + mu))
    ratio = np.exp(2 * y_raw) / s2_hat
    return ratio - np.log(ratio) - 1


def main():
    args = parse_args()
    C.OUT = Path(args.out)
    PRED, PRED_X, PRED_G, OUT = C.OUT / "preds", C.OUT / "preds_extended", C.OUT / "preds_garch", C.OUT / "benchmarks"
    for p in (PRED_G, OUT):
        p.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df, feat, TG, info = load_data(args.csv)
    featv_raw = feat.values.astype(float)

    loss_rows, claim_rows, par_rows = [], [], []
    for target in args.targets:
        H = C.TARGET_H[target]
        losses = {}                                     # loss name -> model -> list over windows
        for w in range(len(C.WINDOWS)):
            W = prepare_window(featv_raw, TG, info, target, w)
            if W is None:
                continue
            te, va, y_std, mu, sd = W["te"], W["va"], W["y_std"], W["mu"], W["sd"]
            yt, yv, y_raw = y_std[te], y_std[va], TG[target][te]
            P, PV = {}, {}
            for m in ["Mamba", "Transformer", "Hybrid"]:
                outs = [np.load(PRED / f"{target}_w{w}_{m}_s{s}.npz") for s in args.seeds]
                P[m] = np.mean([o["pred"] for o in outs], 0)
                PV[m] = np.mean([o["pred_va"] for o in outs], 0)
            sh = [PRED_X / f"{target}_w{w}_StaticHybrid_s{s}.npz" for s in args.seeds]
            if all(f.exists() for f in sh):
                P["StaticHybrid"] = np.mean([np.load(f)["pred"] for f in sh], 0)
            vm = {m: np.mean((PV[m] - yv) ** 2) for m in ["Mamba", "Transformer"]}
            P["ValSelect"] = P[min(vm, key=vm.get)]
            P["AvgMT"] = 0.5 * (P["Mamba"] + P["Transformer"])
            P["HAR"] = numpy_baselines(W["featv"], info, y_std, W["tr_fit"], te, target)["HAR"]
            for name, (kind, seas) in GARCH_MODELS.items():
                f = PRED_G / f"{target}_w{w}_{name}.npz"
                if not f.exists():
                    t1 = time.time()
                    fc = garch_forecasts(info["r"], info["dates"], te, W["ts"], kind, seasonal=seas)
                    raw = to_target(fc, target)
                    np.savez(f, pred=np.clip((raw - mu) / sd, -C.CLIP_Z, C.CLIP_Z), raw=raw,
                             params=fc["params"].values, param_names=np.array(fc["params"].index, dtype=str),
                             converged=fc["converged"], n_fit=fc["n_fit"])
                    print(f"  {target} w{w} {name:<9} fitted in {time.time() - t1:4.0f}s")
                g = np.load(f, allow_pickle=False)
                # a non-finite forecast (simulation overflow with heavy tails) is replaced by the
                # previous forecast; the number of replacements is reported in N_garch_params.csv
                pred = pd.Series(g["pred"])
                bad = int((~np.isfinite(pred)).sum())
                P[name] = pred.where(np.isfinite(pred)).ffill().bfill().values
                par_rows.append(dict(target=target, window=w, model=name, converged=int(g["converged"]),
                                     n_fit=int(g["n_fit"]), n_nonfinite_replaced=bad,
                                     **dict(zip(g["param_names"], g["params"]))))
            L = {"MSE": {k: (v - yt) ** 2 for k, v in P.items()}}
            if target == "abs":
                L["MAE"] = {k: np.abs(v - yt) for k, v in P.items()}
            else:
                L["QLIKE"] = {k: qlike(v, y_raw, mu, sd) for k, v in P.items()}
            for ln, d in L.items():
                for k, v in d.items():
                    losses.setdefault(ln, {}).setdefault(k, []).append(v)
                    loss_rows.append(dict(target=target, loss=ln, window=w, model=k, value=v.mean()))
            print(f"[{target} w{w}] done | elapsed {(time.time() - t0) / 60:.1f} min")

        for ln, d in losses.items():
            n_w = max(len(v) for v in d.values())
            Lc = {k: np.concatenate(v) for k, v in d.items() if len(v) == n_w}
            for k, v in Lc.items():
                loss_rows.append(dict(target=target, loss=ln, window="all", model=k, value=v.mean()))
            rows = []
            for a, b in [("Mamba", "Transformer")] + [("Hybrid", c) for c in COMPARATORS]:
                if a not in Lc or b not in Lc:
                    continue
                md, st, p = dm_test(Lc[a], Lc[b], H)
                r = dict(target=target, loss=ln, A=a, B=b, loss_A=Lc[a].mean(), loss_B=Lc[b].mean(),
                         rel_diff_pct=100 * md / Lc[b].mean(), DM=st, p=p)
                for mg in C.NI_MARGINS:
                    r[f"p_NI_{100 * mg:g}pct"] = ni_pvalue(Lc[a], Lc[b], H, mg)
                rows.append(r)
            rows = pd.DataFrame(rows)
            rows["p_holm"] = holm(rows["p"].values)
            claim_rows.append(rows)

    lt = pd.DataFrame(loss_rows)
    wide = lt.pivot_table(index=["target", "loss", "model"], columns="window", values="value", aggfunc="first")
    wide.columns = [f"w{c}" if c != "all" else "all_OOS" for c in wide.columns]
    cl = pd.concat(claim_rows, ignore_index=True)
    par = pd.DataFrame(par_rows).drop_duplicates(["target", "window", "model"])
    wide.reset_index().to_csv(OUT / "L_losses.csv", index=False)
    cl.to_csv(OUT / "M_claims_benchmarks.csv", index=False)
    par.to_csv(OUT / "N_garch_params.csv", index=False)

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)
    print("\n=== Losses (full out-of-sample period and by window) ===")
    print(wide.round(5).to_string())
    print("\n=== DM-HAC tests on loss differences (Holm within target x loss) ===")
    print(cl.round(4).to_string(index=False))
    print("\n=== GARCH parameters (returns x 1000) ===")
    print(par.round(4).to_string(index=False))
    print(f"\nCSV files in {OUT}/ | elapsed {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
