"""Joint (multi-task) experiment: ONE model is trained on both targets at once.

Each input window carries an extra constant channel that identifies the task (-1: y_abs,
+1: y_rv24). The two tasks' rows are stacked into one feature tensor (task k, row t -> k*T + t),
so the unchanged training routine ``train_eval`` trains a single Mamba, a single Transformer and
a single hybrid on the union of both training sets (early stopping on the union of both
validation sets). The router sees the task channel in the last embedded step and can therefore
choose the expert per task as well as per input. Forecasts are split by task for evaluation.

Scaling: features are scaled with the robust scaler fitted on the rows before the end of the
shorter (rv24) training period, so no feature statistics come from the validation or test data
of either task; targets are standardised per task as in the single-task experiments.

Outputs (results[/ASSET]/joint or --out): preds/<w>_<model>_s<seed>.npz, and
  J1_mse_usage.csv   MSE per task and Transformer usage per task (full out-of-sample period)
  J2_tests.csv       DM / non-inferiority tests per task with Holm correction
  J3_regret.csv      regret per task relative to the better joint single-architecture model

    python run_joint.py --seeds 0 1 2 --out results/joint_exploratory          # exploratory, GBP/USD
    python run_joint.py --asset EURUSD --seeds 3 4 5                            # confirmatory
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mtr import config as C
from mtr.data import load_data, prepare_window, robust_scale
from mtr.stats import dm_test, ni_pvalue, holm
from mtr.training import train_eval, cached

MODELS = ["Mamba", "Transformer", "Hybrid"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asset", default=C.DEFAULT_ASSET)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--out", default=None, help="default: results[/ASSET]/joint")
    ap.add_argument("--seeds", type=int, nargs="+", default=C.CONFIRMATORY_SEEDS)
    ap.add_argument("--single-preds", default=None,
                    help="folder with the single-task forecasts for the comparison "
                         "(default: <asset results>/preds, or results/exploratory/preds for seeds 0-2)")
    a = ap.parse_args()
    csv, base = C.asset_paths(a.asset)
    a.csv = a.csv or csv
    a.base = Path(base)
    a.out = Path(a.out) if a.out else a.base / "joint"
    if a.single_preds is None:
        a.single_preds = (Path("results/exploratory/preds") if set(a.seeds) <= {0, 1, 2} and a.asset.upper() == "GBPUSD"
                          else a.base / "preds")
    a.single_preds = Path(a.single_preds)
    return a


def joint_window(featv_raw, TG, info, w):
    Wa, Wr = prepare_window(featv_raw, TG, info, "abs", w), prepare_window(featv_raw, TG, info, "rv24", w)
    if Wa is None or Wr is None:
        return None
    T = len(featv_raw)
    rows = np.arange(0, min(Wa["tr_fit"][-1], Wr["tr_fit"][-1]) + 1)
    fv = robust_scale(featv_raw, rows)
    F = np.vstack([np.c_[fv, -np.ones(T, np.float32)], np.c_[fv, np.ones(T, np.float32)]]).astype(np.float32)
    y = np.r_[Wa["y_std"], Wr["y_std"]].astype(np.float32)
    cat = lambda k: np.r_[Wa[k], T + Wr[k]]
    return dict(Fg=torch.as_tensor(F, device=C.DEVICE), y=y, tr=cat("tr_fit"), va=cat("va"), te=cat("te"),
                n_te_abs=len(Wa["te"]), Wa=Wa, Wr=Wr)


def main():
    a = parse_args()
    PRED = a.out / "preds"
    PRED.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df, feat, TG, info = load_data(a.csv)
    featv_raw = feat.values.astype(float)
    print(f"Device: {C.DEVICE} | asset {a.asset} | seeds {a.seeds} | out {a.out}")

    err = {tg: {} for tg in C.TARGETS}          # task -> model -> list of per-window error arrays
    use = {tg: {m: [] for m in MODELS} for tg in C.TARGETS}
    yt_all = {tg: [] for tg in C.TARGETS}
    for w in range(len(C.WINDOWS)):
        J = joint_window(featv_raw, TG, info, w)
        if J is None:
            continue
        print(f"=== window {w}: train {len(J['tr']):,} (both tasks) | val {len(J['va']):,} | test {len(J['te']):,} ===")
        n = J["n_te_abs"]
        yt = {"abs": J["Wa"]["y_std"][J["Wa"]["te"]], "rv24": J["Wr"]["y_std"][J["Wr"]["te"]]}
        for tg in C.TARGETS:
            yt_all[tg].append(yt[tg])
        for m in MODELS:
            outs = [cached(PRED / f"w{w}_{m}_s{s}.npz",
                           lambda m=m, s=s: train_eval(m, J["Fg"], J["y"], J["tr"], J["va"], J["te"], s))
                    for s in a.seeds]
            p = np.mean([o["pred"] for o in outs], 0)
            u = np.mean([o["use"] for o in outs], 0)
            for tg, sl in [("abs", slice(0, n)), ("rv24", slice(n, None))]:
                err[tg].setdefault(f"Joint_{m}", []).append((p[sl] - yt[tg]) ** 2)
                use[tg][m].append(float(u[sl].mean()))
        for tg in C.TARGETS:                                 # single-task models (separate per task)
            for m in MODELS:
                f = [a.single_preds / f"{tg}_w{w}_{m}_s{s}.npz" for s in a.seeds]
                if all(x.exists() for x in f):
                    p = np.mean([np.load(x)["pred"] for x in f], 0)
                    err[tg].setdefault(f"Single_{m}", []).append((p - yt[tg]) ** 2)
        print(f"[w{w}] done | {(time.time() - t0) / 60:.1f} min")

    rows, tests, reg = [], [], []
    for tg in C.TARGETS:
        H = C.TARGET_H[tg]
        nw = len(yt_all[tg])
        L = {k: np.concatenate(v) for k, v in err[tg].items() if len(v) == nw}
        for k, v in L.items():
            m = k.split("_", 1)[1]
            rows.append(dict(target=tg, model=k, MSE_all=v.mean(),
                             trans_usage=float(np.mean(use[tg][m])) if k.startswith("Joint") else np.nan))
        jm, jt = L["Joint_Mamba"].mean(), L["Joint_Transformer"].mean()
        better, worse = ("Joint_Mamba", "Joint_Transformer") if jm <= jt else ("Joint_Transformer", "Joint_Mamba")
        pairs = [("Joint_Mamba", "Joint_Transformer"), ("Joint_Hybrid", better), ("Joint_Hybrid", worse)]
        for s in ["Single_Mamba", "Single_Transformer", "Single_Hybrid"]:
            if s in L:
                pairs.append(("Joint_Hybrid", s))
        fam = []
        for x, y in pairs:
            md, st, p = dm_test(L[x], L[y], H)
            r = dict(target=tg, A=x, B=y, role=("better" if y == better else "worse" if y == worse and x == "Joint_Hybrid" else ""),
                     MSE_A=L[x].mean(), MSE_B=L[y].mean(), rel_diff_pct=100 * md / L[y].mean(), DM=st, p=p)
            for mg in C.NI_MARGINS:
                r[f"p_NI_{100 * mg:g}pct"] = ni_pvalue(L[x], L[y], H, mg)
            fam.append(r)
        fam = pd.DataFrame(fam)
        fam["p_holm"] = holm(fam["p"].values)
        tests.append(fam)
        best = min(jm, jt)
        for k in ["Joint_Mamba", "Joint_Transformer", "Joint_Hybrid"]:
            reg.append(dict(target=tg, model=k, regret_pct=100 * (L[k].mean() / best - 1)))
    J1, J2 = pd.DataFrame(rows), pd.concat(tests, ignore_index=True)
    J3 = pd.DataFrame(reg).pivot(index="model", columns="target", values="regret_pct")
    J3["worst_case"] = J3.max(1)
    J1.to_csv(a.out / "J1_mse_usage.csv", index=False)
    J2.to_csv(a.out / "J2_tests.csv", index=False)
    J3.reset_index().to_csv(a.out / "J3_regret.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print("\n=== MSE and Transformer usage per task ===\n" + J1.round(5).to_string(index=False))
    print("\n=== Tests (Holm within task) ===\n" + J2.round(4).to_string(index=False))
    print("\n=== Regret vs the better joint single-architecture model ===\n" + J3.round(3).to_string())
    print(f"\nCSV files in {a.out}/ | {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
