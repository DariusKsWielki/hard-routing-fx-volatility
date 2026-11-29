"""Summary table over all markets (run after run_main.py, run_extended.py and run_benchmarks.py
for every asset). Writes results/summary_all_assets.csv and prints it.

Pre-specified hypotheses (confirmatory seeds 3, 4, 5; full out-of-sample period):
  H1  the expert ranking depends on the task: Mamba more accurate for y_abs, Transformer for y_rv24
      (DM test Mamba vs Transformer, two-sided; supported if Holm p < 0.05 and the sign is as stated)
  H2  the hybrid is not worse than the better expert (the expert with the lower out-of-sample MSE)
      by more than 2% / 0.5% of its MSE (non-inferiority test; supported if Holm p < 0.05)
  H3  the hybrid is more accurate than the worse expert (DM, two-sided; supported if Holm p < 0.05
      and the hybrid's MSE is lower)
Holm correction within each market over the 8 tests (H1, H2 at 2%, H2 at 0.5%, H3; two targets).

    python make_summary.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mtr import config as C
from mtr.stats import holm

EXPECTED_BETTER = {"abs": "Mamba", "rv24": "Transformer"}


def row_of(t, target, a, b):
    r = t[(t.target == target) & (t.A == a) & (t.B == b)]
    return r.iloc[0] if len(r) else None


def asset_rows(asset):
    _, out = C.asset_paths(asset)
    ext = out / "extended"
    if not (ext / "B_claims.csv").exists():
        print(f"{asset}: no results in {out}, skipped")
        return []
    A = pd.read_csv(ext / "A_mse_overall_and_windows.csv")
    B = pd.read_csv(ext / "B_claims.csv")
    K = pd.read_csv(ext / "K_claims_with_static.csv") if (ext / "K_claims_with_static.csv").exists() else None
    F = pd.read_csv(ext / "F_regret.csv").set_index("model")
    J = pd.read_csv(ext / "J_valselect_choice.csv")
    U = pd.read_csv(out / "7_mse_full_oos_and_usage.csv")
    M = out / "benchmarks" / "M_claims_benchmarks.csv"
    M = pd.read_csv(M) if M.exists() else None

    rows, tests = [], []
    for target in C.TARGETS:
        mse = A[A.target == target].set_index("model")["MSE_all"]
        better = "Mamba" if mse["Mamba"] <= mse["Transformer"] else "Transformer"
        worse = "Transformer" if better == "Mamba" else "Mamba"
        h1 = row_of(B, target, "Mamba", "Transformer")
        h2 = row_of(B, target, "Hybrid", better)
        h3 = row_of(B, target, "Hybrid", worse)
        h1_sign = (h1.rel_diff_pct < 0) if EXPECTED_BETTER[target] == "Mamba" else (h1.rel_diff_pct > 0)
        r = dict(asset=asset, target=target,
                 MSE_Mamba=mse["Mamba"], MSE_Transformer=mse["Transformer"], MSE_Hybrid=mse["Hybrid"],
                 better_expert=better, expected_better=EXPECTED_BETTER[target],
                 H1_rel_diff_M_vs_T_pct=h1.rel_diff_pct, H1_sign_as_expected=bool(h1_sign), H1_p=h1.p,
                 H2_rel_diff_vs_better_pct=h2.rel_diff_pct, H2_p_NI_2pct=h2["p_NI_2pct"],
                 H2_p_NI_0_5pct=h2["p_NI_0.5pct"],
                 H3_rel_diff_vs_worse_pct=h3.rel_diff_pct, H3_p=h3.p,
                 trans_usage_hybrid=float(U[(U.target == target) & (U.model == "Hybrid")]["trans_usage"].iloc[0]),
                 ValSelect_choices="/".join(J[J.target == target].sort_values("window")["ValSelect_choice"]),
                 regret_Hybrid_pct=F.loc["Hybrid", target], regret_ValSelect_pct=F.loc["ValSelect", target],
                 regret_AvgMT_pct=F.loc["AvgMT", target])
        avg = row_of(B, target, "Hybrid", "AvgMT")
        r.update(vs_AvgMT_rel_diff_pct=avg.rel_diff_pct, vs_AvgMT_p_holm_B=avg.p_holm)
        if K is not None:
            s = row_of(K, target, "Hybrid", "StaticHybrid")
            if s is not None:
                r.update(MSE_StaticHybrid=s.MSE_B, vs_Static_rel_diff_pct=s.rel_diff_pct, vs_Static_p=s.p,
                         vs_Static_p_holm_K=s.p_holm, vs_Static_p_NI_2pct=s["p_NI_2pct"],
                         vs_Static_p_NI_0_5pct=s["p_NI_0.5pct"])
        if M is not None:
            for g in ["GARCH", "EGARCH", "GARCH_S", "EGARCH_S"]:
                q = M[(M.target == target) & (M.loss == "MSE") & (M.A == "Hybrid") & (M.B == g)]
                if len(q):
                    q = q.iloc[0]
                    r.update({f"MSE_{g}": q.loss_B, f"vs_{g}_rel_diff_pct": q.rel_diff_pct,
                              f"vs_{g}_p_holm": q.p_holm})
            alt = "QLIKE" if target == "rv24" else "MAE"
            for g in ["Mamba", "Transformer", "StaticHybrid", "GARCH_S"]:
                q = M[(M.target == target) & (M.loss == alt) & (M.A == "Hybrid") & (M.B == g)]
                if len(q):
                    r.update({f"{alt}_vs_{g}_rel_diff_pct": q.iloc[0].rel_diff_pct,
                              f"{alt}_vs_{g}_p_holm": q.iloc[0].p_holm})
        rows.append(r)
        i = len(rows) - 1
        tests += [(i, "H1_p_holm", h1.p), (i, "H2_2pct_p_holm", h2["p_NI_2pct"]),
                  (i, "H2_0_5pct_p_holm", h2["p_NI_0.5pct"]), (i, "H3_p_holm", h3.p)]
    adj = holm([t[2] for t in tests])
    for (i, name, _), p in zip(tests, adj):
        rows[i][name] = p
    for r in rows:
        r["H1_supported"] = bool(r["H1_p_holm"] < 0.05 and r["H1_sign_as_expected"])
        r["H2_2pct_supported"] = bool(r["H2_2pct_p_holm"] < 0.05)
        r["H2_0_5pct_supported"] = bool(r["H2_0_5pct_p_holm"] < 0.05)
        r["H3_supported"] = bool(r["H3_p_holm"] < 0.05 and r["H3_rel_diff_vs_worse_pct"] < 0)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", nargs="+", default=C.ASSETS)
    ap.add_argument("--out", default=str(C.OUT / "summary_all_assets.csv"))
    a = ap.parse_args()
    rows = [r for asset in a.assets for r in asset_rows(asset)]
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 80); pd.set_option("display.max_rows", 200)
    show = ["asset", "target", "MSE_Mamba", "MSE_Transformer", "MSE_Hybrid", "MSE_StaticHybrid",
            "H1_rel_diff_M_vs_T_pct", "H1_p_holm", "H1_supported", "H2_p_NI_2pct", "H2_2pct_p_holm",
            "H2_0_5pct_p_holm", "H2_2pct_supported", "H2_0_5pct_supported", "H3_rel_diff_vs_worse_pct",
            "H3_p_holm", "H3_supported", "trans_usage_hybrid", "vs_Static_rel_diff_pct", "vs_Static_p_holm_K",
            "vs_GARCH_rel_diff_pct", "vs_GARCH_p_holm", "vs_GARCH_S_rel_diff_pct", "vs_GARCH_S_p_holm"]
    print(df[[c for c in show if c in df]].round(4).T.to_string(header=False))
    print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
