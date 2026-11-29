"""Counts the pre-registered joint hypotheses J1-J4 (PREREG_joint.md) over all markets from the
J*_*.csv files written by run_joint.py --seeds 3 4 5. Writes results/joint_summary.csv.

    python make_joint_summary.py
"""
from pathlib import Path

import pandas as pd

from mtr import config as C

ASSETS = ["GBPUSD", "EURUSD", "USDJPY", "EURGBP"]
ALPHA = 0.05


def main():
    rows = []
    for a in ASSETS:
        d = Path(C.asset_paths(a)[1]) / "joint"
        J1, J2, J3 = (pd.read_csv(d / f) for f in ["J1_mse_usage.csv", "J2_tests.csv", "J3_regret.csv"])
        use = J1[J1.model == "Joint_Hybrid"].set_index("target").trans_usage
        reg = J3.set_index("model").worst_case
        j4 = bool(reg["Joint_Hybrid"] < min(reg["Joint_Mamba"], reg["Joint_Transformer"]))
        for tg in C.TARGETS:
            t = J2[(J2.target == tg) & (J2.A == "Joint_Hybrid")]
            b = t[t.role == "better"].iloc[0]
            w = t[t.role == "worse"].iloc[0]
            rows.append(dict(asset=a, target=tg, trans_usage_abs=use["abs"], trans_usage_rv24=use["rv24"],
                             J1=bool(use["rv24"] > use["abs"]), better=b.B, worse=w.B,
                             rel_diff_vs_better_pct=b.rel_diff_pct, p_NI_2pct=b["p_NI_2pct"],
                             p_NI_05pct=b["p_NI_0.5pct"], J2_2pct=bool(b["p_NI_2pct"] < ALPHA),
                             J2_05pct=bool(b["p_NI_0.5pct"] < ALPHA),
                             rel_diff_vs_worse_pct=w.rel_diff_pct, p_holm_vs_worse=w.p_holm,
                             J3=bool(w.p_holm < ALPHA and w.rel_diff_pct < 0),
                             worst_regret_Hybrid=reg["Joint_Hybrid"], worst_regret_Mamba=reg["Joint_Mamba"],
                             worst_regret_Transformer=reg["Joint_Transformer"], J4=j4))
    s = pd.DataFrame(rows)
    s.to_csv(C.OUT / "joint_summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(s.round(4).to_string(index=False))
    m = s.drop_duplicates("asset")
    print(f"\nJ1 {m.J1.sum()}/{len(m)} markets | J2 (2%) {s.J2_2pct.sum()}/{len(s)} | J2 (0.5%) {s.J2_05pct.sum()}/{len(s)}"
          f" | J3 {s.J3.sum()}/{len(s)} | J4 {m.J4.sum()}/{len(m)} markets")


if __name__ == "__main__":
    main()
