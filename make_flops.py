"""Theoretical forward cost (MFLOP per input) of all compared architectures, using the
counting rules of mtr/stats.py, and the expected cost of the hard-routed hybrid at the
Transformer shares actually learned on each market and target (from summary_all_assets.csv).

Writes results/flops_extended.csv (cost vs window length L) and results/flops_by_asset.csv.

    python make_flops.py
"""
import pandas as pd

from mtr import config as C
from mtr.stats import flops_table_extended


def main():
    ext = flops_table_extended()
    ext.to_csv(C.OUT / "flops_extended.csv", index=False)
    s = pd.read_csv(C.OUT / "summary_all_assets.csv")
    base = flops_table_extended(shares=())
    rows = []
    for _, r in s.iterrows():
        p = float(r.trans_usage_hybrid)
        for _, b in base.iterrows():
            hyb = flops_table_extended(shares=(p,)).set_index("N").loc[b.N].iloc[-1]
            rows.append(dict(asset=r.asset, target=r.target, N=int(b.N), trans_usage=p,
                             Hybrid_MFLOP=hyb, Mamba_MFLOP=b.Mamba_MFLOP, Transformer_MFLOP=b.Transformer_MFLOP,
                             StaticHybrid_MFLOP=b.StaticHybrid_MFLOP, AvgMT_MFLOP=b.AvgMT_MFLOP,
                             saving_vs_Transformer_pct=100 * (1 - hyb / b.Transformer_MFLOP),
                             saving_vs_AvgMT_pct=100 * (1 - hyb / b.AvgMT_MFLOP),
                             saving_vs_StaticHybrid_pct=100 * (1 - hyb / b.StaticHybrid_MFLOP)))
    by = pd.DataFrame(rows)
    by.to_csv(C.OUT / "flops_by_asset.csv", index=False)
    pd.set_option("display.width", 220)
    print(ext.round(3).to_string(index=False))
    print(by[by.N.isin([48, 720])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
