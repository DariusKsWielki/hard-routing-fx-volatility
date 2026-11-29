"""Cost-accuracy frontier of the attention-usage penalty (PREREG_lambda.md), black-and-white readable.

Reads results/lambda_summary.csv (written by run_lambda_analysis.py) and writes
results/figures_v2/FigL_lambda_frontier.png/.tif: for every market the expected saving in FLOPs relative to the
Transformer (x) against the relative MSE difference to the Transformer (y) for lambda = 0, 0.001, 0.003, 0.01,
with the Mamba expert as the low-cost end point and the 2% non-inferiority margin.

    python make_figure_lambda.py
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mtr import config as C

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "grid.color": "0.6"})
STYLE = {"GBPUSD": ("0.0", "-", "o"), "EURUSD": ("0.35", "--", "s"),
         "USDJPY": ("0.55", "-.", "^"), "EURGBP": ("0.2", ":", "D")}


def main(dpi=300):
    R = pd.read_csv(C.OUT / "lambda_summary.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for a, g in R.groupby("asset", sort=False):
        g = g.sort_values("lam")
        col, ls, mk = STYLE[a]
        lab = f"{a[:3]}/{a[3:]}"
        ax.plot(g.saving_vs_Transformer_pct, g.vs_Transformer_rel_pct, color=col, ls=ls, marker=mk, ms=4.5, lw=1.1,
                label=lab)
        # Mamba end point: relative MSE of Mamba vs Transformer, saving of Mamba vs Transformer
        q = g.iloc[0]
        mse_m = q.MSE / (1 + q.vs_Mamba_rel_pct / 100)
        mse_t = q.MSE / (1 + q.vs_Transformer_rel_pct / 100)
        sav_m = 100 * (1 - C_MAMBA / q.MFLOP_Transformer)
        ax.plot(sav_m, 100 * (mse_m / mse_t - 1), color=col, marker=mk, ms=6, mfc="white", ls="none")
        last = g.iloc[-1]
        ax.annotate("λ=0.01", (last.saving_vs_Transformer_pct, last.vs_Transformer_rel_pct), fontsize=7,
                    xytext=(4, -2), textcoords="offset points", color="0.3")
    ax.axhline(0, color="0.3", lw=0.7)
    ax.axhline(2, color="0.3", lw=0.7, ls=(0, (4, 3)))
    ax.text(1, 2.08, "2% non-inferiority margin", fontsize=7, color="0.3", va="bottom")
    ax.set_xlabel("FLOP saving relative to the Transformer at L = 48 (%)")
    ax.set_ylabel("MSE relative to the Transformer (%)")
    ax.plot([], [], color="0.4", marker="o", mfc="white", ls="none", label="Mamba expert")
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    out = C.OUT / "figures_v2" / "FigL_lambda_frontier"
    fig.savefig(out.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(out.with_suffix(".tif"), dpi=dpi, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    print("saved", out.with_suffix(".png"))


fba = pd.read_csv(C.OUT / "flops_by_asset.csv")
C_MAMBA = float(fba[(fba.N == 48) & (fba.target == "rv24")].iloc[0].Mamba_MFLOP)

if __name__ == "__main__":
    main()
