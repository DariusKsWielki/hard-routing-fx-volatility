"""Figures of the extended study, readable in black-and-white print (grey levels, line styles,
marker shapes and hatching instead of colour). Run after run_all_assets.sh and benchmark_latency.py.

  FigA_router_usage      7-day share of inputs routed to the Transformer, all markets and targets
  FigB_cross_market      relative MSE differences behind H1-H3 and vs StaticHybrid, all markets
  FigC_latency           measured time per input vs window length (CPU and GPU, batch 1 and 256)
  FigD_crisis_forecast   y_rv24 forecasts in the 2022 gilt crisis (GBP/USD)
  FigE_regimes           Mamba vs Transformer in pre-defined regimes (GBP/USD), hatched if robust

    python make_figures_v2.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from mtr import config as C
from mtr.data import load_data, prepare_window
from mtr.training import numpy_baselines

TNAME = {"abs": r"$y_{abs}$ (1 h)", "rv24": r"$y_{rv24}$ (24 h)"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "grid.color": "0.6"})


def save(fig, path, dpi):
    fig.savefig(path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(path.with_suffix(".tif"), dpi=dpi, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("saved", path.with_suffix(".png"))


def pair_name(a):
    return f"{a[:3]}/{a[3:]}"


def fig_router_usage(assets, seeds, FIG, dpi):
    fig, ax = plt.subplots(len(assets), 2, figsize=(9, 1.6 * len(assets) + 0.4), sharex=True, sharey=True, squeeze=False)
    for i, asset in enumerate(assets):
        csv, out = C.asset_paths(asset)
        if not (Path(out) / "preds").exists():
            continue
        df, feat, TG, info = load_data(csv)
        fv = feat.values.astype(float)
        d_all = pd.to_datetime(info["dates"])
        for j, target in enumerate(C.TARGETS):
            tt, sel = [], []
            for w in range(len(C.WINDOWS)):
                W = prepare_window(fv, TG, info, target, w)
                hs = [np.load(Path(out) / "preds" / f"{target}_w{w}_Hybrid_s{s}.npz") for s in seeds]
                tt.append(W["te"]); sel.append(np.mean([o["prob"] > 0.5 for o in hs], 0))
            tt, sel = np.concatenate(tt), np.concatenate(sel)
            roll = pd.Series(sel, index=d_all[tt + 1]).rolling("7D").mean()
            a = ax[i, j]
            a.fill_between(roll.index, 0, 100 * roll.values, step="post", color="0.6", lw=0)
            a.plot(roll.index, 100 * roll.values, color="k", lw=0.4)
            a.set_ylim(0, 102)
            for ts, _ in C.WINDOWS[1:]:
                a.axvline(pd.Timestamp(ts), color="k", ls="--", lw=0.7)
            a.set_title(f"{pair_name(asset)}, {TNAME[target]}", fontsize=8, loc="left")
            if j == 0:
                a.set_ylabel("Transformer [%]")
    ax[-1, 0].xaxis.set_major_locator(mdates.YearLocator())
    ax[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    save(fig, FIG / "FigA_router_usage", dpi)


def fig_cross_market(summary, FIG, dpi):
    s = pd.read_csv(summary)
    comps = [("H1_rel_diff_M_vs_T_pct", "Mamba vs Transformer (H1)", "o", "k"),
             ("H2_rel_diff_vs_better_pct", "Hybrid vs better expert (H2)", "s", "w"),
             ("H3_rel_diff_vs_worse_pct", "Hybrid vs worse expert (H3)", "^", "0.5"),
             ("vs_Static_rel_diff_pct", "Hybrid vs static hybrid", "D", "0.8")]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    assets = list(dict.fromkeys(s.asset))
    for a, target in zip(axs, C.TARGETS):
        q = s[s.target == target].set_index("asset").reindex(assets)
        y = np.arange(len(assets))
        for k, (col, lab, mk, fc) in enumerate(comps):
            if col in q:
                a.scatter(q[col], y + (k - 1.5) * 0.17, marker=mk, facecolor=fc, edgecolor="k", s=30, label=lab, zorder=3)
        a.axvline(0, color="k", lw=0.8)
        a.set_yticks(y)
        a.set_yticklabels([pair_name(x) for x in assets])
        a.invert_yaxis()
        a.set_title(TNAME[target])
        a.set_xlabel("MSE(A) / MSE(B) − 1 [%]   (negative: A more accurate)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save(fig, FIG / "FigB_cross_market", dpi)


def fig_latency(lat, FIG, dpi):
    d = pd.read_csv(lat)
    sty = {"Mamba": ("-", "o", "k"), "Transformer": ("--", "s", "k"), "StaticHybrid": (":", "D", "k"),
           "AvgMT": ("-.", "v", "0.45"), "Hybrid_p0.21": ("-", "^", "0.45"), "Hybrid_p0.99": ("--", "x", "0.45")}
    lab = {"Hybrid_p0.21": "Hybrid, 21% Transformer", "Hybrid_p0.99": "Hybrid, 99% Transformer",
           "AvgMT": "Expert average", "StaticHybrid": "Static hybrid"}
    devs = [x for x in ["cpu", "cuda"] if x in set(d.device)]
    bs = sorted(set(d.batch))
    fig, axs = plt.subplots(len(bs), len(devs), figsize=(4.4 * len(devs), 3.0 * len(bs)), squeeze=False)
    for i, b in enumerate(bs):
        for j, dev in enumerate(devs):
            a = axs[i, j]
            q = d[(d.device == dev) & (d.batch == b)]
            for m, (ls, mk, c) in sty.items():
                r = q[q.model == m].sort_values("L")
                if len(r):
                    a.plot(r.L, r.ms_per_input, ls=ls, marker=mk, color=c, mfc="w" if c == "k" else c,
                           ms=4, lw=1, label=lab.get(m, m))
            a.set_xscale("log"); a.set_yscale("log")
            a.set_xticks([48, 96, 192, 336, 720]); a.set_xticklabels([48, 96, 192, 336, 720])
            a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            hw = q.hardware.iloc[0] if len(q) else dev
            a.set_title(f"{'GPU' if dev == 'cuda' else 'CPU'} ({hw}), batch {b}", fontsize=8, loc="left")
            a.set_xlabel("window length L"); a.set_ylabel("ms per input (median)")
    axs[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, FIG / "FigC_latency", dpi)


def fig_crisis(seeds, FIG, dpi):
    csv, out = C.asset_paths("GBPUSD")
    df, feat, TG, info = load_data(csv)
    fv = feat.values.astype(float)
    d_all = pd.to_datetime(info["dates"])
    target, w = "rv24", 1
    W = prepare_window(fv, TG, info, target, w)
    te, sd, mu = W["te"], W["sd"], W["mu"]
    P = {m: np.mean([np.load(Path(out) / "preds" / f"{target}_w{w}_{m}_s{s}.npz")["pred"] for s in seeds], 0)
         for m in ["Hybrid", "Mamba", "Transformer"]}
    P["HAR"] = numpy_baselines(W["featv"], info, W["y_std"], W["tr_fit"], te, target)["HAR"]
    g = Path(out) / "preds_garch" / f"{target}_w{w}_GARCH_S.npz"
    if g.exists():
        P["GARCH-S"] = np.load(g)["pred"]
    P["Realised"] = (TG[target][te] - mu) / sd          # unclipped realised value
    dd = pd.DatetimeIndex(d_all[te])
    m = (dd >= pd.Timestamp(C.FORECAST_PLOT[0])) & (dd < pd.Timestamp(C.FORECAST_PLOT[1]))
    s = pd.DataFrame({k: v[m] * sd + mu for k, v in P.items()}, index=dd[m])
    s = s[~s.index.duplicated()].resample("1h").asfreq()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(s.index, s["Realised"], color="0.65", lw=2.2, label="Realised (next 24 h)")
    sty = {"Hybrid": dict(color="k", lw=1.4), "Transformer": dict(color="k", lw=0.9, ls="--"),
           "Mamba": dict(color="k", lw=0.9, ls=":"), "HAR": dict(color="0.4", lw=0.9, ls="-."),
           "GARCH-S": dict(color="0.4", lw=0.9, ls=(0, (5, 1, 1, 1, 1, 1)))}
    for k, st in sty.items():
        if k in s:
            ax.plot(s.index, s[k], label=k, **st)
    ev = pd.Timestamp("2022-09-23")
    ax.axvline(ev, color="k", lw=0.6, ls="--")
    ax.text(ev, ax.get_ylim()[1], " mini-budget (23 Sep)", va="top", fontsize=8)
    ax.set_ylabel("log realised volatility (24 h)")
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 8, 15, 22]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_xlabel("2022")
    ax.legend(ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout()
    save(fig, FIG / "FigD_crisis_forecast", dpi)


def fig_regimes(FIG, dpi):
    _, out = C.asset_paths("GBPUSD")
    lab = {"vol_low": "Low volatility", "vol_mid": "Medium volatility", "vol_high": "High volatility",
           "atr_top10": "ATR top decile (1 window)", "sess_asia_00-07": "Asian session 00–07",
           "sess_london_07-12": "London 07–12", "sess_overlap_12-16": "London–NY overlap 12–16",
           "sess_ny_16-21": "New York 16–21", "sess_late_21-24": "Late trading 21–24",
           "mini_budget_2022": "Mini-budget 2022 (1 window)"}
    pooled = pd.read_csv(Path(out) / "extended" / "H_regimes_pooled.csv")
    pm = pooled[(pooled.A == "Mamba") & (pooled.B == "Transformer") & pooled.regime.isin(list(lab))]
    order = list(lab)[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for a, tg in zip(axs, C.TARGETS):
        q = pm[pm.target == tg].set_index("regime").reindex(order)
        rob = q["robust"].astype(object).fillna(False).astype(bool)
        bars = a.barh([lab[r] for r in order], q["mean_rel_pct"], color=["0.25" if r else "0.75" for r in rob],
                      edgecolor="k", lw=0.5)
        for b_, r in zip(bars, rob):
            if r:
                b_.set_hatch("///")
        a.axvline(0, color="k", lw=0.8)
        a.set_title(TNAME[tg])
        a.set_xlabel("MSE(Mamba) / MSE(Transformer) − 1 [%]\n← Mamba more accurate | Transformer more accurate →", fontsize=8)
    fig.tight_layout()
    save(fig, FIG / "FigE_regimes", dpi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", nargs="+", default=C.ASSETS)
    ap.add_argument("--seeds", type=int, nargs="+", default=C.CONFIRMATORY_SEEDS)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--only", nargs="+", default=["A", "B", "C", "D", "E"])
    a = ap.parse_args()
    FIG = C.OUT / "figures_v2"
    FIG.mkdir(parents=True, exist_ok=True)
    if "A" in a.only:
        fig_router_usage(a.assets, a.seeds, FIG, a.dpi)
    if "B" in a.only and (C.OUT / "summary_all_assets.csv").exists():
        fig_cross_market(C.OUT / "summary_all_assets.csv", FIG, a.dpi)
    if "C" in a.only and (C.OUT / "latency.csv").exists():
        fig_latency(C.OUT / "latency.csv", FIG, a.dpi)
    if "D" in a.only:
        fig_crisis(a.seeds, FIG, a.dpi)
    if "E" in a.only:
        fig_regimes(FIG, a.dpi)


if __name__ == "__main__":
    main()
