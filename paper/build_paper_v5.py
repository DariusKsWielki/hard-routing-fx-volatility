"""Builds manuscript version 5 (.docx): version 4 plus the joint (multi-task) model, the Model
Confidence Set and Value-at-Risk evaluation, the descriptive analysis of the router's decisions
and a revised framing (abstract, introduction, limitations, conclusions, declarations).

    python paper/build_paper_v5.py --out ../paper/Mamba_Transformer_Router_v5.docx

Description of the version 4 builder this file was derived from:

Builds the extended manuscript (.docx) from the previous version and the result files.

Every number in the new text and tables is read from the CSV files written by run_main.py,
run_extended.py, run_benchmarks.py, make_summary.py, make_flops.py and check_data.py (and from
the cached forecasts for the out-of-sample sizes); nothing is typed in by hand. Paragraphs of
the previous version that are kept unchanged (methodology, equations in OMML) are copied
from that file.

    python paper/build_paper.py --v3 ../paper/Mamba_Transformer_Router_final_v3.docx \
        --out ../paper/Mamba_Transformer_Router_v4.docx
"""
import argparse
import copy
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import docx
from docx.shared import Inches
from docx.oxml import parse_xml
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtr import config as C                     # noqa: E402

RES = ROOT / "results"
ASSETS = C.ASSETS
PAIR = {a: f"{a[:3]}/{a[3:]}" for a in ASSETS}
W_NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" ' \
       'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
MINUS = "−"

# ----------------------------------------------------------------------------- numbers


def out_dir(a):
    return C.asset_paths(a)[1] if not str(C.asset_paths(a)[1]).startswith("results") else ROOT / C.asset_paths(a)[1]


def rd(path):
    return pd.read_csv(path)


def pct(x, d=2, sign=True):
    s = f"{abs(x):.{d}f}%"
    if not sign:
        return s
    return (MINUS if x < 0 else "+") + s


def num(x, d=4):
    s = f"{x:.{d}f}"
    return s.replace("-", MINUS)


def pv(p):
    if pd.isna(p):
        return "–"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def lh(x, d=2):
    return f"{abs(x):.{d}f}% " + ("lower" if x < 0 else "higher")


def peq(p):
    """p-value inside a sentence."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


WORDS = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


class R:
    """All result tables, loaded once."""

    def __init__(self):
        self.S = rd(RES / "summary_all_assets.csv")
        self.flx = rd(RES / "flops_extended.csv")
        self.fl8 = rd(RES / "8_flops.csv")
        self.fba = rd(RES / "flops_by_asset.csv")
        self.X6 = rd(RES / "exploratory" / "6_core_claims.csv")
        self.X7 = rd(RES / "exploratory" / "7_mse_full_oos_and_usage.csv")
        self.lat = rd(RES / "latency.csv")
        self.t = {}
        for a in ASSETS:
            o = ROOT / C.asset_paths(a)[1]
            e = o / "extended"
            self.t[a] = dict(A=rd(e / "A_mse_overall_and_windows.csv"), B=rd(e / "B_claims.csv"),
                             Cw=rd(e / "C_dm_by_window.csv"), D=rd(e / "D_random_router.csv"),
                             E=rd(e / "E_ablation.csv"), F=rd(e / "F_regret.csv"), H=rd(e / "H_regimes_pooled.csv"),
                             J=rd(e / "J_valselect_choice.csv"), K=rd(e / "K_claims_with_static.csv"),
                             L=rd(o / "benchmarks" / "L_losses.csv"), M=rd(o / "benchmarks" / "M_claims_benchmarks.csv"),
                             N=rd(o / "benchmarks" / "N_garch_params.csv"), dc=rd(o / "data_check.csv"))
            n = {}
            for tg in C.TARGETS:      # test counts from the cached forecasts, or from oos_counts.csv without them
                fs = [o / "preds" / f"{tg}_w{w}_Mamba_s3.npz" for w in range(len(C.WINDOWS))]
                if all(f.exists() for f in fs):
                    n[tg] = int(sum(len(np.load(f)["pred"]) for f in fs))
                else:
                    oc = rd(RES / "oos_counts.csv").set_index("asset")
                    n[tg] = int(oc.loc[a, f"n_oos_{tg}"])
            self.t[a]["n_oos"] = n
            self.t[a]["J2"] = rd(o / "joint" / "J2_tests.csv")
            self.t[a]["J1"] = rd(o / "joint" / "J1_mse_usage.csv")
            self.t[a]["mcs"] = rd(o / "econ" / "V_mcs.csv")
            self.t[a]["bt"] = rd(o / "econ" / "V_backtests.csv")
            self.t[a]["dmv"] = rd(o / "econ" / "V_dm_tick.csv")
        self.JS = rd(RES / "joint_summary.csv")
        self.ES = rd(RES / "econ_summary.csv")
        self.ES = self.ES[self.ES.asset.isin(ASSETS)]
        self.RD = rd(RES / "router_drivers.csv")
        pd.DataFrame([dict(asset=a, **{f"n_oos_{k}": v for k, v in self.t[a]["n_oos"].items()}) for a in ASSETS]) \
            .to_csv(RES / "oos_counts.csv", index=False)

    def s(self, a, tg, col):
        return self.S[(self.S.asset == a) & (self.S.target == tg)].iloc[0][col]

    def mse(self, a, tg, m, col="MSE_all"):
        A = self.t[a]["A"]
        return float(A[(A.target == tg) & (A.model == m)].iloc[0][col])

    def b(self, a, tg, x, y, tab="B"):
        T = self.t[a][tab]
        r = T[(T.target == tg) & (T.A == x) & (T.B == y)]
        return r.iloc[0]

    def m(self, a, tg, loss, x, y):
        M = self.t[a]["M"]
        r = M[(M.target == tg) & (M.loss == loss) & (M.A == x) & (M.B == y)]
        return r.iloc[0] if len(r) else None

    def loss(self, a, tg, loss, model):
        L = self.t[a]["L"]
        r = L[(L.target == tg) & (L.loss == loss) & (L.model == model)]
        return float(r.iloc[0]["all_OOS"])

# ----------------------------------------------------------------------------- docx helpers


def omml_y(sub):
    return (f'<m:oMath {W_NS}><m:sSub><m:sSubPr><m:ctrlPr/></m:sSubPr><m:e><m:r><m:t>y</m:t></m:r></m:e>'
            f'<m:sub><m:r><m:t>{sub}</m:t></m:r></m:sub></m:sSub></m:oMath>')


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def run_xml(t, bold=False, italic=False, size=None, sup=False):
    rpr = ""
    if bold:
        rpr += "<w:b/><w:bCs/>"
    if italic:
        rpr += "<w:i/><w:iCs/>"
    if sup:
        rpr += '<w:vertAlign w:val="superscript"/>'
    if size:
        rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    rpr += '<w:lang w:val="en-US"/>'
    return f'<w:r {W_NS}><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{esc(t)}</w:t></w:r>'


TOKEN = re.compile(r"(\{abs\}|\{rv\}|§[^§]+§|\^[^^]+\^)")


def runs_xml(text, bold=False, size=None):
    """Text with tokens: {abs} {rv} (OMML targets), §bold§, ^superscript^."""
    out = []
    for part in TOKEN.split(text):
        if not part:
            continue
        if part == "{abs}":
            out.append(omml_y("abs"))
        elif part == "{rv}":
            out.append(omml_y("rv24"))
        elif part.startswith("§"):
            out.append(run_xml(part[1:-1], bold=True, size=size))
        elif part.startswith("^"):
            out.append(run_xml(part[1:-1], sup=True, bold=bold, size=size))
        else:
            out.append(run_xml(part, bold=bold, size=size))
    return "".join(out)


PPR = {
    "body": '<w:spacing w:after="120" w:line="240" w:lineRule="auto"/><w:ind w:firstLine="709"/><w:jc w:val="both"/>',
    "plain": '<w:spacing w:after="120" w:line="240" w:lineRule="auto"/><w:jc w:val="both"/>',
    "caption": '<w:keepNext/><w:spacing w:before="200" w:after="80" w:line="240" w:lineRule="auto"/><w:jc w:val="both"/>',
    "note": '<w:spacing w:before="60" w:after="200" w:line="240" w:lineRule="auto"/><w:jc w:val="both"/>',
    "h1": '<w:pStyle w:val="Heading1"/><w:keepNext/><w:spacing w:before="280" w:after="160"/>',
    "h2": '<w:pStyle w:val="Heading2"/><w:keepNext/><w:spacing w:before="200" w:after="120"/>',
    "center": '<w:spacing w:after="60" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/>',
    "ref": '<w:spacing w:after="80" w:line="240" w:lineRule="auto"/><w:ind w:left="567" w:hanging="567"/><w:jc w:val="left"/>',
    "fig": '<w:keepNext/><w:spacing w:before="120" w:after="60"/><w:jc w:val="center"/>',
}


class Doc:
    def __init__(self, v3):
        self.d = docx.Document(v3)
        self.body = self.d.element.body
        self.src = [el for el in self.body.iterchildren() if el.tag != qn("w:sectPr")]
        self.P = [el for el in self.src if el.tag == qn("w:p")]
        self.T = [el for el in self.src if el.tag == qn("w:tbl")]
        for el in self.src:
            self.body.remove(el)
        self.sect = self.body.find(qn("w:sectPr"))
        self.n_tab = 0
        self.n_fig = 0

    def _add(self, el):
        self.sect.addprevious(el)
        return el

    def para(self, text, kind="body", bold=False, size=None):
        xml = f'<w:p {W_NS}><w:pPr>{PPR[kind]}</w:pPr>{runs_xml(text, bold=bold, size=size)}</w:p>'
        return self._add(parse_xml(xml))

    def h1(self, t):
        self.para(t, "h1")

    def h2(self, t):
        self.para(t, "h2")

    def keep(self, i, edits=()):
        el = copy.deepcopy(self.P[i])
        for old, new in edits:
            replace_text(el, old, new)
        normalise_spacing(el)
        return self._add(el)

    def keep_table(self, j):
        return self._add(copy.deepcopy(self.T[j]))

    def caption(self, kind, text):
        if kind == "Table":
            self.n_tab += 1
            n = self.n_tab
        else:
            self.n_fig += 1
            n = self.n_fig
        self.para(f"§{kind} {n}.§ {text}", "caption")
        return n

    def table(self, header, rows, widths, note=None, size=18):
        """Simple three-rule table. header: list of str (tokens allowed); rows: list of lists."""
        tw = sum(widths)
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)

        def cell(t, w, bold=False, top=False, bottom=False, left=False):
            b = ""
            if top:
                b += '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
            if bottom:
                b += '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            jc = "left" if left else "center"
            return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:tcBorders>{b}</w:tcBorders>'
                    f'<w:tcMar><w:top w:w="30" w:type="dxa"/><w:left w:w="60" w:type="dxa"/>'
                    f'<w:bottom w:w="30" w:type="dxa"/><w:right w:w="60" w:type="dxa"/></w:tcMar><w:vAlign w:val="center"/></w:tcPr>'
                    f'<w:p><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="{jc}"/></w:pPr>'
                    f'{runs_xml(str(t), bold=bold, size=size)}</w:p></w:tc>')

        trs = ['<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>' +
               "".join(cell(h, w, bold=True, top=True, bottom=True, left=(k == 0)) for k, (h, w) in enumerate(zip(header, widths)))
               + "</w:tr>"]
        for i, r in enumerate(rows):
            last = i == len(rows) - 1
            trs.append('<w:tr><w:trPr><w:cantSplit/></w:trPr>' +
                       "".join(cell(v, w, bottom=last, left=(k == 0)) for k, (v, w) in enumerate(zip(r, widths))) + "</w:tr>")
        xml = (f'<w:tbl {W_NS}><w:tblPr><w:tblW w:w="{tw}" w:type="dxa"/><w:jc w:val="center"/>'
               f'<w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>{"".join(trs)}</w:tbl>')
        self._add(parse_xml(xml))
        if note:
            self.para(note, "note", size=size)
        else:
            self.para("", "note")

    def figure(self, path, caption, note=None, width=6.3):
        n = self.caption("Fig", caption)
        p = self.d.add_paragraph()             # appended before sectPr
        p.paragraph_format.alignment = 1
        p.add_run().add_picture(str(path), width=Inches(width))
        if note:
            self.para(note, "note", size=18)
        return n

    def save(self, out):
        for p in self.body.iter(qn("w:p")):
            normalise_spacing(p)
        # Equations copied from the source manuscript use Unicode mathematical-italic letters
        # (U+1D400-1D7FF, e.g. 𝐸, 𝑀); renderers without Cambria Math drop them. OMML italicises
        # plain letters itself, so mapping them to ordinary letters keeps the look in Word.
        for t in self.body.iter(qn("m:t")):
            if t.text and any(0x1D400 <= ord(c) <= 0x1D7FF for c in t.text):
                t.text = "".join(unicodedata.normalize("NFKC", c) if 0x1D400 <= ord(c) <= 0x1D7FF else c
                                 for c in t.text)
        self.d.save(out)


def replace_text(p, old, new):
    """Replace text that may span several w:t nodes of one paragraph (math is not touched)."""
    ts = [t for t in p.iter(qn("w:t"))]
    full = "".join(t.text or "" for t in ts)
    i = full.find(old)
    assert i >= 0, f"text not found: {old[:60]!r}"
    pos = 0
    first = True
    for t in ts:
        s = t.text or ""
        a, b = pos, pos + len(s)
        pos = b
        if b <= i or a >= i + len(old):
            continue
        lo, hi = max(i, a) - a, min(i + len(old), b) - a
        if first:
            t.text = s[:lo] + new + s[hi:]
            first = False
        else:
            t.text = s[:lo] + s[hi:]
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")


def normalise_spacing(p):
    """Single line spacing everywhere (the previous version used 1.25)."""
    for sp in p.iter(qn("w:spacing")):
        if sp.get(qn("w:line")) not in (None, "240"):
            sp.set(qn("w:line"), "240")
            sp.set(qn("w:lineRule"), "auto")

# ----------------------------------------------------------------------------- the paper


def build(v3, out):
    r = R()
    D = Doc(v3)
    TG = C.TARGETS
    S = r.S

    # ---- counts used in the text
    sup = lambda col, tg=None: int(S[S.target == tg][col].sum()) if tg else int(S[col].sum())
    n_mkt = len(ASSETS)
    n_cases = len(S)
    better_rv = S[S.target == "rv24"].better_expert.value_counts().to_dict()
    better_abs = S[S.target == "abs"].better_expert.value_counts().to_dict()
    us_abs = 100 * S[S.target == "abs"].trans_usage_hybrid
    us_rv = 100 * S[S.target == "rv24"].trans_usage_hybrid
    vs_wrong, vs_tot = 0, 0
    for a in ASSETS:
        A, J = r.t[a]["A"].set_index(["target", "model"]), r.t[a]["J"]
        for _, q in J.iterrows():
            m_, t_ = A.loc[(q.target, "Mamba"), f"MSE_w{q.window}"], A.loc[(q.target, "Transformer"), f"MSE_w{q.window}"]
            vs_tot += 1
            vs_wrong += ("Mamba" if m_ <= t_ else "Transformer") != q.ValSelect_choice
    f48 = r.fba[r.fba.N == 48]
    f720 = r.fba[r.fba.N == 720]
    sav = lambda f, tg, col: (f[f.target == tg][col].min(), f[f.target == tg][col].max())
    static_sig_better = S[(S.vs_Static_p_holm_K < 0.05) & (S.vs_Static_rel_diff_pct < 0)]
    static_sig_worse = S[(S.vs_Static_p_holm_K < 0.05) & (S.vs_Static_rel_diff_pct > 0)]
    avg_sig_worse = S[(S.vs_AvgMT_p_holm_B < 0.05) & (S.vs_AvgMT_rel_diff_pct > 0)]
    worst = {m: max(float(r.t[a]["F"].set_index("model").loc[m, "worst_case"]) for a in ASSETS)
             for m in ["Hybrid", "ValSelect", "AvgMT", "Mamba", "Transformer"]}
    g_abs = S[S.target == "abs"]
    gs_abs_sig = g_abs[(g_abs.vs_GARCH_S_p_holm < 0.05) & (g_abs.vs_GARCH_S_rel_diff_pct < 0)]
    garch_all_better = bool(((S.vs_GARCH_rel_diff_pct < 0) & (S.vs_GARCH_p_holm < 0.05)).all() and
                            ((S.vs_EGARCH_rel_diff_pct < 0) & (S.vs_EGARCH_p_holm < 0.05)).all())
    rv = S[S.target == "rv24"]
    rv_gs = (rv.vs_GARCH_S_rel_diff_pct.max(), rv.vs_GARCH_S_rel_diff_pct.min())
    rv_egs = (rv.vs_EGARCH_S_rel_diff_pct.max(), rv.vs_EGARCH_S_rel_diff_pct.min())
    anti_all = all(float(r.t[a]["D"].set_index("target").loc[tg, "MSE_anti_router"]) >
                   float(r.t[a]["D"].set_index("target").loc[tg, "MSE_hybrid"]) for a in ASSETS for tg in TG)
    gb = "GBPUSD"
    usage = lambda a, tg: 100 * float(r.s(a, tg, "trans_usage_hybrid"))

    # ================================================================ title, authors
    D.keep(0)
    D.para("Dariusz Kęsicki^1*^, Michał Bernardelli^2^", "center")
    D.para("^1^ Independent Researcher, Warsaw, Poland", "center", size=20)
    D.para("^2^ Department of Probabilistic Methods, Institute of Econometrics, Collegium of Economic Analysis, "
           "SGH Warsaw School of Economics, Warsaw, Poland", "center", size=20)
    D.para("* Corresponding author: darek.kesicki@gmail.com", "center", size=20)

    # ================================================================ abstract
    D.h1("Abstract")
    h1rv, h1abs = sup("H1_supported", "rv24"), sup("H1_supported", "abs")
    # ---- new analyses: joint model, model confidence set, VaR, router decisions
    JS, ES, RD = r.JS, r.ES, r.RD
    jm = JS.drop_duplicates("asset")
    j1 = int(jm.J1.sum())
    ju_abs, ju_rv = 100 * jm.trans_usage_abs, 100 * jm.trans_usage_rv24
    mcs_of = lambda key: ES[ES.loss == key]
    mcs_rv = int(mcs_of("rv24|MSE").Hybrid_in_mcs90.sum())
    mcs_abs = int(mcs_of("abs|MSE").Hybrid_in_mcs90.sum())
    mcs_ql = int(mcs_of("rv24|QLIKE").Hybrid_in_mcs90.sum())
    inm = lambda a, key, m_: bool(r.t[a]["mcs"].set_index(["loss", "model"]).loc[(key, m_), "in_mcs90"])
    ridge_abs = sum(inm(a, "abs|MSE", "Ridge") for a in ASSETS)
    avg_mcs = sum(inm(a, k_, "AvgMT") for a in ASSETS for k_ in ["abs|MSE", "rv24|MSE"])
    tick = ES[ES.loss.str.endswith("|tick")]
    var_mcs, var_n = int(tick.Hybrid_in_mcs90.sum()), len(tick)
    var_gs = int(((tick.vs_GARCH_S_rel_diff_pct < 0) & (tick.vs_GARCH_S_p_holm < 0.05)).sum())
    abs_gap = S[S.target == "abs"].H1_rel_diff_M_vs_T_pct.abs().max()
    ab_sav = sav(f48, "abs", "saving_vs_AvgMT_pct")
    abstract = (
        "Whether a selective state-space model (Mamba) or a Transformer is the better volatility forecaster depends "
        "on the task, and the better choice is rarely known in advance. We study a hard-routed hybrid in which a router "
        "trained with the straight-through Gumbel-Softmax estimator executes exactly one of the two experts per input. "
        "Hypotheses fixed in advance were tested on confirmatory seeds for four hourly currency pairs (GBP/USD, EUR/USD, "
        "USD/JPY, EUR/GBP), for the next-hour absolute return and the 24-hour realised volatility, in a walk-forward "
        "design with Holm-corrected Diebold–Mariano and non-inferiority tests. The Transformer was the more accurate "
        f"expert for 24-hour volatility on all {WORDS[n_mkt]} markets (significantly on {WORDS[h1rv]}), whereas at the "
        f"1-hour horizon the experts were within {abs_gap:.2f}% of each other. Trained only on the forecasting loss, "
        f"the router used the Transformer for {us_abs.min():.0f}–{us_abs.max():.0f}% of inputs at the 1-hour horizon and "
        f"{us_rv.min():.0f}–{us_rv.max():.0f}% at the 24-hour horizon, and a single multi-task model reproduced this "
        f"ordering on {'every market' if j1 == n_mkt else f'{j1} markets'}. The hybrid was non-inferior to the better "
        f"expert within 2% in {sup('H2_2pct_supported')} of {n_cases} cases and belonged to the 90% model confidence set "
        f"for 24-hour volatility on {'all four' if mcs_rv == n_mkt else WORDS[mcs_rv]} markets, executing one expert "
        f"per input ({ab_sav[0]:.0f}–{ab_sav[1]:.0f}% fewer floating-point operations than expert averaging at the 1-hour "
        f"horizon). At the 1-hour horizon, however, the hybrid "
        f"{'never belonged' if mcs_abs == 0 else f'belonged in only {WORDS[mcs_abs]} cases'} to the model confidence "
        f"set, which often contained ridge regression, and seasonal GARCH models were competitive. Routing adds value as an automatic and inexpensive choice of architecture rather "
        f"than as a gain in accuracy.")
    nw = len(re.sub(r"[–—]", " ", abstract).split())
    assert nw <= 250, f"abstract has {nw} words"
    D.para(abstract, "plain")
    D.para("§Keywords:§ volatility forecasting; state-space models; Transformer; conditional computation; "
           "mixture of experts; model confidence set", "plain")

    # ================================================================ 1 introduction
    D.h1("1. Introduction")
    D.keep(4)
    D.keep(5)
    D.keep(6)
    D.keep(7)
    D.para(
        "While the proposed architecture is domain agnostic, we evaluate it on hourly foreign-exchange data, which are "
        "stochastic, have a low signal-to-noise ratio and undergo pronounced regime shifts (Fama, 1970). We focus on "
        "volatility, the predictable component of financial returns (Andersen & Bollerslev, 1998; Poon & Granger, 2003), "
        "and consider two targets whose horizons favour different inductive biases: the next-hour absolute return and "
        "the realised volatility over the next 24 hours. The question we ask is practical. If the better architecture "
        "for a task is not known in advance and cannot be identified reliably on validation data, can a router select it "
        "autonomously, and at what computational cost compared with the obvious alternatives of averaging both experts "
        "or stacking them statically? The hypotheses were fixed on exploratory runs on GBP/USD and tested on an "
        "independent set of random seeds, and the complete protocol was then replicated without any change on three "
        "further currency pairs (EUR/USD, USD/JPY and EUR/GBP). Because volatility forecasting has a long econometric "
        "tradition in which simple models are hard to beat (Hansen & Lunde, 2005), the neural models are also compared "
        "with GARCH(1,1) and EGARCH(1,1) benchmarks (Bollerslev, 1986; Nelson, 1991), including versions that account "
        "for the intraday periodicity of volatility (Andersen & Bollerslev, 1997), and the realised-volatility "
        "forecasts are evaluated with the QLIKE loss (Patton, 2011) in addition to the squared error. Two further "
        "analyses, also specified before they were computed, ask whether the allocation survives when a single "
        "network is trained on both tasks at once (multi-task learning; Caruana, 1997), and whether the hybrid belongs "
        "to the set of best models and produces usable risk forecasts, using the model confidence set (Hansen et al., "
        "2011) and Value-at-Risk backtests (Kupiec, 1995; Christoffersen, 1998).")
    D.para(
        "The contributions of this work are as follows. (1) A hard-routed Mamba–Transformer hybrid in which the router, "
        "itself a small trainable model, selects exactly one expert per input at inference, so that the expected "
        "computational cost follows the routing decision, and a single penalty parameter controls attention usage. "
        "(2) Evidence from four markets that the better architecture depends on the task: the Transformer was the "
        "more accurate expert for 24-hour realised volatility on every market, while at the 1-hour horizon the two "
        "experts were close and validation-based selection was close to a coin flip. (3) Evidence that the router "
        "recovers this task-level choice without supervision, in separate models for each task and in a single "
        "multi-task model, and a description of how its decisions depend on the volatility state. (4) A "
        "pre-registered evaluation reported for every market whether or not the hypotheses were supported, with a "
        "static Mamba–Transformer stack, expert averaging, recent deep forecasters, linear models and GARCH-type "
        "models as comparators, Diebold–Mariano and non-inferiority tests with Holm correction, model confidence sets "
        "and Value-at-Risk backtests. (5) A cost analysis in floating-point operations showing when the hybrid reaches "
        "the accuracy of the alternatives that execute both experts at a lower expected cost, and an explicit account "
        "of where it does not help: at the 1-hour horizon simpler models such as ridge regression are as accurate.")
    D.para(
        "The remainder of this paper is organised as follows. Section 2 presents the experts, the router, the expected "
        "cost of the hybrid and the comparators. Section 3 describes the data, the protocol and the pre-specified "
        "hypotheses. Section 4 reports the results: the allocation of computation, the confirmatory tests on GBP/USD, "
        "the replication on four markets, the comparison with the static hybrid and with expert combinations, the "
        "volatility benchmarks, analyses of the router, robustness and design choices, the multi-task model "
        "(Section 4.10) and the model confidence sets and Value-at-Risk evaluation (Section 4.11). Section 5 analyses "
        "the sparsity penalty, Section 6 gives implementation details, Section 7 discusses limitations and Section 8 "
        "concludes.")

    # ================================================================ 2 methodology (kept)
    D.keep(11)
    D.keep(12)
    for i in range(13, 21):
        D.keep(i)
    D.keep(21)
    D.keep(22)
    D.keep(23, [("the Mamba expert is often superior", "the Mamba expert may be superior")])
    D.keep(24)
    D.keep(25)
    D.keep(26, [("Section 3.6", "Section 4.6")])
    for i in range(27, 36):
        D.keep(i)
    D.keep(36)
    D.keep(37)
    D.keep(38)
    fx = r.flx.set_index("N")
    f8 = r.fl8.set_index("N")
    D.para(
        f"Table 1 reports the forward cost per input of the experts, of the hybrid at two Transformer shares "
        f"(p = 0.21 and p = 0.99, close to the shares learned on GBP/USD for the two targets; Section 4.1) and of the two "
        f"alternatives that execute both experts for every input: expert averaging and the static hybrid described in "
        f"Section 2.5. The router costs about 4 kFLOP per input and is negligible. At the window length used in this study "
        f"(L = 48) a Transformer input costs {fx.loc[48, 'Transformer_MFLOP'] / fx.loc[48, 'Mamba_MFLOP']:.1f} times a Mamba "
        f"input and the attention matrix accounts for {f8.loc[48, 'attention_share_pct']:.0f}% of the Transformer's cost. "
        f"As L grows the quadratic term dominates; at L = 720 the ratio reaches "
        f"{fx.loc[720, 'Transformer_MFLOP'] / fx.loc[720, 'Mamba_MFLOP']:.1f}, so the saving from routing an input to "
        f"Mamba increases with the context length. The cost analysis in this paper is stated in floating-point "
        f"operations, i.e. in terms of computational complexity; realising a corresponding wall-clock speed-up requires "
        f"an optimised selective-scan kernel and is outside the scope of this study (Section 7).")
    D.caption("Table", "Forward cost per input (MFLOP) as a function of the window length L.")
    rows = []
    for N in fx.index:
        q = fx.loc[N]
        rows.append([N, num(q.Mamba_MFLOP, 2), num(q.Transformer_MFLOP, 2), f"{f8.loc[N, 'attention_share_pct']:.0f}%",
                     num(q["Hybrid_p0.21_MFLOP"], 2), num(q["Hybrid_p0.99_MFLOP"], 2), num(q.AvgMT_MFLOP, 2),
                     num(q.StaticHybrid_MFLOP, 2)])
    D.table(["L", "Mamba", "Transformer", "Attention share", "Hybrid, p = 0.21", "Hybrid, p = 0.99", "Expert average",
             "Static hybrid"], rows, [700, 1050, 1250, 1150, 1250, 1250, 1150, 1100],
            note="Note: Attention share is the share of the Transformer's cost spent on the attention matrix. "
                 "Hybrid: router + (1 − p)·Mamba + p·Transformer, p being the share of inputs routed to the Transformer. "
                 "Expert average and static hybrid execute both experts for every input; in the static hybrid the Mamba "
                 "layer has to produce all L output steps before the Transformer block.")
    D.keep(42)
    D.keep(43)
    D.keep(44, [("both alternatives are included as baselines in Section 3.3",
                 "both alternatives are included as baselines in Section 4")])
    D.h2("2.5. Comparators: static hybrid and volatility models")
    D.para(
        "To separate the effect of routing from the effect of combining the two architectures, we add a static hybrid "
        "in the style of Mambaformer (Xu et al., 2024). It uses the same embedding, the same Mamba layer (pre-layer "
        "normalisation and a residual connection, but returning all time steps), followed by the same Transformer block "
        "and the same linear head as the experts, with identical hidden size, number of heads, state-space settings, "
        "optimiser and training budget. Both blocks are applied to every input, so its cost is the sum of the two "
        "experts plus the read-out of all Mamba steps (Table 1). The static hybrid answers the question whether an "
        "always-on combination of both inductive biases is more accurate than selecting one of them.")
    D.para(
        "As econometric benchmarks we use GARCH(1,1) (Bollerslev, 1986) and EGARCH(1,1) (Nelson, 1991) with zero mean "
        "and Student-t innovations (Bollerslev, 1987), estimated by maximum likelihood on the hourly returns of the "
        "training period of each window and then run through the test period with the parameters held fixed, so that "
        "a forecast made at hour t uses returns up to t only. The variance forecasts are mapped to the targets "
        "(the expected absolute return for the 1-hour target and the logarithm of the square root of the average "
        "variance over the next 24 hours for the realised-volatility target) and then to the standardised scale of the "
        "neural models. Because hourly foreign-exchange volatility has a strong intraday pattern (Andersen & "
        "Bollerslev, 1997), we also estimate both models on returns divided by an hour-of-day volatility factor "
        "estimated on the training period and multiply the variance forecasts back by the factor of the target hour "
        "(GARCH-S and EGARCH-S). The hour of a future bar is calendar information, so this adjustment uses no future "
        "prices. Multi-step EGARCH variances are obtained by simulation (500 paths).")

    # ================================================================ 3 data and protocol
    D.h1("3. Data, protocol and hypotheses")
    D.h2("3.1. Data")
    dc = {a: r.t[a]["dc"].iloc[-1] for a in ASSETS}
    D.para(
        "The prices are the freely available one-minute bid quotes published by HistData.com (HistData.com, n.d.) for GBP/USD, EUR/USD, "
        "USD/JPY and EUR/GBP, aggregated to one-hour bars with timestamps in Eastern Standard Time without daylight-saving "
        "adjustment. The same scripts build the input features for every pair. Table 2 summarises the resulting series; "
        "gaps other than weekends are rare and short, and no duplicated timestamps remain. The EUR/GBP series starts in "
        "2002, and its largest absolute hourly return comes from an isolated erroneous quote in 2004, which lies outside "
        "every training and test period used here (the earliest training period starts in 2013).")
    D.caption("Table", "Hourly data used in the study (from the data checks of each series).")
    rows = []
    for a in ASSETS:
        q = dc[a]
        rows.append([PAIR[a], f"{int(q.n_hours):,}", str(q["first"])[:10], str(q["last"])[:10], int(q.gaps_intraweek),
                     f"{int(q.missing_hours_intraweek):,}", int(q.duplicates), f"{r.t[a]['n_oos']['abs']:,}",
                     f"{r.t[a]['n_oos']['rv24']:,}"])
    D.table(["Pair", "Hours", "First", "Last", "Intraweek gaps", "Missing hours", "Duplicates",
             "Test hours, {abs}", "Test hours, {rv}"], rows, [1000, 1000, 1150, 1150, 1000, 1000, 950, 1050, 1050],
            note="Note: Intraweek gaps are steps longer than one hour outside the weekend closure; missing hours is "
                 "their total length. Test hours: forecasts in the three out-of-sample windows combined.")
    D.h2("3.2. Features, targets and walk-forward protocol")
    D.para(
        "We use a walk-forward protocol with three consecutive out-of-sample windows: April 2021–March 2022, April "
        "2022–March 2023 (which contains the 2022 gilt crisis) and April 2023–December 2024. For each window, models are "
        "trained on the preceding eight years; every second window is used for training, and the final 10% of the "
        "training period, in chronological order, is held out for early stopping. A target is used for training only "
        "if its entire horizon ends before the test window starts.")
    D.keep(48, [("price data (open, high, low) and volume,",
                 "price data (open, high, low) and a volume field (identically zero in the HistData files and therefore "
                 "uninformative),")])
    D.keep(49)
    D.keep(50)
    D.keep(51)
    D.h2("3.3. Hypotheses and tests")
    D.para(
        "Exploratory runs on GBP/USD (seeds 0–2) informed three hypotheses, which were fixed before the confirmatory "
        "runs (seeds 3–5) and before any data of the other three pairs were processed. H1: the ranking of the experts "
        "depends on the task, Mamba being more accurate for {abs} and the Transformer for {rv}. H2: the hybrid is not "
        "worse than the better expert by more than 2% of its MSE; because this margin is wider than the gap between the "
        "experts at the 1-hour horizon, we also report a stricter margin of 0.5%. H3: the hybrid is more accurate than "
        "the worse expert. The better and the worse expert are identified ex post, on the test data of each market and "
        "target; the better expert is therefore an oracle benchmark rather than a deployable alternative. For the "
        "replication no hyperparameter, margin or design choice was changed.")
    D.keep(70, [("Non-inferiority is a one sided test of H0: E[d] ≥ δ, where d is the loss differential and δ is 2% of the reference MSE (Wellek, 2010). The three pairwise tests per target form a pre-specified family, and p-values are Holm-adjusted within it (Holm, 1979). Because the pre-specified margin of 2% is wider than the gap between the two experts at the 1 hour horizon, we additionally report the test with a stricter margin of 0.5%, which is below the gap between the experts on both tasks.", "")])
    D.para(
        "In the confirmatory analysis H1 is a two-sided DM test of Mamba against the Transformer and is supported if "
        "the difference is significant with the stated sign; H2 is a one-sided non-inferiority test of H0: E[d] ≥ δ, "
        "where d is the loss differential and δ the margin times the MSE of the better expert (Wellek, 2010); H3 is a "
        "two-sided DM test of the hybrid against the worse expert. Within each market the eight tests (H1, H2 at both "
        "margins and H3 for two targets) form one family, and their p-values are Holm-adjusted (Holm, 1979); tests "
        "against further comparators are Holm-adjusted within their own table. The main loss is the squared error on "
        "the standardised target. For {rv} we also report QLIKE (Patton, 2011), computed on the variance scale "
        "implied by the forecast, σ̂² = exp(2(ŷ·s + m)) with the training mean m and standard deviation s of the target, "
        "against σ² = exp(2y): QLIKE = σ²/σ̂² − log(σ²/σ̂²) − 1. For {abs} we also report the absolute error. Predictions "
        "of each neural model are averaged over the three confirmatory seeds.")

    # ================================================================ 4 results
    D.h1("4. Results")
    D.h2("4.1. Allocation of computation by the router")
    D.para(
        f"The router allocated attention in the same way on all four markets (Fig 1). For {{abs}} it used the "
        f"Transformer for {us_abs.min():.1f}–{us_abs.max():.1f}% of inputs, and for {{rv}} for "
        f"{us_rv.min():.1f}–{us_rv.max():.1f}% (averages over seeds and windows). The router receives no information about "
        f"which expert is stronger; the allocation emerges from the forecasting loss alone. At the 1-hour horizon the "
        f"share varies over time and between windows, and it also varies between seeds: the same architecture trained "
        f"with a different seed can settle on a different operating point, while the resulting accuracy differs little "
        f"(Section 4.6).")
    D.para(
        f"Because routing is hard, the allocation translates directly into the expected cost. At L = 48 the hybrid "
        f"requires {sav(f48, 'abs', 'Hybrid_MFLOP')[0]:.2f}–{sav(f48, 'abs', 'Hybrid_MFLOP')[1]:.2f} MFLOP per input for "
        f"{{abs}} on the four markets, which is {sav(f48, 'abs', 'saving_vs_Transformer_pct')[0]:.0f}–"
        f"{sav(f48, 'abs', 'saving_vs_Transformer_pct')[1]:.0f}% less than a pure Transformer, "
        f"{sav(f48, 'abs', 'saving_vs_AvgMT_pct')[0]:.0f}–{sav(f48, 'abs', 'saving_vs_AvgMT_pct')[1]:.0f}% less than "
        f"expert averaging and {sav(f48, 'abs', 'saving_vs_StaticHybrid_pct')[0]:.0f}–"
        f"{sav(f48, 'abs', 'saving_vs_StaticHybrid_pct')[1]:.0f}% less than the static hybrid. With the same allocation at "
        f"L = 720 the saving relative to a pure Transformer would reach {sav(f720, 'abs', 'saving_vs_Transformer_pct')[0]:.0f}–"
        f"{sav(f720, 'abs', 'saving_vs_Transformer_pct')[1]:.0f}%. For {{rv}} the hybrid spends almost the Transformer's "
        f"budget, where the Transformer is the better choice, and still saves "
        f"{sav(f48, 'rv24', 'saving_vs_AvgMT_pct')[0]:.0f}–{sav(f48, 'rv24', 'saving_vs_AvgMT_pct')[1]:.0f}% relative to "
        f"averaging and {sav(f48, 'rv24', 'saving_vs_StaticHybrid_pct')[0]:.0f}–{sav(f48, 'rv24', 'saving_vs_StaticHybrid_pct')[1]:.0f}% "
        f"relative to the static hybrid.")
    D.figure(RES / "figures_v2" / "FigA_router_usage.png",
             "Seven-day share of inputs routed to the Transformer for {abs} (left) and {rv} (right) on the four markets, "
             "averaged over the confirmatory seeds.",
             note="Note: Dashed lines mark the boundaries of the walk-forward windows; because the model is re-trained in "
                  "each window, the allocation can change at these boundaries.")

    # ---- 4.2 GBP/USD
    D.h2("4.2. Confirmatory results on GBP/USD")
    D.para(
        "We first report the market on which the hypotheses were formulated. The hybrid is compared with its two experts "
        "trained as standalone models, with recent deep forecasters (DLinear and NLinear, Zeng et al., 2023; PatchTST, "
        "Nie et al., 2023), with ridge regression on the latest feature vector and the heterogeneous autoregressive "
        "(HAR) model (Corsi, 2009) with 1-, 24- and 120-hour components, and with two simpler ways of combining the "
        "experts: their average and validation-based selection, which in each window uses the expert with the lower "
        "validation MSE (Table 3).")
    D.caption("Table", "GBP/USD: out-of-sample MSE (standardised targets, April 2021–December 2024, confirmatory seeds 3–5) "
                       "and Holm-adjusted DM tests of the hybrid against each model.")
    models = ["Mamba", "Transformer", "Hybrid", "StaticHybrid", "AvgMT", "ValSelect", "DLinear", "NLinear", "PatchTST",
              "Ridge", "HAR"]
    lab = {"Hybrid": "Hybrid (proposed)", "StaticHybrid": "Static hybrid", "AvgMT": "Expert average",
           "ValSelect": "Validation selection"}
    ex = {"Mamba": "1", "Transformer": "1", "Hybrid": "1 (router)", "StaticHybrid": "2", "AvgMT": "2",
          "ValSelect": "1 (per window)"}
    rows = []
    for mdl in models:
        row = [lab.get(mdl, mdl)]
        for tg in TG:
            if mdl == "StaticHybrid":
                k = r.b(gb, tg, "Hybrid", "StaticHybrid", "K")
                row += [num(k.MSE_B), "–" if False else f"{pct(k.rel_diff_pct)} ({pv(k.p_holm)})"]
            else:
                row.append(num(r.mse(gb, tg, mdl)))
                if mdl == "Hybrid":
                    row.append("–")
                else:
                    q = r.b(gb, tg, "Hybrid", mdl)
                    row.append(f"{pct(q.rel_diff_pct)} ({pv(q.p_holm)})")
        row.append(ex.get(mdl, "–"))
        rows.append(row)
    D.table(["Model", "MSE {abs}", "Hybrid vs model, {abs}", "MSE {rv}", "Hybrid vs model, {rv}", "Experts executed"],
            rows, [1900, 1100, 1750, 1100, 1750, 1300],
            note="Note: Relative difference MSE(hybrid)/MSE(model) − 1, negative values mean that the hybrid is more "
                 "accurate; Holm-adjusted p-values in parentheses (family: all comparisons of the hybrid on one target; "
                 "for the static hybrid, the family of Table 6).")
    hb = lambda tg, m_: r.b(gb, tg, "Hybrid", m_)
    deep = ["DLinear", "NLinear", "PatchTST", "HAR"]
    rng = lambda tg: (min(-hb(tg, m_).rel_diff_pct for m_ in deep[:3]), max(-hb(tg, m_).rel_diff_pct for m_ in deep[:3]))
    pmax = max(hb(tg, m_).p_holm for tg in TG for m_ in deep)
    D.para(
        f"The hybrid significantly outperformed the three deep forecasters and HAR on both targets (Holm-adjusted "
        f"p ≤ {max(pmax, 0.001):.3f}), by {rng('abs')[0]:.1f}–{rng('abs')[1]:.1f}% at the 1-hour horizon and by "
        f"{rng('rv24')[0]:.1f}–{rng('rv24')[1]:.1f}% at the 24-hour horizon. Ridge regression was nominally more accurate "
        f"at the 1-hour horizon (the hybrid's MSE was {lh(hb('abs', 'Ridge').rel_diff_pct)}, Holm-adjusted "
        f"{peq(hb('abs', 'Ridge').p_holm)}), in line with the known strength of linear forecasters on short noisy horizons "
        f"(Zeng et al., 2023), but not at the 24-hour horizon. The hybrid was statistically indistinguishable from expert "
        f"averaging, validation selection and the static hybrid on both targets.")
    D.caption("Table", "GBP/USD: confirmatory tests of H1–H3 (seeds 3–5, Holm correction over the eight tests).")
    rows = []
    for tg in TG:
        bt, wt = r.s(gb, tg, "better_expert"), ("Transformer" if r.s(gb, tg, "better_expert") == "Mamba" else "Mamba")
        h1, h2, h3 = r.b(gb, tg, "Mamba", "Transformer"), r.b(gb, tg, "Hybrid", bt), r.b(gb, tg, "Hybrid", wt)
        T = "{abs}" if tg == "abs" else "{rv}"
        rows.append([T, "Mamba vs Transformer", pct(h1.rel_diff_pct), num(h1.DM, 2), pv(r.s(gb, tg, "H1_p_holm")), "–", "–",
                     "H1 " + ("✓" if r.s(gb, tg, "H1_supported") else "✗")])
        rows.append([T, f"Hybrid vs {bt} (better)", pct(h2.rel_diff_pct), num(h2.DM, 2), "–",
                     pv(r.s(gb, tg, "H2_2pct_p_holm")), pv(r.s(gb, tg, "H2_0_5pct_p_holm")),
                     "H2 " + ("✓" if r.s(gb, tg, "H2_2pct_supported") else "✗")])
        rows.append([T, f"Hybrid vs {wt} (worse)", pct(h3.rel_diff_pct), num(h3.DM, 2), pv(r.s(gb, tg, "H3_p_holm")), "–", "–",
                     "H3 " + ("✓" if r.s(gb, tg, "H3_supported") else "✗")])
    D.table(["Target", "A vs B", "Rel. diff.", "DM", "p (Holm)", "p NI 2% (Holm)", "p NI 0.5% (Holm)", "Hyp."], rows,
            [800, 2300, 1000, 800, 1000, 1200, 1300, 800],
            note="Note: Relative difference MSE(A)/MSE(B) − 1; negative means A is more accurate. NI: non-inferiority. "
                 "The better and worse expert are identified on the test data.")
    D.para(
        f"All three hypotheses were supported on GBP/USD. At the 1-hour horizon Mamba was significantly more accurate "
        f"than the Transformer ({pct(r.s(gb, 'abs', 'H1_rel_diff_M_vs_T_pct'))}), at the 24-hour horizon the Transformer "
        f"was significantly more accurate than Mamba (Mamba {pct(r.s(gb, 'rv24', 'H1_rel_diff_M_vs_T_pct'))}). The hybrid "
        f"was non-inferior to the better expert under both margins and nominally more accurate than it on both targets "
        f"({pct(r.s(gb, 'abs', 'H2_rel_diff_vs_better_pct'))} and {pct(r.s(gb, 'rv24', 'H2_rel_diff_vs_better_pct'))}), and "
        f"significantly more accurate than the worse expert ({pct(r.s(gb, 'abs', 'H3_rel_diff_vs_worse_pct'))} and "
        f"{pct(r.s(gb, 'rv24', 'H3_rel_diff_vs_worse_pct'))}).")

    # ---- 4.3 replication
    D.h2("4.3. Replication on four markets")
    D.para(
        f"Table 5 and Fig 2 report the same tests for all four markets. The replication supports the task dependence "
        f"of the ranking only in part. The Transformer was the better expert for {{rv}} on all {WORDS[n_mkt]} markets, "
        f"significantly so on {WORDS[h1rv]} of them. For {{abs}} the two experts were within "
        f"{S[S.target == 'abs'].H1_rel_diff_M_vs_T_pct.abs().max():.2f}% of each other on every market; Mamba was "
        f"significantly better only on GBP/USD, and on USD/JPY the Transformer was nominally better. H1 was therefore "
        f"supported in {sup('H1_supported')} of {n_cases} market-target cases, all of the failures being at the 1-hour "
        f"horizon or on USD/JPY.")
    D.para(
        f"The claim that the hybrid matches the better expert replicated well. Non-inferiority within the pre-specified "
        f"2% margin held in {sup('H2_2pct_supported')} of {n_cases} cases; the exception is {{rv}} on EUR/USD, where the "
        f"hybrid was {abs(r.s('EURUSD', 'rv24', 'H2_rel_diff_vs_better_pct')):.2f}% less accurate than the Transformer. Under the "
        f"strict 0.5% margin non-inferiority held in {sup('H2_0_5pct_supported')} of {n_cases} cases. H3 was supported in "
        f"{sup('H3_supported')} of {n_cases} cases: when the two experts are almost equally accurate, as at the 1-hour "
        f"horizon on the new markets, a significant improvement over the worse expert cannot be expected. The worst "
        f"shortfall of the hybrid relative to the better expert was {S.H2_rel_diff_vs_better_pct.max():.2f}%, compared "
        f"with gaps between the experts of up to {S.H1_rel_diff_M_vs_T_pct.abs().max():.2f}%.")
    D.caption("Table", "Pre-specified hypotheses on four markets (confirmatory seeds; Holm correction over the eight tests of "
                       "each market).")
    rows = []
    for a in ASSETS:
        for tg in TG:
            g = lambda c: r.s(a, tg, c)
            mk = lambda ok: "✓" if ok else "✗"
            rows.append([PAIR[a], "{abs}" if tg == "abs" else "{rv}", g("better_expert"),
                         f"{pct(g('H1_rel_diff_M_vs_T_pct'))} ({pv(g('H1_p_holm'))}) {mk(g('H1_supported'))}",
                         f"{pct(g('H2_rel_diff_vs_better_pct'))}",
                         f"{pv(g('H2_2pct_p_holm'))} {mk(g('H2_2pct_supported'))}",
                         f"{pv(g('H2_0_5pct_p_holm'))} {mk(g('H2_0_5pct_supported'))}",
                         f"{pct(g('H3_rel_diff_vs_worse_pct'))} ({pv(g('H3_p_holm'))}) {mk(g('H3_supported'))}",
                         f"{100 * g('trans_usage_hybrid'):.1f}%"])
    D.table(["Pair", "Target", "Better expert", "H1: Mamba vs Transf.", "H2: hybrid vs better", "H2: p NI 2%",
             "H2: p NI 0.5%", "H3: hybrid vs worse", "Transf. usage"], rows,
            [950, 750, 1150, 1600, 1050, 1000, 1050, 1500, 850],
            note="Note: Relative MSE differences with Holm-adjusted p-values in parentheses; ✓ hypothesis supported, "
                 "✗ not supported. H1 requires a significant difference with the stated sign (Mamba better for "
                 "{abs}, Transformer better for {rv}).")
    D.figure(RES / "figures_v2" / "FigB_cross_market.png",
             "Relative MSE differences behind H1–H3 and against the static hybrid on the four markets.",
             note="Note: Negative values mean that the first model of the pair is more accurate.")

    # ---- 4.4 static hybrid and combinations
    D.h2("4.4. Static hybrid, expert combinations and the cost of selection")
    D.para(
        f"Table 6 compares the hybrid with the alternatives that do not require routing. Against the static hybrid the "
        f"hybrid was significantly more accurate in {WORDS[len(static_sig_better)]} case "
        f"({', '.join(PAIR[x] + ' ' + ('{abs}' if y == 'abs' else '{rv}') for x, y in zip(static_sig_better.asset, static_sig_better.target))}, "
        f"{pct(float(static_sig_better.vs_Static_rel_diff_pct.iloc[0]))}), significantly less accurate in "
        f"{WORDS[len(static_sig_worse)]}, and statistically indistinguishable in the remaining "
        f"{WORDS[n_cases - len(static_sig_better) - len(static_sig_worse)]}; non-inferiority to the static hybrid within 2% "
        f"held in {int((S.vs_Static_p_NI_2pct < 0.05).sum())} of {n_cases} cases. Executing both architectures for every "
        f"input therefore did not buy accuracy, while it raises the cost substantially (last column). Expert averaging "
        f"was significantly more accurate than the hybrid for {{abs}} on "
        f"{' and '.join(PAIR[x] for x in avg_sig_worse.asset)} (by {avg_sig_worse.vs_AvgMT_rel_diff_pct.min():.2f}–"
        f"{avg_sig_worse.vs_AvgMT_rel_diff_pct.max():.2f}%), and indistinguishable elsewhere; averaging is a strong but "
        f"expensive benchmark, since it always executes both experts.")
    D.caption("Table", "Hybrid versus the static hybrid, expert averaging and validation selection, with the expected cost at "
                       "L = 48.")
    rows = []
    for a in ASSETS:
        for tg in TG:
            k = r.b(a, tg, "Hybrid", "StaticHybrid", "K")
            av, vs = r.b(a, tg, "Hybrid", "AvgMT"), r.b(a, tg, "Hybrid", "ValSelect")
            f = f48[(f48.asset == a) & (f48.target == tg)].iloc[0]
            rows.append([PAIR[a], "{abs}" if tg == "abs" else "{rv}", f"{pct(k.rel_diff_pct)} ({pv(k.p_holm)})",
                         pv(k["p_NI_2pct"]), f"{pct(av.rel_diff_pct)} ({pv(av.p_holm)})",
                         f"{pct(vs.rel_diff_pct)} ({pv(vs.p_holm)})", r.s(a, tg, "ValSelect_choices").replace("Transformer", "T").replace("Mamba", "M"),
                         f"{f.Hybrid_MFLOP:.2f} / {f.StaticHybrid_MFLOP:.2f} / {f.AvgMT_MFLOP:.2f}"])
    D.table(["Pair", "Target", "vs static hybrid", "p NI 2%", "vs expert average", "vs validation selection",
             "Validation choice (w1/w2/w3)", "MFLOP: hybrid / static / average"], rows,
            [950, 750, 1500, 850, 1500, 1500, 1200, 1650],
            note="Note: Relative MSE difference of the hybrid and Holm-adjusted DM p-value. M: Mamba, T: Transformer. "
                 "The hybrid cost uses the Transformer share learned on each market and target.")
    D.para(
        f"Validation-based selection, the natural way of choosing an architecture before deployment, picked the expert "
        f"that turned out to be weaker on the test window in {vs_wrong} of {vs_tot} market-target-window combinations. The "
        f"validation signal is noisy relative to the gap between the architectures, which is the situation in which an "
        f"automatic choice is useful. The worst-case regret, the relative MSE excess over the better standalone expert "
        f"in the worse of the two tasks (Table 7), summarises the risk of committing to one approach. Over the four "
        f"markets the largest worst-case regret was {worst['Mamba']:.2f}% for Mamba, {worst['ValSelect']:.2f}% for "
        f"validation selection, {worst['Hybrid']:.2f}% for the hybrid, {worst['AvgMT']:.2f}% for expert averaging and "
        f"{worst['Transformer']:.2f}% for the Transformer. On these four currency pairs a practitioner who always chose "
        f"the Transformer would thus have done slightly better than the router, because the 1-hour differences between "
        f"the experts were small outside GBP/USD; this choice, however, is known only ex post, and it is the more "
        f"expensive one at the 1-hour horizon.")
    D.caption("Table", "Worst-case regret: relative MSE excess over the better standalone expert, worse of the two targets.")
    rows = []
    for a in ASSETS:
        Fm = r.t[a]["F"].set_index("model")
        rows.append([PAIR[a]] + [f"{num(float(Fm.loc[m_, 'abs']), 2)} / {num(float(Fm.loc[m_, 'rv24']), 2)} "
                                 f"({num(float(Fm.loc[m_, 'worst_case']), 2)})"
                                 for m_ in ["Mamba", "Transformer", "Hybrid", "AvgMT", "ValSelect"]])
    D.table(["Pair", "Mamba", "Transformer", "Hybrid", "Expert average", "Validation selection"], rows,
            [900, 1750, 1750, 1750, 1750, 1750], size=16,
            note="Note: Entries are regret on {abs} / regret on {rv} (worst case), in per cent. Negative regret means that "
                 "the model was more accurate than the better expert.")

    # ---- 4.5 volatility benchmarks and alternative losses
    D.h2("4.5. Volatility benchmarks and alternative loss functions")
    nn_ = r.t[gb]["N"]
    nonfin = int(sum(int(r.t[a]["N"].n_nonfinite_replaced.sum()) for a in ASSETS if "n_nonfinite_replaced" in r.t[a]["N"]))
    D.para(
        f"Table 8 compares the hybrid with the GARCH-type benchmarks. Estimated on raw hourly returns, GARCH(1,1) and "
        f"EGARCH(1,1) were far less accurate than every neural model (the hybrid was "
        f"{-S.vs_GARCH_rel_diff_pct.max():.1f}–{-S.vs_GARCH_rel_diff_pct.min():.1f}% more accurate than GARCH in MSE); the "
        f"estimated persistence on raw hourly returns is distorted by the intraday volatility pattern, and their "
        f"24-hour forecasts are biased upwards. The seasonally adjusted versions are much stronger. For {{rv}} the hybrid "
        f"was still {-rv_gs[0]:.1f}–{-rv_gs[1]:.1f}% more accurate than GARCH-S and {-rv_egs[0]:.1f}–{-rv_egs[1]:.1f}% more "
        f"accurate than EGARCH-S in MSE on every market (Holm-adjusted p < 0.001). For {{abs}}, however, it was "
        f"significantly more accurate than GARCH-S only on {' and '.join(PAIR[x] for x in gs_abs_sig.asset) or 'no market'}, "
        f"and EGARCH-S was nominally or significantly more accurate than the hybrid on "
        f"{', '.join(PAIR[x] for x in g_abs[g_abs.vs_EGARCH_S_rel_diff_pct > 0].asset)}. In {WORDS.get(nonfin, nonfin)} of the GARCH-type "
        f"forecasts (plain EGARCH) the simulated variance was not finite, and the previous forecast was carried forward.")
    D.caption("Table", "Hybrid versus GARCH-type benchmarks (MSE, standardised targets).")
    rows = []
    for a in ASSETS:
        for tg in TG:
            rows.append([PAIR[a], "{abs}" if tg == "abs" else "{rv}"] +
                        [f"{pct(r.s(a, tg, f'vs_{g}_rel_diff_pct'), 1)} ({pv(r.s(a, tg, f'vs_{g}_p_holm'))})"
                         for g in ["GARCH", "EGARCH", "GARCH_S", "EGARCH_S"]])
    D.table(["Pair", "Target", "vs GARCH", "vs EGARCH", "vs GARCH-S", "vs EGARCH-S"], rows,
            [1000, 800, 1800, 1800, 1800, 1800],
            note="Note: Relative MSE difference of the hybrid; Holm-adjusted p-values (family: all comparisons of the "
                 "hybrid for one target and loss) in parentheses. -S: hour-of-day volatility adjustment.")
    q = lambda a, c: r.m(a, "rv24", "QLIKE", "Hybrid", c)
    mae_max = max(abs(r.m(a, 'abs', 'MAE', 'Hybrid', c).rel_diff_pct) for a in ASSETS for c in ['Mamba', 'Transformer', 'StaticHybrid'])
    mae_gs_sig = sum((r.m(a, 'abs', 'MAE', 'Hybrid', 'GARCH_S').rel_diff_pct < 0) & (r.m(a, 'abs', 'MAE', 'Hybrid', 'GARCH_S').p_holm < 0.05) for a in ASSETS)
    mae_gs = sum(r.m(a, 'abs', 'MAE', 'Hybrid', 'GARCH_S').rel_diff_pct < 0 for a in ASSETS)
    ql_gs = sum(q(a, 'GARCH_S').rel_diff_pct > 0 for a in ASSETS)
    ql_egs = sum(q(a, 'EGARCH_S').rel_diff_pct > 0 for a in ASSETS)
    D.para(
        "Under the alternative losses the picture changes in a way that is informative about the models (Table 9). "
        f"Under the absolute error for {{abs}} the hybrid stayed within {mae_max:.1f}% of the two experts and the static "
        f"hybrid on every market and had a lower absolute error than GARCH-S on {WORDS[mae_gs]} of the four, significantly on {WORDS[mae_gs_sig]}. Under QLIKE, which "
        "penalises under-prediction of volatility more heavily than over-prediction, the advantage of the neural models "
        "over the seasonally adjusted GARCH models disappears: GARCH-S and EGARCH-S had a nominally lower QLIKE than the "
        f"hybrid on {WORDS[ql_gs]} and {WORDS[ql_egs]} of the four markets, respectively, significantly so for EGARCH-S on EUR/USD ({pct(q('EURUSD', 'EGARCH_S').rel_diff_pct)}, "
        f"Holm-adjusted {peq(q('EURUSD', 'EGARCH_S').p_holm)}). On EUR/USD the hybrid also had a significantly higher "
        f"QLIKE than the Transformer and the static hybrid. The networks are trained to minimise the squared error of "
        f"log volatility, which treats over- and under-prediction symmetrically; a QLIKE-based training loss is a "
        f"natural extension.")
    D.caption("Table", "Alternative losses: absolute error for {abs} and QLIKE for {rv}; hybrid versus selected models.")
    rows = []
    for a in ASSETS:
        for tg, ls in [("abs", "MAE"), ("rv24", "QLIKE")]:
            row = [PAIR[a], ("{abs}, MAE" if tg == "abs" else "{rv}, QLIKE"), num(r.loss(a, tg, ls, "Hybrid"), 4)]
            for c in ["Mamba", "Transformer", "StaticHybrid", "GARCH_S", "EGARCH_S"]:
                mm = r.m(a, tg, ls, "Hybrid", c)
                row.append(f"{pct(mm.rel_diff_pct, 1)} ({pv(mm.p_holm)})" if mm is not None else "–")
            rows.append(row)
    D.table(["Pair", "Target, loss", "Hybrid", "vs Mamba", "vs Transformer", "vs static hybrid", "vs GARCH-S", "vs EGARCH-S"],
            rows, [900, 1150, 850, 1300, 1300, 1300, 1300, 1300], size=16,
            note="Note: Hybrid: average loss over the out-of-sample period; other columns: relative loss difference of the "
                 "hybrid with Holm-adjusted DM p-value.")

    # ---- 4.6 exploratory seeds
    D.h2("4.6. Replication across seed sets on GBP/USD")
    X = r.X6
    xg = lambda tg, a_, b_: X[(X.target == tg) & (X.A == a_) & (X.B == b_)].iloc[0]
    D.para(
        "The exploratory seeds 0–2 were re-trained on the same hardware as the confirmatory runs (Table 10). Because "
        "GPU computations are not bit-wise deterministic, these forecasts differ slightly from the exploratory run on "
        "which the hypotheses were formulated. In both seed sets the task-dependent difference between the experts is "
        f"present and the hybrid stays within the 2% margin of the better expert. On the exploratory seeds, however, "
        f"the hybrid was {abs(xg('rv24', 'Hybrid', 'Transformer').rel_diff_pct):.2f}% less accurate than the Transformer on "
        f"{{rv}} ({peq(xg('rv24', 'Hybrid', 'Transformer').p)}), and its advantage over Mamba on {{rv}} was not "
        f"significant ({peq(xg('rv24', 'Hybrid', 'Mamba').p)}); seed-level variation is thus of the same order as the "
        f"differences between the architectures.")
    D.caption("Table", "GBP/USD, exploratory seeds 0–2: same protocol, unadjusted p-values.")
    rows = []
    for tg in TG:
        for a_, b_ in [("Mamba", "Transformer"), ("Hybrid", "Mamba"), ("Hybrid", "Transformer")]:
            z = xg(tg, a_, b_)
            rows.append(["{abs}" if tg == "abs" else "{rv}", f"{a_} vs {b_}", pct(z.rel_diff_pct), num(z.DM, 2), pv(z.p),
                         pv(z.p_noninferior) if a_ == "Hybrid" else "–"])
    D.table(["Target", "A vs B", "Rel. diff.", "DM", "p", "p NI 2%"], rows, [900, 2600, 1300, 1000, 1100, 1100])

    # ---- 4.7 router
    D.h2("4.7. Are the routing decisions informative?")
    Dg = r.t[gb]["D"].set_index("target")
    pa = {a: float(r.t[a]["D"].set_index("target").loc["abs", "p_perm"]) for a in ASSETS}
    D.keep(83)
    D.para(
        f"On GBP/USD at the 1-hour horizon the learned decisions were better than random routing at the same attention "
        f"budget: the hybrid attained an MSE of {num(Dg.loc['abs', 'MSE_hybrid'])}, below the 5–95% range of the random "
        f"router ({num(Dg.loc['abs', 'MSE_random_q05'])}–{num(Dg.loc['abs', 'MSE_random_q95'])}, "
        f"p = {Dg.loc['abs', 'p_perm']:.3f}), and reversing its decisions raised the error to "
        f"{num(Dg.loc['abs', 'MSE_anti_router'])}. The same holds on EUR/USD (p = {pa['EURUSD']:.3f}) but not on USD/JPY "
        f"(p = {pa['USDJPY']:.3f}) or EUR/GBP (p = {pa['EURGBP']:.3f}). At the 24-hour horizon almost all inputs go to the "
        f"Transformer and a random router with the same rate is nearly identical; here the value of the router lies in "
        f"the task-level choice, and reversing it increased the error on "
        f"{'every market' if anti_all else 'most markets'} (on GBP/USD to {num(Dg.loc['rv24', 'MSE_anti_router'])}, "
        f"{pct(100 * (Dg.loc['rv24', 'MSE_anti_router'] / Dg.loc['rv24', 'MSE_hybrid'] - 1))}). Applying the router's "
        f"probabilities as soft weights at inference, which requires executing both experts, gave MSEs of "
        f"{num(Dg.loc['abs', 'MSE_soft_inference'])} and {num(Dg.loc['rv24', 'MSE_soft_inference'])} on GBP/USD, i.e. no "
        f"relevant gain from executing both experts.")
    rdv = RD.set_index(["asset", "target", "group"])
    ru = lambda a, tg, g: 100 * float(rdv.loc[(a, tg, g), "trans_usage"])
    mono_abs = all(ru(a, "abs", "vol_low") < ru(a, "abs", "vol_mid") < ru(a, "abs", "vol_high") for a in ASSETS)
    tb = [100 * float(rdv.loc[(a, "abs", "routed_to_T"), "share_T_better"]) for a in ASSETS]
    D.para(
        f"To describe what drives the decisions, Table {D.n_tab + 1} reports the share of inputs routed to the Transformer by "
        f"volatility state (terciles of the trailing 24-hour realised volatility with training-period thresholds, and "
        f"the top decile of the ATR). This analysis is descriptive and was not specified in advance. At the 1-hour "
        f"horizon the share rose with volatility on {'every market' if mono_abs else 'most markets'}, from "
        f"{min(ru(a, 'abs', 'vol_low') for a in ASSETS):.0f}–{max(ru(a, 'abs', 'vol_low') for a in ASSETS):.0f}% in the "
        f"lowest tercile to {min(ru(a, 'abs', 'vol_high') for a in ASSETS):.0f}–"
        f"{max(ru(a, 'abs', 'vol_high') for a in ASSETS):.0f}% in the highest, whereas the hour of the day had little "
        f"effect. The router thus uses the Transformer mainly in turbulent hours. These within-task switches, however, "
        f"did not pick the expert that was more accurate ex post: among the inputs sent to the Transformer, the "
        f"Transformer had the lower squared error in only {min(tb):.0f}–{max(tb):.0f}% of cases. At the 24-hour "
        f"horizon the share was {min(ru(a, 'rv24', g) for a in ASSETS for g in ['vol_low', 'vol_mid', 'vol_high']):.0f}–"
        f"{max(ru(a, 'rv24', g) for a in ASSETS for g in ['vol_low', 'vol_mid', 'vol_high']):.0f}% in every volatility "
        f"state. The informative part of the routing is therefore the choice between tasks; within a task the "
        f"switching follows the volatility state but adds little accuracy, consistent with the random-router "
        f"comparison above.")
    D.caption("Table", "Share of inputs routed to the Transformer by volatility state (confirmatory seeds, four markets).")
    rows = []
    for a in ASSETS:
        for tg in TG:
            rows.append([PAIR[a], "{abs}" if tg == "abs" else "{rv}"] +
                        [f"{ru(a, tg, g):.1f}%" for g in ["all", "vol_low", "vol_mid", "vol_high", "atr_top10"]] +
                        [f"{100 * float(rdv.loc[(a, tg, 'routed_to_T'), 'share_T_better']):.1f}%"])
    D.table(["Pair", "Target", "All", "Low vol.", "Medium vol.", "High vol.", "ATR top decile",
             "T better when routed to T"], rows, [950, 750, 950, 1050, 1150, 1050, 1250, 1600],
            note="Note: Volatility terciles of the trailing 24-hour realised volatility, thresholds from the training "
                 "period of each window. Last column: share of inputs routed to the Transformer (by the majority of "
                 "seeds) for which the Transformer had the lower squared error. Descriptive analysis.")

    # ---- 4.8 robustness
    D.h2("4.8. Robustness across windows and market regimes (GBP/USD)")
    Cw = r.t[gb]["Cw"]
    cw = lambda tg, w, a_, b_: Cw[(Cw.target == tg) & (Cw.window == w) & (Cw.A == a_) & (Cw.B == b_)].iloc[0]
    D.para(
        f"Table {D.n_tab + 1} reports the tests separately for the three windows. The magnitude of the differences varies with "
        f"market conditions. In the window containing the 2022 gilt crisis the MSE of the hybrid on {{rv}} was "
        f"{lh(cw('rv24', 1, 'Hybrid', 'Transformer').rel_diff_pct)} than that of the Transformer "
        f"({peq(cw('rv24', 1, 'Hybrid', 'Transformer').p)}); in the last window the Transformer was clearly the better "
        f"expert on {{rv}} (Mamba {pct(cw('rv24', 2, 'Mamba', 'Transformer').rel_diff_pct)}, "
        f"{peq(cw('rv24', 2, 'Mamba', 'Transformer').p)}) and the hybrid matched it "
        f"(MSE {lh(cw('rv24', 2, 'Hybrid', 'Transformer').rel_diff_pct)}). Fig {D.n_fig + 1} shows the forecasts around the September "
        f"2022 mini-budget: all models under-predicted the jump in volatility, the seasonally adjusted GARCH reacted "
        f"faster after it, and the hybrid tracked the Transformer, to which it routed almost all inputs.")
    D.caption("Table", "GBP/USD: relative MSE difference (p-value of the DM test) in each walk-forward window.")
    rows = []
    for tg in TG:
        for w in range(3):
            rows.append(["{abs}" if tg == "abs" else "{rv}", ["1 (2021/22)", "2 (2022/23)", "3 (2023/24)"][w]] +
                        [f"{pct(cw(tg, w, a_, b_).rel_diff_pct)} ({pv(cw(tg, w, a_, b_).p)})"
                         for a_, b_ in [("Mamba", "Transformer"), ("Hybrid", "Mamba"), ("Hybrid", "Transformer"),
                                        ("Hybrid", "AvgMT")]])
    D.table(["Target", "Window", "Mamba vs Transformer", "Hybrid vs Mamba", "Hybrid vs Transformer", "Hybrid vs average"],
            rows, [800, 1200, 1750, 1750, 1750, 1750],
            note="Note: Negative values mean that the first model is more accurate; unadjusted p-values.")
    D.figure(RES / "figures_v2" / "FigD_crisis_forecast.png",
             "GBP/USD: realised 24-hour log volatility and the forecasts of the hybrid, the two experts, HAR and GARCH-S "
             "around the 2022 mini-budget (seed averages).",
             note="Note: Gaps are weekends. Forecasts are shown on the scale of the target; GARCH-S forecasts are clipped "
                  "at the same bound as the target.")
    Hh = r.t[gb]["H"]
    hm = lambda tg, rg: Hh[(Hh.target == tg) & (Hh.regime == rg) & (Hh.A == "Mamba") & (Hh.B == "Transformer")].iloc[0]
    D.keep(95, [("Table 7 summarises the results and Figure 3 visualises them.", f"Table {D.n_tab + 1} summarises the results and Fig {D.n_fig + 1} visualises them.")])
    reg = [("vol_low", "Low volatility (lower tercile)"), ("vol_mid", "Medium volatility"),
           ("vol_high", "High volatility (upper tercile)"), ("atr_top10", "ATR top decile (1 window)"),
           ("sess_asia_00-07", "Asian session 00–07"), ("sess_london_07-12", "London 07–12"),
           ("sess_overlap_12-16", "London–New York overlap 12–16"), ("sess_ny_16-21", "New York 16–21"),
           ("sess_late_21-24", "Late trading 21–24"), ("mini_budget_2022", "Mini-budget 2022 (1 window)")]
    D.caption("Table", "GBP/USD: relative MSE difference between Mamba and the Transformer in pre-defined regimes, "
                       "averaged over windows.")
    rows = [[lab_] + [x for tg in TG for x in (pct(hm(tg, rg).mean_rel_pct), pv(hm(tg, rg).p_holm))] for rg, lab_ in reg]
    D.table(["Regime", "{abs}: rel. diff.", "{abs}: p (Holm)", "{rv}: rel. diff.", "{rv}: p (Holm)"], rows,
            [3000, 1400, 1300, 1400, 1300],
            note="Note: Negative values favour Mamba. p-values are combined across windows (Stouffer) and Holm-adjusted "
                 "within each target.")
    sig = Hh[(Hh.A == "Mamba") & (Hh.B == "Transformer") & (Hh.robust == True)]          # noqa: E712
    D.para(
        f"At the 1-hour horizon Mamba was more accurate than the Transformer in most regimes, and the effects that "
        f"remained significant after correction and had the same sign in all windows "
        f"({'; '.join(dict(reg).get(x, x) + ' ' + pct(y) for x, y in zip(sig[sig.target == 'abs'].regime, sig[sig.target == 'abs'].mean_rel_pct))}) "
        f"point in the same direction as the task-level result. At the 24-hour horizon the Transformer was favoured in "
        f"calm and moderate regimes and in all trading sessions, whereas in the two stress episodes, which fall within a "
        f"single window, Mamba was nominally more accurate ({pct(hm('rv24', 'atr_top10').mean_rel_pct, 1)} and "
        f"{pct(hm('rv24', 'mini_budget_2022').mean_rel_pct, 1)}); these differences do not survive the correction. The "
        f"regime analysis gives no support for a routing rule based on a volatility threshold and identifies the task "
        f"as the dominant factor (Fig {D.n_fig + 1}).")
    D.figure(RES / "figures_v2" / "FigE_regimes.png",
             "GBP/USD: relative MSE difference between Mamba and the Transformer in pre-defined regimes (negative: Mamba "
             "more accurate).",
             note="Note: Hatched dark bars mark effects that are significant after Holm correction and have the same sign "
                  "in all windows.")

    # ---- 4.9 ablation
    D.h2("4.9. Ablation study")
    E = r.t[gb]["E"].set_index(["target", "variant"])
    D.keep(104, [("and each variant is compared with the full model trained with the same seed (Table 8)",
                  f"and each variant is compared with the full model trained with the same seed (Table {D.n_tab + 1})")]
           if "(Table 8)" in "".join(t.text or "" for t in D.P[104].iter(qn("w:t"))) else [])
    D.caption("Table", "GBP/USD: ablation on both targets (seed 3, full out-of-sample period).")
    var = [("Hybrid_ref", "Full model"), ("Abl_LinearRouter", "Linear router"),
           ("Abl_SoftGumbel", "Soft Gumbel-Softmax in training"), ("Abl_NoExpertWarmup", "No expert warm-up"),
           ("Abl_Tau1.0", "Fixed τ = 1.0"), ("Abl_Tau0.2", "Fixed τ = 0.2"),
           ("Abl_SoftInference", "Soft routing at inference (both experts)"), ("Mamba_ref", "Pure Mamba"),
           ("Transformer_ref", "Pure Transformer")]

    def star(p):
        return "" if pd.isna(p) else "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    rows = []
    for v, lab_ in var:
        row = [lab_]
        for tg in TG:
            e = E.loc[(tg, v)]
            row += [num(e.MSE), "–" if v == "Hybrid_ref" else pct(e.delta_vs_full_pct) + star(e.p_vs_full),
                    f"{100 * e.trans_usage:.1f}%"]
        rows.append(row)
    D.table(["Variant", "{abs} MSE", "Δ vs full", "Transf. usage", "{rv} MSE", "Δ vs full", "Transf. usage"], rows,
            [2900, 1000, 1100, 1050, 1000, 1100, 1050],
            note="Note: Δ is the relative MSE difference to the full model trained with the same seed; * p < 0.05, "
                 "** p < 0.01, *** p < 0.001 (DM test).")
    el = lambda a, tg: r.t[a]["E"].set_index(["target", "variant"]).loc[(tg, "Abl_LinearRouter")]
    D.para(
        f"A linear router raised the error at the 1-hour horizon on GBP/USD "
        f"({pct(E.loc[('abs', 'Abl_LinearRouter')].delta_vs_full_pct)}) while sending "
        f"{100 * E.loc[('abs', 'Abl_LinearRouter')].trans_usage:.0f}% of the inputs to the Transformer, i.e. it spent "
        f"more computation for a worse result. The same ablation run on the other markets shows that this is not a "
        f"universal effect: at the 1-hour horizon the change was "
        f"{', '.join(PAIR[a] + ' ' + pct(el(a, 'abs').delta_vs_full_pct) for a in ASSETS)}. The other components had "
        f"smaller and inconsistent effects, and soft routing at inference did not justify executing both experts. "
        f"Because the ablation uses a single seed, it should be read as indicative; with seed 3 the full model on "
        f"GBP/USD used the Transformer for only {100 * E.loc[('abs', 'Hybrid_ref')].trans_usage:.1f}% of the {{abs}} inputs, "
        f"another illustration of the seed dependence of the operating point.")

    # ---- 4.10 joint (multi-task) model
    D.h2("4.10. A single model for both tasks")
    D.para(
        "In the experiments so far each task has its own model, so the router chooses between experts within a task. A "
        "stronger test of whether routing can discover a task-dependent choice is to train one network on both tasks at "
        "once. In the multi-task experiment each input window carries an additional constant channel identifying the "
        "task (−1 for {abs}, +1 for {rv}); the training rows of both tasks are pooled, and a single Mamba, a single "
        "Transformer and a single hybrid are trained with the unchanged training routine, settings, windows and early "
        "stopping on the union of both validation sets. The router sees the task channel in the last embedded step and "
        "can therefore choose the expert per task as well as per input. Four hypotheses were fixed after an exploratory "
        "run on GBP/USD (seeds 0–2) and before the confirmatory runs (seeds 3–5) on the four markets: J1, the "
        "Transformer usage of the joint hybrid is higher for {rv} than for {abs}; J2, the joint hybrid is non-inferior "
        "to the better joint single-architecture model (margin 2%, with 0.5% as a secondary margin); J3, it is "
        "significantly more accurate than the worse one (Holm correction within task); J4, its worst-case regret over "
        "the two tasks is lower than that of both joint single-architecture models.")
    j2, j205, j3 = int(JS.J2_2pct.sum()), int(JS.J2_05pct.sum()), int(JS.J3.sum())
    j4 = int(jm.J4.sum())
    j3c = JS[JS.J3]
    sgl = lambda a, tg: r.t[a]["J2"][(r.t[a]["J2"].target == tg) & (r.t[a]["J2"].A == "Joint_Hybrid") &
                                     (r.t[a]["J2"].B == "Single_Hybrid")].iloc[0]
    sg_worse = [(a, tg) for a in ASSETS for tg in TG if sgl(a, tg).p_holm < 0.05 and sgl(a, tg).rel_diff_pct > 0]
    sg_better = [(a, tg) for a in ASSETS for tg in TG if sgl(a, tg).p_holm < 0.05 and sgl(a, tg).rel_diff_pct < 0]
    j2fail = JS[~JS.J2_2pct]
    D.para(
        f"The allocation replicated: J1 held on {WORDS[j1]} of {WORDS[n_mkt]} markets, with the joint "
        f"hybrid sending {ju_abs.min():.0f}–{ju_abs.max():.0f}% of the {{abs}} inputs and {ju_rv.min():.0f}–"
        f"{ju_rv.max():.0f}% of the {{rv}} inputs to the Transformer (Table {D.n_tab + 1}). A single network therefore "
        f"learns to use the Transformer for the 24-hour task without being told which expert suits which task. The "
        f"accuracy claims replicated only in part. Non-inferiority to the better joint single-architecture model at the "
        f"2% margin held in {j2} of {n_cases} cases"
        + (f" (the exception is {', '.join(PAIR[x] + ' ' + ('{abs}' if y == 'abs' else '{rv}') for x, y in zip(j2fail.asset, j2fail.target))}, "
           f"{', '.join(pct(v) for v in j2fail.rel_diff_vs_better_pct)})" if len(j2fail) else "")
        + f", and at the 0.5% margin in {WORDS[j205]}. The joint hybrid was significantly more accurate than the worse "
        f"joint model in {WORDS[j3]} cases ({', '.join(PAIR[x] + ' ' + ('{abs}' if y == 'abs' else '{rv}') for x, y in zip(j3c.asset, j3c.target))}), "
        f"and its worst-case regret was the lowest of the three joint models on {WORDS[j4]} of the {WORDS[n_mkt]} "
        f"markets (J4). Compared with the separate single-task hybrids, the joint hybrid was significantly less accurate "
        f"in {WORDS[len(sg_worse)]} and significantly more accurate in {WORDS[len(sg_better)]} of the {n_cases} cases "
        f"(Holm-adjusted), so sharing one network between the tasks did not improve accuracy. The exploratory seeds had "
        f"suggested stronger accuracy gains of the joint hybrid; these did not replicate on the confirmatory seeds.")
    D.caption("Table", "Multi-task model: Transformer usage and pre-specified tests J1–J4 (confirmatory seeds 3–5).")
    rows = []
    mk = lambda ok: "✓" if ok else "✗"
    for a in ASSETS:
        for tg in TG:
            q = JS[(JS.asset == a) & (JS.target == tg)].iloc[0]
            u = q.trans_usage_abs if tg == "abs" else q.trans_usage_rv24
            sg = sgl(a, tg)
            rows.append([PAIR[a], "{abs}" if tg == "abs" else "{rv}", f"{100 * u:.1f}%" + (f" {mk(q.J1)}" if tg == "rv24" else ""),
                         q.better.replace("Joint_", ""),
                         f"{pct(q.rel_diff_vs_better_pct)} ({pv(q.p_NI_2pct)}) {mk(q.J2_2pct)}",
                         f"{pct(q.rel_diff_vs_worse_pct)} ({pv(q.p_holm_vs_worse)}) {mk(q.J3)}",
                         (f"{num(q.worst_regret_Hybrid, 2)} / {num(q.worst_regret_Mamba, 2)} / "
                          f"{num(q.worst_regret_Transformer, 2)} {mk(q.J4)}") if tg == "abs" else "",
                         f"{pct(sg.rel_diff_pct)} ({pv(sg.p_holm)})"])
    D.table(["Pair", "Target", "Transf. usage (J1)", "Better joint model", "J2: vs better (p NI 2%)",
             "J3: vs worse (p Holm)", "J4: worst regret H / M / T", "vs single-task hybrid"], rows,
            [900, 700, 1100, 1050, 1550, 1500, 1750, 1350], size=16,
            note="Note: Relative MSE differences of the joint hybrid. J1 compares the usage for {rv} with that for {abs} "
                 "of the same market; J4 compares the worst-case regret (per cent, worse of the two tasks) of the joint "
                 "hybrid (H), joint Mamba (M) and joint Transformer (T). Last column: Holm-adjusted DM p-value.")

    # ---- 4.11 model confidence set and Value-at-Risk
    D.h2("4.11. Model confidence sets and Value-at-Risk")
    D.para(
        "Pairwise tests answer whether the hybrid differs from a given comparator, not whether it belongs to the group "
        "of best models. We therefore compute the 90% model confidence set (MCS; Hansen et al., 2011) over 15 models: "
        "the two experts, the hybrid, the static hybrid, expert averaging, validation selection, ridge regression, HAR, "
        "PatchTST, DLinear, NLinear and the four GARCH-type models, using the range statistic, a stationary bootstrap "
        "(Politis & Romano, 1994) with 1,000 replications and a mean block length of 24 hours for one-hour losses and 48 "
        "hours for 24-hour losses. To assess the forecasts in a risk-management use, each volatility forecast is "
        "converted into a Value-at-Risk (VaR) forecast for a long position. The 1-hour forecast of the absolute return "
        "gives σ̂ = ŷ/E|z| (with ŷ floored at 10% of the training mean of the absolute return), where z is a unit-variance Student-t variable with the degrees of freedom of the seasonal "
        "GARCH model estimated on the training period (common to all models), and VaR = −q_α(z)·σ̂; the 24-hour "
        "realised-volatility forecast gives σ̂₂₄ = √24·exp(ŷ) and a Gaussian quantile for the 24-hour return. We use "
        "α = 1% and 5% and evaluate the forecasts with the quantile (tick) loss (Giacomini & Komunjer, 2005), by "
        "MCS membership and by DM tests, and their calibration with the unconditional coverage test of Kupiec (1995) "
        "and, for the 1-hour VaR, the conditional coverage test of Christoffersen (1998); the 24-hour VaR is backtested "
        "on non-overlapping origins. The design and four hypotheses (E1: the hybrid belongs to the MSE confidence set; "
        "E2: it belongs to the tick-loss confidence set; E3: its tick loss is significantly lower than that of GARCH-S; "
        "E4: its VaR coverage is not rejected) were registered before the computation for GBP/USD, EUR/USD and EUR/GBP; "
        "USD/JPY is reported alongside.")
    sz = lambda a, key: int(r.t[a]["mcs"][r.t[a]["mcs"].loss == key].in_mcs90.sum())
    ridge_only = [a for a in ASSETS if sz(a, "abs|MSE") == 1 and inm(a, "abs|MSE", "Ridge")]
    gs_var1 = [a for a in ASSETS if any(inm(a, k_, g_) for k_ in ["VaR1h_1pct|tick", "VaR1h_5pct|tick"] for g_ in ["GARCH_S", "EGARCH_S"])]
    kup = int((tick.p_kupiec >= 0.05).sum())
    hyp = ES[ES.hypothesis_asset]
    hyp_t = hyp[hyp.loss.str.endswith("|tick")]
    e1 = int(hyp[hyp.loss.str.endswith("|MSE")].Hybrid_in_mcs90.sum())
    e2, e3, e4 = int(hyp_t.Hybrid_in_mcs90.sum()), int((hyp_t.E3 == True).sum()), int((hyp_t.p_kupiec >= 0.05).sum())  # noqa: E712
    var_hyb = {a: sum(inm(a, k_, "Hybrid") for k_ in ["VaR1h_1pct|tick", "VaR1h_5pct|tick", "VaR24h_1pct|tick",
                                                    "VaR24h_5pct|tick"]) for a in ASSETS}
    D.para(
        f"The confidence sets confirm the division between the tasks (Table {D.n_tab + 1}). For {{rv}} the hybrid "
        f"belonged to the MSE confidence set on {WORDS[mcs_rv]} of the {WORDS[n_mkt]} markets and to the QLIKE "
        f"confidence set on {WORDS[mcs_ql]}. For {{abs}} it belonged to it on {WORDS[mcs_abs]}, whereas ridge regression "
        f"belonged to it on {WORDS[ridge_abs]}"
        + (f" and was the only member on {' and '.join(PAIR[a] for a in ridge_only)}" if ridge_only else "")
        + "".join(f"; on {PAIR[a]} the set contained only {r.t[a]['mcs'][(r.t[a]['mcs'].loss == 'abs|MSE') & r.t[a]['mcs'].in_mcs90].model.iloc[0]}"
                  for a in ASSETS if sz(a, "abs|MSE") == 1 and a not in ridge_only)
        + f". Expert averaging belonged to the MSE confidence set in {avg_mcs} of the {n_cases} cases, so the advantage "
        f"of the hybrid over averaging is one of cost, not of accuracy. For the VaR forecasts the hybrid belonged to the "
        f"tick-loss confidence set in {var_mcs} of {var_n} cases ({', '.join(PAIR[a] + ' ' + str(var_hyb[a]) + '/4' for a in ASSETS)}); "
        f"a seasonally adjusted GARCH model (GARCH-S or EGARCH-S) belonged to the 1-hour VaR confidence set on "
        f"{'every market' if len(gs_var1) == n_mkt else ', '.join(PAIR[a] for a in gs_var1)}. The hybrid's tick loss was significantly lower than that of GARCH-S in {WORDS.get(var_gs, var_gs)} "
        f"of the {var_n} cases, and its VaR coverage was not rejected by the Kupiec test in {kup} of {var_n} cases "
        f"(Table {D.n_tab + 2}). Over the three pairs for which the hypotheses were registered, E1 held in {e1} of 6 "
        f"cases, E2 in {e2} of 12, E3 in {e3} of 12 and E4 in {e4} of 12.")
    keys = [("abs|MSE", "{abs} MSE"), ("rv24|MSE", "{rv} MSE"), ("rv24|QLIKE", "{rv} QLIKE"),
            ("VaR1h_1pct|tick", "VaR 1 h, 1%"), ("VaR1h_5pct|tick", "VaR 1 h, 5%"),
            ("VaR24h_1pct|tick", "VaR 24 h, 1%"), ("VaR24h_5pct|tick", "VaR 24 h, 5%")]
    D.caption("Table", "Membership of the hybrid in the 90% model confidence set (15 models): ✓/✗, MCS p-value and set "
                       "size in brackets.")
    rows = []
    for a in ASSETS:
        M_ = r.t[a]["mcs"].set_index(["loss", "model"])
        rows.append([PAIR[a]] + [f"{mk(M_.loc[(k_, 'Hybrid'), 'in_mcs90'])} {pv(M_.loc[(k_, 'Hybrid'), 'mcs_p'])} [{sz(a, k_)}]"
                                 for k_, _ in keys])
    D.table(["Pair"] + [l_ for _, l_ in keys], rows, [950] + [1250] * 7, size=16,
            note="Note: The confidence set contains the best model with probability 0.9 (range statistic, stationary "
                 "bootstrap). Models: Mamba, Transformer, hybrid, static hybrid, expert average, validation selection, "
                 "ridge, HAR, PatchTST, DLinear, NLinear, GARCH, EGARCH, GARCH-S, EGARCH-S.")
    D.caption("Table", "Value-at-Risk of the hybrid: violation rate, coverage tests and tick loss relative to GARCH-S.")
    rows = []
    for a in ASSETS:
        for k_, l_ in keys[3:]:
            q = ES[(ES.asset == a) & (ES.loss == k_)].iloc[0]
            b = r.t[a]["bt"]
            b = b[(b.case == k_.split("|")[0]) & (b.model == "Hybrid")].iloc[0]
            gsp = q.vs_GARCH_S_p_holm if q.hypothesis_asset else q.vs_GARCH_S_p
            rows.append([PAIR[a], l_, f"{100 * q.hit_rate:.2f}%", int(b.n), pv(q.p_kupiec),
                         pv(q.p_cc) if "1 h" in l_ else "–",
                         f"{pct(q.vs_GARCH_S_rel_diff_pct)} ({pv(gsp)}{'' if q.hypothesis_asset else '†'})"])
    D.table(["Pair", "Case", "Violations", "n", "p Kupiec", "p Christoffersen CC", "Tick loss vs GARCH-S"], rows,
            [950, 1400, 1100, 900, 1050, 1500, 2000], size=16,
            note="Note: 24-hour VaR backtested on non-overlapping origins (n), the tick-loss comparison uses all origins. "
                 "Last column: relative tick-loss difference of the hybrid, DM p-value Holm-adjusted over the 12 "
                 "registered cases; † USD/JPY, unadjusted.")

    # ================================================================ 5 sensitivity (lambda)
    D.h1("5. Sensitivity analysis of the sparsity penalty")
    D.keep(109)
    D.keep(110)
    D.keep(111)
    X7 = r.X7.set_index(["target", "model"])
    D.para(f"Table {D.n_tab + 1} reports the full out-of-sample MSE and the Transformer usage for λ between 0 and 0.01 on both targets "
           "(GBP/USD, exploratory seeds 0–2). The standalone experts define the two ends of the range.")
    D.caption("Table", "GBP/USD: sensitivity to the penalty λ (exploratory seeds 0–2; usage averaged over seeds and windows).")
    rows = [["Mamba", "–"] + [x for tg in TG for x in (num(X7.loc[(tg, 'Mamba'), 'MSE_all_OOS']), "0%")],
            ["Transformer", "–"] + [x for tg in TG for x in (num(X7.loc[(tg, 'Transformer'), 'MSE_all_OOS']), "100%")]]
    for m_, l_ in [("Hybrid", "0"), ("Hybrid_l0.001", "0.001"), ("Hybrid_l0.003", "0.003"), ("Hybrid_l0.01", "0.01")]:
        rows.append(["Hybrid", l_] + [x for tg in TG for x in (num(X7.loc[(tg, m_), 'MSE_all_OOS']),
                                                                 f"{100 * X7.loc[(tg, m_), 'trans_usage']:.1f}%")])
    D.table(["Model", "λ", "{abs} MSE", "{abs} Transf. usage", "{rv} MSE", "{rv} Transf. usage"], rows,
            [1700, 900, 1300, 1500, 1300, 1500])
    ua = [X7.loc[("abs", m_), "trans_usage"] for m_ in ["Hybrid", "Hybrid_l0.001", "Hybrid_l0.003", "Hybrid_l0.01"]]
    ur = [X7.loc[("rv24", m_), "trans_usage"] for m_ in ["Hybrid", "Hybrid_l0.001", "Hybrid_l0.003", "Hybrid_l0.01"]]
    mono = all(np.diff(ua) < 0) and all(np.diff(ur) < 0)
    best_abs = min(["Hybrid", "Hybrid_l0.001", "Hybrid_l0.003", "Hybrid_l0.01"], key=lambda m_: X7.loc[("abs", m_), "MSE_all_OOS"])
    D.para(
        f"Transformer usage {'decreased monotonically' if mono else 'decreased'} with λ on both targets, so the penalty "
        f"acts as an explicit cost dial. On {{abs}}, λ = {best_abs.split('_l')[-1] if '_l' in best_abs else '0'} gave the "
        f"lowest MSE of the hybrid variants ({num(X7.loc[('abs', best_abs), 'MSE_all_OOS'])}) at a usage of "
        f"{100 * X7.loc[('abs', best_abs), 'trans_usage']:.1f}%. On {{rv}}, λ = 0.01 reduced usage to "
        f"{100 * X7.loc[('rv24', 'Hybrid_l0.01'), 'trans_usage']:.1f}% at a "
        f"{100 * (X7.loc[('rv24', 'Hybrid_l0.01'), 'MSE_all_OOS'] / X7.loc[('rv24', 'Hybrid'), 'MSE_all_OOS'] - 1):.1f}% "
        f"increase in MSE relative to λ = 0, keeping the error between those of the two experts. A single architecture "
        f"thus covers the range from Mamba-like cost to Transformer-like accuracy.")

    # ================================================================ 6 implementation
    D.h1("6. Reproducibility and implementation details")
    env = r.lat.iloc[0]
    gpu = r.lat[r.lat.device == "cuda"].hardware.iloc[0] if (r.lat.device == "cuda").any() else "a GPU"
    D.para(
        "The hybrid uses a hidden dimension of 64, four attention heads, a router hidden size of 32 and dropout 0.1 over "
        "an input window of 48 hours. Features are scaled with a robust scaler and the target with a standard scaler, both "
        "fitted on the training period only, with values clipped to ±5. Training uses AdamW (learning rate 3e-4, weight "
        "decay 1e-4), batch size 256, gradient clipping at 1.0, up to 6 epochs with early stopping (patience 2), a "
        f"one-epoch expert warm-up and a Gumbel temperature annealed from 1.0 to 0.5 (Table {D.n_tab + 1}). All models, including "
        "the static hybrid and the baselines, share the input window, optimiser, learning rate, weight decay, batch size, "
        "gradient clipping and scaling. DLinear uses a moving-average kernel of 25, NLinear subtracts the last value of "
        "the window, and PatchTST uses patches of length 16 with stride 8 and one encoder layer with the same hidden "
        "dimension as the Transformer expert. The selective state-space expert is implemented as a pure-PyTorch "
        f"selective scan for hardware portability. All results reported here were computed with Python {env.python}, "
        f"PyTorch {env.torch}, NumPy {env.numpy}, pandas, SciPy and the arch package on a single {gpu} GPU. GARCH-type "
        "models were estimated with the arch package (returns multiplied by 1000 for numerical stability). All tests use "
        "a significance level of 0.05; DM tests are two-sided, non-inferiority tests one-sided. The code, including the "
        "scripts that download the HistData.com files, build the hourly series and features, run all experiments and "
        "produce every table and figure of this paper from the result files, is available at "
        "https://github.com/DariusKsWielki/mamba-transformer.")
    D.caption("Table", "Full configuration of the proposed hybrid model.")
    t = D.keep_table(10)
    D.para("", "note")

    # ================================================================ 7 limitations
    D.h1("7. Limitations")
    D.para(
        "Several limitations qualify the conclusions. First, all four series are major currency pairs from one data "
        "vendor, aggregated with the same procedure. In additional checks on other asset classes we also encountered "
        "instruments on which the Mamba and Transformer experts were equally accurate on both tasks; there, routing "
        "offers no accuracy gain, and the hybrid can be marginally less accurate than simpler combinations of the "
        "experts while retaining its lower computational cost. The results should therefore not be read as a claim "
        "that one architecture is generally better for a given task. Second, the differences between the "
        "architectures are small, typically below 1% of the MSE at the 1-hour horizon and up to a few per cent at the "
        "24-hour horizon, and of the same order as the variation across random seeds (Sections 4.6 and 4.9); three seeds "
        "per model limit the precision of the seed averages, and the ablation uses a single seed. Third, the better "
        "expert used in H2 and H3 is identified ex post; on these four pairs a fixed choice of the Transformer would "
        "have had a lower worst-case regret than the router, and validation selection has the same inference cost as "
        "the hybrid. Fourth, at the 1-hour horizon the hybrid was not in the model confidence set on any market, ridge "
        "regression was usually in the set, seasonally adjusted GARCH models were competitive for the 1-hour VaR, and "
        "the within-task routing "
        "decisions did not identify the ex-post better expert (Sections 4.7 and 4.11). Fifth, the networks are trained "
        "with a squared-error loss; under QLIKE and for the 1-hour VaR seasonally adjusted GARCH models were competitive, "
        "and the VaR forecasts use a distributional assumption common to all models. Sixth, the cost analysis is stated "
        "in floating-point operations; our selective scan is a sequential pure-PyTorch implementation, and the FLOP "
        "advantage of the Mamba expert translates into lower wall-clock time only with an optimised selective-scan "
        "kernel, so we make no claim about measured speed. Seventh, only two experts, one window length (L = 48) and "
        "one router input (the last embedded time step) were studied.")

    # ================================================================ 8 conclusions
    D.h1("8. Conclusions")
    D.para(
        "This paper studied a hard-routed hybrid that selects, for each input, either a linear-complexity selective "
        "state-space expert or a quadratic-complexity Transformer, and executes only the selected expert. The question "
        "was not whether such a model beats every alternative, but whether it can make the choice of architecture "
        "automatically when that choice matters and is not known in advance.")
    every_j1 = "every market" if j1 == n_mkt else f"{j1} markets"
    every_mcs = "every market" if mcs_rv == n_mkt else f"{mcs_rv} markets"
    D.para(
        f"On hourly data for four currency pairs the answer is a qualified yes. The better architecture depended on the "
        f"task: the Transformer was the better expert for 24-hour realised volatility on every market, while at the "
        f"1-hour horizon the experts were close. Validation-based selection chose the weaker expert in {vs_wrong} of "
        f"{vs_tot} cases. The router, trained only on the forecasting loss, allocated attention consistently across "
        f"markets ({us_abs.min():.0f}–{us_abs.max():.0f}% of inputs at the 1-hour horizon, {us_rv.min():.0f}–"
        f"{us_rv.max():.0f}% at the 24-hour horizon), and a single multi-task network reproduced this ordering on "
        f"{every_j1}. For 24-hour volatility the hybrid belonged to the model confidence set on {every_mcs} and was "
        f"far more accurate than GARCH-type models, at the cost of one expert per input. At the 1-hour horizon the "
        f"routing followed the volatility state but did not improve accuracy: the model confidence set never contained "
        f"the hybrid and usually contained ridge regression, and seasonal GARCH models were competitive for the "
        f"1-hour Value-at-Risk.")
    D.para(
        "The results suggest that conditional computation between architecturally different experts is a sound way to "
        "avoid committing to an architecture by hand, provided the claims are stated in terms of selection and cost "
        "rather than accuracy gains. Future work could give the router an explicit summary of the volatility state or "
        "of the whole context window, add further experts, train with volatility-specific losses such as QLIKE, "
        "evaluate longer contexts (L = 336–720), where the cost gap between the experts reaches a factor of four to six, "
        "apply the approach to other non-stationary domains, and replace the recurrent expert with an optimised "
        "selective-scan kernel so that the complexity advantage also becomes a wall-clock advantage.")

    # ================================================================ declarations (Springer Nature)
    D.h1("Declarations")
    D.para("§Funding.§ [To be completed by the authors.]", "plain")
    D.para("§Competing interests.§ The authors declare no competing interests. [To be confirmed by the authors.]", "plain")
    D.para("§Data availability.§ The price data are freely available from HistData.com; the scripts that download "
           "them and build the hourly series are part of the code repository.", "plain")
    D.para("§Code availability.§ https://github.com/DariusKsWielki/mamba-transformer", "plain")
    D.para("§Author contributions.§ [To be completed by the authors.]", "plain")
    D.para("§Use of AI tools.§ [To be completed by the authors in line with the journal policy.]", "plain")

    # ================================================================ references
    D.h1("References")
    old = [D.P[i] for i in range(126, 157)]
    new_refs = [
        "Andersen, T. G., & Bollerslev, T. (1997). Intraday periodicity and volatility persistence in financial markets. "
        "Journal of Empirical Finance, 4(2–3), 115–158. https://doi.org/10.1016/S0927-5398(97)00004-2",
        "Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. Journal of Econometrics, 31(3), "
        "307–327. https://doi.org/10.1016/0304-4076(86)90063-1",
        "Bollerslev, T. (1987). A conditionally heteroskedastic time series model for speculative prices and rates of "
        "return. The Review of Economics and Statistics, 69(3), 542–547. https://doi.org/10.2307/1925546",
        "Hansen, P. R., & Lunde, A. (2005). A forecast comparison of volatility models: Does anything beat a GARCH(1,1)? "
        "Journal of Applied Econometrics, 20(7), 873–889. https://doi.org/10.1002/jae.800",
        "HistData.com. (n.d.). Free forex historical data (one-minute bars). Retrieved from https://www.histdata.com/",
        "Nelson, D. B. (1991). Conditional heteroskedasticity in asset returns: A new approach. Econometrica, 59(2), "
        "347–370. https://doi.org/10.2307/2938260",
        "Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. Journal of "
        "Econometrics, 160(1), 246–256. https://doi.org/10.1016/j.jeconom.2010.03.034",
        "Poon, S.-H., & Granger, C. W. J. (2003). Forecasting volatility in financial markets: A review. Journal of "
        "Economic Literature, 41(2), 478–539. https://doi.org/10.1257/002205103765762743",
        "Caruana, R. (1997). Multitask learning. Machine Learning, 28(1), 41–75. https://doi.org/10.1023/A:1007379606734",
        "Christoffersen, P. F. (1998). Evaluating interval forecasts. International Economic Review, 39(4), 841–862. "
        "https://doi.org/10.2307/2527341",
        "Giacomini, R., & Komunjer, I. (2005). Evaluation and combination of conditional quantile forecasts. Journal of "
        "Business & Economic Statistics, 23(4), 416–431. https://doi.org/10.1198/073500105000000018",
        "Hansen, P. R., Lunde, A., & Nason, J. M. (2011). The model confidence set. Econometrica, 79(2), 453–497. "
        "https://doi.org/10.3982/ECTA5771",
        "Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. The Journal of "
        "Derivatives, 3(2), 73–84. https://doi.org/10.3905/jod.1995.407942",
        "Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. Journal of the American Statistical "
        "Association, 89(428), 1303–1313. https://doi.org/10.1080/01621459.1994.10476870",
    ]
    entries = [("".join(t.text or "" for t in p.iter(qn("w:t"))), p) for p in old] + [(s, None) for s in new_refs]
    for text, p in sorted(entries, key=lambda e: e[0].lower()):
        if p is None:
            D.para(text, "ref")
        else:
            el = copy.deepcopy(p)
            ppr = el.find(qn("w:pPr"))
            if ppr is not None:
                el.remove(ppr)
            el.insert(0, parse_xml(f'<w:pPr {W_NS}>{PPR["ref"]}</w:pPr>'))
            D._add(el)
    D.save(out)
    return D, abstract, nw


def check_citations(path):
    """Every (Author, year) cited in the text must be in the reference list and vice versa."""
    d = docx.Document(path)
    paras = [p.text for p in d.paragraphs]
    k = paras.index("References")
    text, refs = " ".join(paras[:k]), paras[k + 1:]
    keys = [(re.match(r"([^,(]+)", r_).group(1).strip(), re.search(r"\((\d{4}|n\.d\.)\)", r_).group(1)) for r_ in refs if r_.strip()]
    missing = [f"{a} {y}" for a, y in keys if not (a.split()[0].rstrip(",.") in text and y in text)]
    return keys, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", default=str(ROOT.parent / "paper" / "Mamba_Transformer_Router_final_v3.docx"))
    ap.add_argument("--out", default=str(ROOT.parent / "paper" / "Mamba_Transformer_Router_v5.docx"))
    a = ap.parse_args()
    D, abstract, nw = build(a.v3, a.out)
    keys, missing = check_citations(a.out)
    print(f"saved {a.out} | abstract {nw} words | {D.n_tab} tables, {D.n_fig} figures | {len(keys)} references")
    if missing:
        print("references possibly not cited:", missing)


if __name__ == "__main__":
    main()
