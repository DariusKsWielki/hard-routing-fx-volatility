"""Builds manuscript version 6 (.docx) and its supplementary material.

Version 6 re-centres the paper on the 24-hour realised-volatility target, where the results are
strongest; the next-hour absolute return is kept as a contrast task (it is needed for the claim
that the router adapts its choice to the task). No result is dropped: every table of version 5
(both targets, all pre-specified tests) is reproduced in the supplementary file, renumbered S1-S15.

Every number is read from the result CSV files (through the loaders of build_paper_v5.py); nothing
is typed in by hand.

    python paper/build_paper_v6.py
Writes ../paper/Mamba_Transformer_Router_v6.docx and ../paper/Mamba_Transformer_Router_v6_Supplement.docx.
"""
import argparse
import copy
import unicodedata
import re
import sys
import tempfile
from pathlib import Path

import docx
from docx.oxml.ns import qn
from docx.shared import Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_paper_v5 as V                      # noqa: E402
from build_paper_v5 import (R, Doc, ASSETS, PAIR, RES, ROOT, WORDS, C, pct, num, pv, lh, peq,  # noqa: E402
                            replace_text, check_citations)

# v5 table number -> supplementary table number (v5 Tables 3-17 become S1-S15)
SUP = {k: k - 2 for k in range(3, 18)}
S_GBP, S_GBP_H, S_HYP, S_COMB, S_REGRET, S_GARCH, S_LOSS, S_SEEDS, S_DRIVERS, S_WIN, S_REG, S_ABL, S_JOINT, S_MCS, S_VAR = \
    [f"Table S{SUP[k]}" for k in range(3, 18)]


# references added in v6; metadata checked against Crossref (DOI records) on 2026-11-28
NEW_REFS = [
    "Andersen, T. G., Bollerslev, T., Diebold, F. X., & Labys, P. (2003). Modeling and forecasting realized volatility. "
    "Econometrica, 71(2), 579–625. https://doi.org/10.1111/1468-0262.00418",
    "Barndorff-Nielsen, O. E., & Shephard, N. (2002). Econometric analysis of realized volatility and its use in "
    "estimating stochastic volatility models. Journal of the Royal Statistical Society Series B: Statistical "
    "Methodology, 64(2), 253–280. https://doi.org/10.1111/1467-9868.00336",
    "Bates, J. M., & Granger, C. W. J. (1969). The combination of forecasts. Journal of the Operational Research "
    "Society, 20(4), 451–468. https://doi.org/10.1057/jors.1969.103",
    "Bollerslev, T., Patton, A. J., & Quaedvlieg, R. (2016). Exploiting the errors: A simple approach for improved "
    "volatility forecasting. Journal of Econometrics, 192(1), 1–18. https://doi.org/10.1016/j.jeconom.2015.10.007",
    "Hansen, P. R., Huang, Z., & Shek, H. H. (2012). Realized GARCH: A joint model for returns and realized measures "
    "of volatility. Journal of Applied Econometrics, 27(6), 877–906. https://doi.org/10.1002/jae.1234",
    "Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). Adaptive mixtures of local experts. Neural "
    "Computation, 3(1), 79–87. https://doi.org/10.1162/neco.1991.3.1.79",
    "Jordan, M. I., & Jacobs, R. A. (1994). Hierarchical mixtures of experts and the EM algorithm. Neural Computation, "
    "6(2), 181–214. https://doi.org/10.1162/neco.1994.6.2.181",
    "Mincer, J. A., & Zarnowitz, V. (1969). The evaluation of economic forecasts. In J. A. Mincer (Ed.), Economic "
    "forecasts and expectations: Analyses of forecasting behavior and performance (pp. 3–46). National Bureau of "
    "Economic Research.",
    "Timmermann, A. (2006). Forecast combinations. In G. Elliott, C. W. J. Granger, & A. Timmermann (Eds.), Handbook "
    "of economic forecasting (Vol. 1, pp. 135–196). Elsevier. https://doi.org/10.1016/S1574-0706(05)01004-9",
    "Wang, X., Hyndman, R. J., Li, F., & Kang, Y. (2023). Forecast combinations: An over 50-year review. International "
    "Journal of Forecasting, 39(4), 1518–1547. https://doi.org/10.1016/j.ijforecast.2022.11.005",
    "Bucci, A. (2020). Realized volatility forecasting with neural networks. Journal of Financial Econometrics, "
    "18(3), 502–531. https://doi.org/10.1093/jjfinec/nbaa008",
    "Christensen, K., Siggaard, M., & Veliyev, B. (2023). A machine learning approach to volatility forecasting. "
    "Journal of Financial Econometrics, 21(5), 1680–1727. https://doi.org/10.1093/jjfinec/nbac020",
    "Zhang, C., Zhang, Y., Cucuringu, M., & Qian, Z. (2024). Volatility forecasting with machine learning and "
    "intraday commonality. Journal of Financial Econometrics, 22(2), 492–530. https://doi.org/10.1093/jjfinec/nbad005",
    "Zhu, H., Bai, L., He, L., & Liu, Z. (2023). Forecasting realized volatility with machine learning: Panel data "
    "perspective. Journal of Empirical Finance, 73, 251–271. https://doi.org/10.1016/j.jempfin.2023.07.003",
    "Branco, R. R., Rubesam, A., & Zevallos, M. (2024). Forecasting realized volatility: Does anything beat linear "
    "models? Journal of Empirical Finance, 78, 101524. https://doi.org/10.1016/j.jempfin.2024.101524",
    "Kim, H. Y., & Won, C. H. (2018). Forecasting the volatility of stock price index: A hybrid model integrating LSTM "
    "with multiple GARCH-type models. Expert Systems with Applications, 103, 25–37. "
    "https://doi.org/10.1016/j.eswa.2018.03.002",
    "Liu, G., Zhuang, Z., & Wang, M. (2024). Forecasting the high-frequency volatility based on the LSTM-HIT model. "
    "Journal of Forecasting, 43(5), 1356–1373. https://doi.org/10.1002/for.3078",
    "Pallotta, A., & Ciciretti, V. (2024). Should you use GARCH models for forecasting volatility? A comparison to GRU "
    "neural networks. Studies in Nonlinear Dynamics & Econometrics, 28(5), 725–738. "
    "https://doi.org/10.1515/snde-2022-0025",
    "Moreno-Pino, F., & Zohren, S. (2024). DeepVol: Volatility forecasting from high-frequency data with dilated "
    "causal convolutions. Quantitative Finance, 24(8), 1105–1127. https://doi.org/10.1080/14697688.2024.2387222",
    "Souto, H. G., & Moradi, A. (2024). Introducing NBEATSx to realized volatility forecasting. Expert Systems with "
    "Applications, 242, 122802. https://doi.org/10.1016/j.eswa.2023.122802",
    "Fan, S., Wang, H., & Zhang, F. (2026). FSMamba: A dual-expert architecture with fast global attention and "
    "local-enhanced state-space mamba for time series forecasting. Knowledge-Based Systems, 335, 115233. "
    "https://doi.org/10.1016/j.knosys.2025.115233",
    "Yemets, K., Lukashchuk, M., & Izonin, I. (2027). GateTS: Versatile and efficient forecasting via "
    "attention-inspired routed mixture-of-experts. Neurocomputing, 707, 135112. "
    "https://doi.org/10.1016/j.neucom.2026.135112",
    "Qin, Z., Wei, B., Luo, Q., Wu, D., Qin, W., Yu, X., & Lin, Z. (2026). Modeling carbon price dynamics driven by "
    "external factors: A hybrid framework combining Mamba state-space model and transformer. Engineering Applications "
    "of Artificial Intelligence, 167, 113725. https://doi.org/10.1016/j.engappai.2026.113725",
]


class Doc6(Doc):
    """Doc with an optional prefix for table and figure numbers (S for the supplement)."""

    def __init__(self, v3, prefix=""):
        super().__init__(v3)
        self.prefix = prefix

    def caption(self, kind, text):
        if kind == "Table":
            self.n_tab += 1
            n = self.n_tab
        else:
            self.n_fig += 1
            n = self.n_fig
        self.para(f"§{'Fig.' if kind == 'Fig' else kind} {self.prefix}{n}.§ {text}", "caption")
        return n


def strip_unused_images(path):
    """After saving: drop image relationships (and so the media files) that the document never references, and
    compose combining accents in equations (y + U+0302 -> precomposed y with circumflex)."""
    d = docx.Document(path)
    used = set()
    for el in d.element.iter():
        for k, v in el.attrib.items():
            if k.startswith("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"):
                used.add(v)
    for rid, rel in list(d.part.rels.items()):
        if "image" in rel.reltype and rid not in used:
            d.part.drop_rel(rid)
    for t in d.element.body.iter(qn("m:t")):
        if t.text:
            t.text = unicodedata.normalize("NFC", t.text)
    d.save(path)


def ptxt(el):
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


# ----------------------------------------------------------------------------- supplement
def build_supplement(v3, v5_docx, out):
    """All tables 3-17 of version 5, copied unchanged (same builder, same CSVs) and renumbered."""
    SD = Doc6(v3, prefix="S")
    SD.para("§Supplementary material§", "center", size=28)
    SD.para(TITLE, "center")
    SD.para("This file reports every pre-specified test for both targets (the 24-hour realised volatility, {rv}, and "
            "the next-hour absolute return, {abs}) on all four currency pairs, together with the additional analyses "
            "referred to in the main text. The tables are produced by the same code and from the same result files as "
            "the main text (https://github.com/DariusKsWielki/hard-routing-fx-volatility). Unless stated otherwise, neural "
            "forecasts are averaged over the confirmatory seeds 3–5, p-values are Holm-adjusted within the family given "
            "in each note, and relative differences are MSE(A)/MSE(B) − 1 (negative: A more accurate).", "plain")
    src = docx.Document(v5_docx).element.body
    els = list(src.iterchildren())
    i = 0
    ref = re.compile(r"Table (\d+)")
    while i < len(els):
        el = els[i]
        m = re.match(r"Table (\d+)\. ", ptxt(el)) if el.tag == qn("w:p") else None
        if m and int(m.group(1)) in SUP and i + 2 < len(els) and els[i + 1].tag == qn("w:tbl"):
            block = [copy.deepcopy(els[i]), copy.deepcopy(els[i + 1]), copy.deepcopy(els[i + 2])]
            for b in (block[0], block[2]):
                for k in sorted({int(x) for x in ref.findall(ptxt(b))}, reverse=True):
                    if k in SUP:
                        while f"Table {k}" in ptxt(b) and not re.search(rf"Table {k}\d", ptxt(b)):
                            replace_text(b, f"Table {k}", f"Table S{SUP[k]}")
            for b in block:
                SD._add(b)
            SD.n_tab += 1
            i += 3
            continue
        i += 1
    assert SD.n_tab == len(SUP), f"supplement has {SD.n_tab} tables"
    for el in SD.body.iter(qn("w:p")):              # wording: analysis plans were not publicly registered
        if "12 registered cases" in ptxt(el):
            replace_text(el, "12 registered cases", "12 pre-specified cases")
    # note on the aggregation of Table S9 (router usage pooled over all test hours)
    for el in SD.body.iter(qn("w:p")):
        if ptxt(el).startswith("Table S9."):
            nxt = el.getnext().getnext()
            assert ptxt(nxt).startswith("Note"), ptxt(nxt)[:40]
            ts = list(nxt.iter(qn("w:t")))
            ts[-1].text = (ts[-1].text or "") + (" Shares here pool all test hours (windows weighted by their length); "
                                                 "Tables 4 and 10 of the main text average the per-window, per-seed "
                                                 "shares, which gives slightly different values.")
            break
    MZs = V.pd.read_csv(C.OUT / "mz_regressions.csv")
    SD.caption("Table", "24-hour target: Mincer–Zarnowitz regressions of the unclipped standardised target on each forecast "
                        "(y = a + b·f).")
    mzlab = {"Hybrid": "Hybrid", "Transformer": "Transformer", "Mamba": "Mamba", "HAR": "HAR", "GARCH_S": "GARCH-S"}
    rows = []
    for a in ASSETS:
        for m_, l_ in mzlab.items():
            q = MZs[(MZs.asset == a) & (MZs.model == m_)].iloc[0]
            rows.append([PAIR[a] if m_ == "Hybrid" else "", l_, f"{num(q.a, 3)} ({q.se_a:.3f})", f"{num(q.b, 3)} ({q.se_b:.3f})",
                         f"{q.R2:.3f}", num(q.mean_error, 3), pv(q.p_wald)])
    SD.table(["Pair", "Forecast", "a (s.e.)", "b (s.e.)", "R²", "Mean error", "p (a = 0, b = 1)"], rows,
             [1000, 1300, 1500, 1500, 900, 1200, 1500], size=16,
             note="Note: Seed-averaged forecasts over the three walk-forward windows; Newey–West standard errors with 48 "
                  "lags; Wald test of the joint hypothesis a = 0, b = 1. Mean error: average of target minus forecast, in "
                  "standard deviations of the training target.")
    SD.caption("Table", "24-hour target: learned routing versus random routing with the same Transformer share "
                        "(confirmatory seeds 3–5).")
    rows = []
    for a in ASSETS:
        q = V.pd.read_csv(ROOT / C.asset_paths(a)[1] / "extended" / "D_random_router.csv").set_index("target").loc["rv24"]
        rows.append([PAIR[a], num(q.MSE_hybrid), num(q.MSE_random_mean), f"{num(q.MSE_random_q05)}–{num(q.MSE_random_q95)}",
                     pct(100 * (q.MSE_hybrid / q.MSE_random_mean - 1)), _p3(q.p_perm),
                     pct(100 * (q.MSE_anti_router / q.MSE_hybrid - 1))])
    SD.table(["Pair", "MSE hybrid", "MSE random (mean)", "Random 5–95%", "Hybrid vs random", "p (permutation)",
              "Anti-router vs hybrid"], rows, [1000, 1200, 1400, 1700, 1300, 1300, 1500], size=16,
             note=f"Note: Random routing sends each input to the Transformer branch of the trained hybrid with a "
                  f"probability equal to the share chosen by its router, and otherwise to its Mamba branch (separately "
                  f"for each seed; {C.N_RANDOM_DRAWS} random assignments). p = (k + 1)/({C.N_RANDOM_DRAWS} + 1), k being "
                  f"the number of random assignments with an MSE not above that of the learned router. Anti-router: every "
                  f"routing decision reversed.")
    SD.figure(RES / "figures_v2" / "FigB_cross_market.png",
              "Relative MSE differences behind H1–H3 and against the static hybrid on the four markets (both targets).",
              note="Note: Negative values mean that the first model of the pair is more accurate.")
    SD.figure(RES / "figures_v2" / "FigE_regimes.png",
              "GBP/USD: relative MSE difference between Mamba and the Transformer in pre-defined regimes (negative: Mamba "
              "more accurate).",
              note="Note: Hatched dark bars mark effects that are significant after Holm correction and have the same sign "
                   "in all windows.")
    SD.save(out)
    strip_unused_images(out)
    return SD


# ----------------------------------------------------------------------------- editorial polish
POLISH = [   # (old, new): phrases of paragraphs kept from earlier versions; each must occur
    ("dynamics. (Zeng et al., 2023).", "dynamics (Zeng et al., 2023)."),
    ("As demonstrated by (Jelassi et al. 2024), SSMs", "As demonstrated by Jelassi et al. (2024), SSMs"),
    ("but also potentially worse at predicting quality due to overfitting",
     "but may also be less accurate because of overfitting"),
    ("These mechanisms allow the model to recognize when a current market anomaly mirrors a specific historical event, "
     "enabling it to predict similar outcomes based on past precedents. ", ""),
    ("Intuitively, the Query represents the current token looking for context, the Key represents all tokens being "
     "scanned, and the Value holds the information to be extracted once a match is found. ", ""),
    ("Furthermore, due to their immense parameter capacity, Transformers are prone to overfitting in stable "
     "environments, often memorizing stochastic noise rather than generalizing the true, underlying market dynamics",
     "Transformers can also overfit noisy series"),
    ("Mamba's recurrent nature implicitly filters out stochastic noise, preventing the discovery of spurious "
     "correlations", "Mamba's recurrent nature may filter out stochastic noise and reduce the risk of spurious "
     "correlations"),
    ("The individual ingredients used here - state-space models, self-attention, MoE gating, and the Gumbel-Softmax "
     "trick are established. The contribution lies in how they are combined.",
     "The individual ingredients used here (state-space models, self-attention, mixture-of-experts gating and the "
     "Gumbel-Softmax trick) are established; the contribution lies in how they are combined. Gating networks that "
     "assign inputs to experts go back to the adaptive mixtures of local experts of Jacobs et al. (1991) and Jordan "
     "and Jacobs (1994), and the two ways of avoiding the choice of a single model, combining forecasts and selecting "
     "among them, have a long history in forecasting (Bates & Granger, 1969; Timmermann, 2006; Wang et al., 2023)."),
    ("2. Methodology: Dynamic Hybrid Architecture via Gating Mechanism",
     "2. Methodology: dynamic hybrid architecture with a gating mechanism"),
    ("2.3. Computational Complexity Analysis", "2.3. Computational complexity analysis"),
    ("and Section 4.2 tests whether the decisions it makes carry information beyond their frequency.",
     "and Section 4.2 compares its decisions with random routing at the same frequency."),
    ("avoiding its shortcomings", "avoiding their shortcomings"),
    ("logits l = MLP(x).", "logits l = MLP(h_L) from the embedding of the last time step."),
    ("is the temperature parameter.", "is the temperature parameter; K = 2 is the number of experts."),
    ("preceding 8 years, every 2nd window", "preceding 8 years; training windows with a stride of 2 hours"),
    ("(clip +/-5)", "(clipped at ±5)"),
    ("2.4. Relationship to Existing MoE and Hybrid Approaches",
     "2.4. Relationship to existing mixture-of-experts and hybrid approaches"),
]
BRIT = {"specialized": "specialised", "recognize": "recognise", "optimize": "optimise", "minimizing": "minimising",
        "maximize": "maximise", "utilize": "utilise", "unnormalized": "unnormalised", "regularization": "regularisation",
        "realizes": "realises", "penalizes": "penalises", "minimizes": "minimises", "minimized": "minimised",
        "memorizing": "memorising", "generalizing": "generalising", "characterized": "characterised",
        "Reparameterization": "Reparameterisation", "Recognizing": "Recognising"}


NOTATION = [("O(N²)", "O(L²)"), ("O(N)", "O(L)")]      # sequence length is L; N is the SSM state size
REF_DOI = {
    "Andersen, T. G., & Bollerslev, T. (1998)": "https://doi.org/10.2307/2527343",
    "Corsi, F. (2009)": "https://doi.org/10.1093/jjfinec/nbp001",
    "Diebold, F. X., & Mariano, R. S. (1995)": "https://doi.org/10.1080/07350015.1995.10524599",
    "Harvey, D., Leybourne, S., & Newbold, P. (1997)": "https://doi.org/10.1016/S0169-2070(96)00719-4",
    "Newey, W. K., & West, K. D. (1987)": "https://doi.org/10.2307/1913610",
    "Tay, Y., Dehghani, M., Bahri, D., & Metzler, D. (2022)": "https://doi.org/10.1145/3530811",
}


def polish(D):
    """Editorial consistency of the main text before the references: phrases in POLISH, British spelling, 'Fig.'."""
    paras = []
    for p_ in D.body.iter(qn("w:p")):
        if ptxt(p_).strip() == "References":
            break
        paras.append(p_)
    for old, new in POLISH:
        hits = [p_ for p_ in paras if old in ptxt(p_)]
        assert hits, f"polish phrase not found: {old[:60]!r}"
        for p_ in hits:
            replace_text(p_, old, new)
    pat = re.compile(r"\b(" + "|".join(BRIT) + r")\b")
    for p_ in paras:
        for t in p_.iter(qn("w:t")):
            if t.text:
                t.text = pat.sub(lambda m_: BRIT[m_.group(1)], t.text)
                t.text = re.sub(r"\bFig (\d)", r"Fig. \1", t.text)
                for a_, b_ in NOTATION:
                    t.text = t.text.replace(a_, b_)
    for t in D.body.iter(qn("m:t")):                 # combining accents (y + U+0302) -> precomposed (ŷ)
        if t.text:
            t.text = unicodedata.normalize("NFC", t.text)
    refs, seen = [], False
    for p_ in D.body.iter(qn("w:p")):
        if ptxt(p_).strip() == "References":
            seen = True
            continue
        if seen:
            refs.append(p_)
    for key, doi in REF_DOI.items():
        hit = [p_ for p_ in refs if ptxt(p_).startswith(key)]
        assert len(hit) == 1, key
        if "doi.org" not in ptxt(hit[0]):
            ts = list(hit[0].iter(qn("w:t")))
            ts[-1].text = ts[-1].text.rstrip() + " " + doi


def _p3(p):
    """three decimals, or four when three would print 0.050 (the side of 0.05 must be visible)"""
    return f"{p:.4f}" if f"{p:.3f}" == "0.050" else f"{p:.3f}"


def pv(p):
    if V.pd.isna(p):
        return "–"
    return "< 0.001" if p < 0.001 else _p3(p)


def peq(p):
    return "p < 0.001" if p < 0.001 else f"p = {_p3(p)}"


V.pv, V.peq = pv, peq                       # the supplement tables built with build_paper_v5 use the same rule

ABBR = {"Hyb": "hybrid", "T": "Transformer", "M": "Mamba", "Stat": "static hybrid", "Avg": "expert average",
        "VS": "validation selection", "PTST": "PatchTST", "DLin": "DLinear", "NLin": "NLinear", "G": "GARCH",
        "EG": "EGARCH", "G-S": "GARCH-S", "EG-S": "EGARCH-S"}


def legend(codes):
    """abbreviations that actually occur in a table, in ABBR order"""
    used = set(codes)
    return ", ".join(f"{k}: {v}" for k, v in ABBR.items() if k in used)


POLISH2 = [   # author edits of paragraphs kept from earlier versions (applied to the polished text)
    ("between distant time steps, particularly in the presence of anomalies or sudden structural breaks (Jelassi",
     "between distant time steps (Jelassi"),
    ("A notable model architecture is the Mambaformer (Xu et al., 2024), which integrates Mamba blocks to capture long "
     "range dependencies with Transformer layers to capture short range patterns.",
     "For time series, Xu et al. (2025) adapt the Mambaformer, which stacks Mamba and attention layers, and propose the "
     "State Space Transformer (SST), which combines a Mamba expert for long-range patterns with a local-window "
     "Transformer expert for short-range variations."),
    ("While these interleaved architectures outperform standalone baselines, they rely on a static integration "
     "strategy. The computationally expensive attention mechanism is applied uniformly to every input sequence.",
     "While these hybrid architectures outperform standalone baselines, they apply both components to every input, so "
     "the computationally expensive attention mechanism is executed for every input sequence."),
    ("capture long range dependencies in parallel", "capture long-range dependencies in parallel"),
    ("For an input sequence X", "Consider an input sequence X"),
    ("is a Key Dimension, which represents the dimensionality of the keys and queries. The index k refers specifically "
     "to the Key vectors, indicating that the scaling factor is derived from the size of the matching space. Scaling "
     "Factor", "is the key dimension, the dimensionality of the keys and queries. The scaling factor"),
    ("forming Induction Heads (Olsson et al., 2022) specialised attention head patterns",
     "forming induction heads (Olsson et al., 2022), specialised attention-head patterns"),
    ("In this continuous time formulation", "In this continuous-time formulation"),
    ("By using a parallel scan algorithm during training and a recurrent inference algorithm during testing, Mamba "
     "achieves linear complexity O(L).",
     "Mamba discretises this system with a step size Δ and makes Δ, B and C functions of the current input, so that "
     "the model decides at each step what to keep in its state; this is the selective mechanism. With a hardware-aware "
     "parallel scan in training and recurrent computation at inference, Mamba achieves linear complexity O(L) "
     "(Gu & Dao, 2023)."),
    ("with a fixed size latent state", "with a fixed-size latent state"),
    ("the selective scan is written in plain PyTorch, so the model runs on any hardware without custom CUDA kernels.",
     "the selective scan is written in plain PyTorch as a sequential scan, which keeps the O(L) complexity and runs on "
     "any hardware without custom CUDA kernels, but does not reach the speed of the optimised kernel."),
    ("contain both short lived local fluctuations", "contain both short-lived local fluctuations"),
    ("In short horizon forecasting", "In short-horizon forecasting"),
    ("complex attention based models", "complex attention-based models"),
    ("act as a high cost specialist", "act as a high-cost specialist"),
    ("The key component of architecture is", "The key component of the architecture is"),
    ("is a nonlinear Multi-Layer Perceptron.", "is a nonlinear multi-layer perceptron."),
    ("Instead of applying a standard Softmax, the work introduces stochasticity",
     "Instead of applying a standard Softmax, we introduce stochasticity"),
    ("learn task conditioned routing", "learn task-conditioned routing"),
    ("Task aware routing therefore emerges from standard gradient based optimisation of the joint objective, without a "
     "hand designed rule", "Task-aware routing therefore emerges from standard gradient-based optimisation of the joint "
     "objective, without a hand-designed rule"),
    ("homogeneous feed forward experts", "homogeneous feed-forward experts"),
    ("Static Mamba attention hybrids (Lieber et al., 2024; Xu et al., 2024) and related time series models",
     "Static Mamba–attention hybrids (Lieber et al., 2024; Xu et al., 2025) and related time-series models"),
    ("employ a fixed computational path applied uniformly to every input. In contrast, the present architecture "
     "performs input conditioned selection",
     "employ a fixed computational path applied uniformly to every input. The closest time-series design, SST (Xu et "
     "al., 2025), also pairs a Mamba expert with a Transformer expert, but both experts are applied to every input and "
     "their outputs are combined, so its cost is that of both experts. In contrast, the present architecture performs "
     "input-conditioned selection"),
    ("Validation based model selection", "Validation-based model selection"),
    ("The hard routed hybrid combines", "The hard-routed hybrid combines"),
    ("(identically zero in the HistData files and therefore uninformative; it was kept so that the pre-specified "
     "feature set stayed unchanged)", "(identically zero in the HistData files, so this input is constant and carries "
     "no information; it was retained to keep the pre-specified feature set unchanged)"),
    ("the trailing 24 hour and 120 hour realised volatility", "the trailing 24-hour and 120-hour realised volatility"),
    ("so that all inputs are stationary.", "so that the inputs do not depend on the price level."),
    ("rewards tracking of local, short lived dynamics", "rewards tracking of local, short-lived dynamics"),
]
REF_FIX = [   # reference entries (checked: JMLR 23(120); COLM 2024; Crossref 10.1145/3746252.3761394)
    ("The Journal of Machine Learning Research, 23(1), 5232–5270.", "Journal of Machine Learning Research, 23(120), 1–39."),
    ("Selective State Spaces. arXiv preprint arXiv:2312.00752.",
     "Selective State Spaces. In Conference on Language Modeling (COLM 2024). arXiv:2312.00752."),
]
XU_OLD = "Xu, X., Liang, Y., Huang, B., Lan, Z., & Shu, K. (2024). Integrating Mamba and Transformer"
XU_NEW = ("Xu, X., Chen, C., Liang, Y., Huang, B., Bai, G., Zhao, L., & Shu, K. (2025). SST: Multi-scale hybrid "
          "Mamba-Transformer experts for time series forecasting. In Proceedings of the 34th ACM International "
          "Conference on Information and Knowledge Management (CIKM '25) (pp. 3655–3665). ACM. "
          "https://doi.org/10.1145/3746252.3761394")


def polish2(D):
    """author edits: phrases (POLISH2), one paragraph moved to the end of Section 2.2, reference fixes"""
    paras = list(D.body.iter(qn("w:p")))
    i_ref = next(i for i, p_ in enumerate(paras) if ptxt(p_).strip() == "References")
    body, refs = paras[:i_ref], paras[i_ref + 1:]
    for old, new in POLISH2:
        hits = [p_ for p_ in body if old in ptxt(p_)]
        assert len(hits) == 1, (len(hits), old[:60])
        replace_text(hits[0], old, new)
    mv = [p_ for p_ in body if ptxt(p_).startswith("The reason the router should learn")]
    anchor = [p_ for p_ in body if ptxt(p_).startswith("In the presented methodology, the critical property is that "
                                                         "routing is hard at inference")]
    assert len(mv) == 1 and len(anchor) == 1
    anchor[0].addnext(mv[0])                     # lxml moves the element
    for old, new in REF_FIX:
        hits = [p_ for p_ in refs if old in ptxt(p_)]
        assert len(hits) == 1, old
        replace_text(hits[0], old, new)
    hit = [p_ for p_ in refs if ptxt(p_).startswith(XU_OLD)]
    assert len(hit) == 1
    ts = list(hit[0].iter(qn("w:t")))
    ts[0].text = XU_NEW
    for t in ts[1:]:
        t.text = ""


# ----------------------------------------------------------------------------- main text
def build(v3, out):
    r = R()
    D = Doc6(v3)
    S = r.S
    TG = C.TARGETS
    n_mkt = len(ASSETS)
    rv = S[S.target == "rv24"].set_index("asset")
    ab = S[S.target == "abs"].set_index("asset")
    mk = lambda ok: "✓" if ok else "✗"
    def rng(xs, d=0):
        lo, hi = f"{min(xs):.{d}f}", f"{max(xs):.{d}f}"
        return lo if lo == hi else f"{lo}–{hi}"

    # ---- facts for the 24-hour target
    A = {a: r.t[a]["A"].set_index(["target", "model"]) for a in ASSETS}
    vs = {}                                         # per market: list of (choice, better on that window)
    for a in ASSETS:
        J = r.t[a]["J"]
        vs[a] = []
        for _, q in J[J.target == "rv24"].sort_values("window").iterrows():
            m_, t_ = A[a].loc[("rv24", "Mamba"), f"MSE_w{q.window}"], A[a].loc[("rv24", "Transformer"), f"MSE_w{q.window}"]
            vs[a].append((q.ValSelect_choice, "Mamba" if m_ <= t_ else "Transformer"))
    n_win = sum(len(v) for v in vs.values())
    vs_mamba = sum(c == "Mamba" for v in vs.values() for c, _ in v)
    vs_wrong = sum(c != b for v in vs.values() for c, b in v)
    t_better_win = sum(b == "Transformer" for v in vs.values() for _, b in v)
    h1rv = int(rv.H1_supported.sum())
    t_all = bool((rv.better_expert == "Transformer").all())
    us_rv = [100 * rv.loc[a, "trans_usage_hybrid"] for a in ASSETS]
    us_ab = [100 * ab.loc[a, "trans_usage_hybrid"] for a in ASSETS]
    h2rv, h205rv, h3rv = int(rv.H2_2pct_supported.sum()), int(rv.H2_0_5pct_supported.sum()), int(rv.H3_supported.sum())
    hb = lambda a, m_: r.b(a, "rv24", "Hybrid", m_)
    vs_m = lambda m_: [-hb(a, m_).rel_diff_pct for a in ASSETS]
    sig_better = lambda m_: [a for a in ASSETS if hb(a, m_).p_holm < 0.05 and hb(a, m_).rel_diff_pct < 0]
    sig_rng = lambda m_, d=0: rng([-hb(a, m_).rel_diff_pct for a in sig_better(m_)], d)
    har_s, pt_s = sig_better("HAR"), sig_better("PatchTST")
    cnt = lambda xs: "all four" if len(xs) == n_mkt else WORDS[len(xs)]
    gs = [-rv.loc[a, "vs_GARCH_S_rel_diff_pct"] for a in ASSETS]
    egs = [-rv.loc[a, "vs_EGARCH_S_rel_diff_pct"] for a in ASSETS]
    f48 = r.fba[r.fba.N == 48]
    fr = f48[f48.target == "rv24"]
    fa = f48[f48.target == "abs"]
    sav_avg, sav_st = fr.saving_vs_AvgMT_pct.tolist(), fr.saving_vs_StaticHybrid_pct.tolist()
    ES = r.ES
    inm = lambda a, key, m_: bool(r.t[a]["mcs"].set_index(["loss", "model"]).loc[(key, m_), "in_mcs90"])
    sz = lambda a, key: int(r.t[a]["mcs"][r.t[a]["mcs"].loss == key].in_mcs90.sum())
    members = lambda a, key: list(r.t[a]["mcs"][(r.t[a]["mcs"].loss == key) & r.t[a]["mcs"].in_mcs90].model)
    mcs_rv = sum(inm(a, "rv24|MSE", "Hybrid") for a in ASSETS)
    mcs_ql = sum(inm(a, "rv24|QLIKE", "Hybrid") for a in ASSETS)
    mcs_abs = sum(inm(a, "abs|MSE", "Hybrid") for a in ASSETS)
    allmods = sorted(set(r.t[ASSETS[0]]["mcs"].model))
    in_all_rv = [m_ for m_ in allmods if all(inm(a, "rv24|MSE", m_) for a in ASSETS)]
    LAB = {"Hybrid": "hybrid", "AvgMT": "expert averaging", "StaticHybrid": "static hybrid", "ValSelect":
           "validation selection", "Transformer": "Transformer", "Mamba": "Mamba", "Ridge": "ridge", "HAR": "HAR",
           "PatchTST": "PatchTST", "DLinear": "DLinear", "NLinear": "NLinear", "GARCH": "GARCH", "EGARCH": "EGARCH",
           "GARCH_S": "GARCH-S", "EGARCH_S": "EGARCH-S"}
    SHORT = {"Hybrid": "Hyb", "AvgMT": "Avg", "StaticHybrid": "Stat", "ValSelect": "VS", "Transformer": "T",
             "Mamba": "M", "Ridge": "Ridge", "HAR": "HAR", "PatchTST": "PTST", "DLinear": "DLin", "NLinear": "NLin",
             "GARCH": "G", "EGARCH": "EG", "GARCH_S": "G-S", "EGARCH_S": "EG-S"}
    var_keys = ["VaR24h_1pct|tick", "VaR24h_5pct|tick"]
    var24 = ES[ES.loss.isin(var_keys)]
    var_mcs, var_n = int(var24.Hybrid_in_mcs90.sum()), len(var24)
    kup24 = int((var24.p_kupiec >= 0.05).sum())
    Dd = {a: r.t[a]["D"].set_index("target") for a in ASSETS}
    anti = [100 * (Dd[a].loc["rv24", "MSE_anti_router"] / Dd[a].loc["rv24", "MSE_hybrid"] - 1) for a in ASSETS]
    JS = r.JS
    jm = JS.drop_duplicates("asset").set_index("asset")
    j1 = int(jm.J1.sum())
    gb = "GBPUSD"
    ql_gs_a = sum(r.m(a, "rv24", "QLIKE", "Hybrid", "GARCH_S").rel_diff_pct > 0 for a in ASSETS)
    def plist(xs):
        xs = [PAIR[a] for a in xs]
        return "none" if not xs else xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]

    RG = S.groupby("asset")[["regret_Hybrid_pct", "regret_ValSelect_pct", "regret_AvgMT_pct"]].max()
    ZR = V.pd.read_csv(C.OUT / "zero_returns.csv").set_index("asset")   # make_zero_returns.py
    assert (ZR.eps == 1e-6).all()
    RU = V.pd.read_csv(C.OUT / "robust_unclipped.csv")        # run_robust_eval.py
    HM = V.pd.read_csv(C.OUT / "har_monthly.csv")
    MZ = V.pd.read_csv(C.OUT / "mz_regressions.csv").set_index(["asset", "model"])
    hmq = lambda a, c: HM[(HM.asset == a) & (HM.comparison == c)].iloc[0]
    harm_better = [a for a in ASSETS if hmq(a, "Hybrid vs HAR_M").p < 0.05 and hmq(a, "Hybrid vs HAR_M").rel_pct < 0]
    harm_worse = [a for a in ASSETS if hmq(a, "Hybrid vs HAR_M").p < 0.05 and hmq(a, "Hybrid vs HAR_M").rel_pct > 0]
    har_m_tag = " (also with a monthly component)" if set(harm_better) == set(har_s) else ""
    LS = V.pd.read_csv(C.OUT / "lambda_summary.csv")          # pre-registered penalty experiment (Section 5)
    assert set(LS.asset) == set(ASSETS) and len(LS) == 4 * n_mkt, "lambda_summary.csv incomplete"
    top = LS[LS.lam == 0.01].set_index("asset")
    big = [a for a in ASSETS if top.loc[a, "saving_vs_Transformer_pct"] >= 10]
    big_ni = bool(big) and all(str(top.loc[a, "L2"]) == "True" for a in big)
    assert big_ni, "abstract sentence on the penalty assumes non-inferiority on the markets with a large saving"
    lam_sav = rng([top.loc[a, "saving_vs_Transformer_pct"] for a in big])
    lam_n = "all four" if len(big) == n_mkt else WORDS[len(big)]

    # ================================================================ title, authors
    D.keep(0, [("Task-Adaptive Hard Routing Between Mamba and Transformer Experts for Financial Volatility Forecasting",
                "Choosing the Architecture Automatically: Hard Routing Between Mamba and Transformer Experts for "
                "24-Hour Realised Volatility Forecasting in Currency Markets")])
    assert "Choosing the Architecture" in ptxt(D.body[-2]), "title not replaced"
    D.para("Dariusz Kęsicki^1*^, Michał Bernardelli^2^", "center")
    D.para("^1^ Independent Researcher, Warsaw, Poland", "center", size=20)
    D.para("^2^ Department of Probabilistic Methods, Institute of Econometrics, Collegium of Economic Analysis, "
           "SGH Warsaw School of Economics, Warsaw, Poland", "center", size=20)
    D.para("* Corresponding author: darek.kesicki@gmail.com", "center", size=20)
    D.para("ORCID: Dariusz Kęsicki https://orcid.org/0009-0000-1242-7739; Michał Bernardelli "
           "https://orcid.org/0000-0002-5504-257X", "center", size=20)
    D.para("Running title: Hard routing for FX volatility", "center", size=20)

    # ================================================================ abstract
    D.h1("Abstract")
    abs_gap = ab.H1_rel_diff_M_vs_T_pct.abs().max()
    abstract = (
        "Deep sequence models are increasingly used to forecast next-day realised volatility, but which architecture "
        "to deploy is rarely clear in advance. We study a "
        "hard-routed hybrid whose router, trained with the Gumbel-Softmax estimator, "
        "executes one of two experts per input: a linear-complexity selective state-space model (Mamba) or a "
        "Transformer. Pre-specified hypotheses were tested on independent seeds on four hourly currency pairs "
        "(GBP/USD, EUR/USD, USD/JPY, EUR/GBP) with 2021–2024 test data. For 24-hour realised "
        f"volatility the Transformer was the more accurate expert on {'all four' if t_all else 'most'} markets, yet "
        f"validation-based selection chose Mamba in {vs_mamba} of {n_win} walk-forward windows. Trained only on the "
        f"forecasting loss, the router sent {rng(us_rv)}% of inputs to the Transformer. The hybrid belonged to the 90% "
        f"model confidence set on {'all four' if mcs_rv == n_mkt else WORDS[mcs_rv]} markets, significantly "
        f"outperformed seasonally adjusted GARCH on all four (by {rng(gs, 1)}% in mean squared error) and HAR "
        f"and PatchTST on {cnt(har_s) if len(har_s) == len(pt_s) else f'{cnt(har_s)} and {cnt(pt_s)}'} (by {sig_rng('HAR')}% and "
        f"{sig_rng('PatchTST')}%), and needed {rng(sav_avg)}% fewer floating-point operations than averaging the two "
        f"experts. Under QLIKE, seasonally adjusted GARCH was nominally better on {WORDS[ql_gs_a]} markets. "
        f"A pre-specified penalty on Transformer usage cut operations by {lam_sav}% relative to the "
        f"Transformer on {lam_n} markets, preserving non-inferiority. On a contrast task, the next-hour absolute "
        "return, where the experts were "
        f"nearly equally accurate and the hybrid was not among the best models, the same design routed most "
        f"inputs to Mamba (Transformer share {rng(us_ab)}%), and a multi-task network reproduced this "
        f"allocation{'' if j1 == n_mkt else f' on {j1} markets'}. Hard routing selects "
        "the suitable architecture automatically, executing one expert per input.")
    nw = len(re.sub(r"[–—]", " ", abstract).split())
    assert nw <= 250, f"abstract has {nw} words"
    D.para(abstract, "plain")
    D.para("§Keywords:§ realised volatility; foreign exchange; Transformer; state-space models; conditional computation; "
           "model confidence set", "plain")

    # ================================================================ 1 introduction
    D.h1("1. Introduction")
    D.para(
        "Volatility is the predictable component of financial returns (Andersen & Bollerslev, 1998; Poon & Granger, "
        "2003), and its one-day-ahead forecast enters Value-at-Risk, margin requirements and the pricing and hedging of "
        "options. With intraday data, the realised volatility of the next 24 hours is the natural target, and the "
        "heterogeneous autoregressive (HAR) model of Corsi (2009) and seasonally adjusted GARCH-type models are the "
        "benchmarks that any new forecaster has to beat (Hansen & Lunde, 2005). Deep sequence models are increasingly "
        "applied to this task, but the evidence on which architecture to use is mixed: attention-based models capture "
        "long-range structure in the input window, linear-time state-space models are cheaper and filter noise, and "
        "simple linear models remain competitive on noisy data (Zeng et al., 2023). In practice the choice has to be "
        "made before deployment, usually on a validation period, and the differences between architectures are often "
        "small relative to the noise of a single validation window. Averaging the candidates or stacking them in one "
        "network avoids the choice but executes every architecture for every input.")
    D.para(
        "A growing literature applies machine learning to realised-volatility forecasting. Neural networks and other "
        "learners have been compared with HAR-type models (Bucci, 2020; Christensen et al., 2023; Zhu et al., 2023; "
        "Zhang et al., 2024), hybrid models combine GARCH-type information with recurrent networks (Kim & Won, 2018; "
        "Liu et al., 2024), and recurrent, convolutional and basis-expansion architectures have been proposed for "
        "high-frequency data (Pallotta & Ciciretti, 2024; Moreno-Pino & Zohren, 2024; Souto & Moradi, 2024). The gains "
        "over linear models are often small and depend on the setting: Branco et al. (2024) ask whether anything beats "
        "linear models and find the advantage of machine-learning methods to be limited. Among deep sequence models, "
        "Transformer variants for time series such as Informer (Zhou et al., 2021), Autoformer (Wu et al., 2021), the "
        "Temporal Fusion Transformer (Lim et al., 2021) and PatchTST (Nie et al., 2023) attend to the whole input window.")
    D.keep(5, [(" This fact limits their scalability in scenarios that require long historical context or high "
                "frequency inference. Additionally, this is an obstacle when prediction speed is important.", ""),
               ("remains superior on tasks that require retrieval memory. For example, in identifying",
                "remains superior on tasks that require retrieval memory, for example in identifying")])
    D.keep(6, [(" Such architectures leverage the best features of Mamba and Transformer, but do not address the "
                "quadratic computational complexity.", "")])
    D.para(
        "More recent work combines the two families in dual-expert architectures (Fan et al., 2026), in routed mixtures "
        "of experts aimed at efficient forecasting (Yemets et al., 2027) and in hybrid Mamba–Transformer models for "
        "carbon prices (Qin et al., 2026). Our question is different: whether a router can choose between a "
        "state-space and an attention expert for a volatility target when the better architecture is not known in "
        "advance, and how such a model compares with the established volatility benchmarks.")
    D.keep(7, [("This work aims to address this problem and propose a dynamic hybrid architecture",
                "We therefore propose a dynamic hybrid architecture")])
    D.para(
        "Hard routing thus offers a third option besides choosing one architecture by hand and executing all of them: "
        "the router, trained jointly with the two experts, selects one of them for each input and only that expert is "
        "executed. We evaluate it on hourly data for four major currency pairs "
        "(GBP/USD, EUR/USD, USD/JPY and EUR/GBP), with the 24-hour realised volatility as the primary target. To test "
        "whether the router adapts its choice to the task rather than simply settling on one architecture, we also "
        "train it on a contrast task, the next-hour absolute return, for which the two experts are almost equally "
        "accurate. The hypotheses were fixed on exploratory runs on GBP/USD, tested on an independent set of random "
        "seeds and replicated without any change on the other three pairs. The comparators are the two experts, their "
        "average, validation-based selection, a static Mamba–Transformer stack, recent deep forecasters, ridge "
        "regression, HAR and GARCH(1,1) and EGARCH(1,1) with and without an intraday seasonal adjustment (Bollerslev, "
        "1986; Nelson, 1991; Andersen & Bollerslev, 1997). Forecasts are compared with Diebold–Mariano tests under Holm "
        "correction, the QLIKE loss (Patton, 2011), the model confidence set (Hansen et al., 2011) and Value-at-Risk "
        "backtests (Kupiec, 1995).")
    D.para(
        "The contributions are as follows. (1) For 24-hour realised volatility on four currency pairs the Transformer "
        f"was the more accurate expert on every market, yet validation-based selection chose Mamba in {vs_mamba} of "
        f"{n_win} walk-forward windows: the choice of architecture matters and cannot be made reliably ex ante. (2) The "
        "hard-routed hybrid identifies the suitable expert without being told which one is better and comes close to "
        f"its accuracy: it is non-inferior to it within 2% on {WORDS[h2rv]} markets, belongs to the model confidence set "
        "on every market, outperforms seasonally adjusted GARCH-type models on every market "
        f"and HAR and recent deep forecasters on most (a HAR with a monthly component, added in a robustness check, "
        f"was beaten on {WORDS[len(harm_better)]} markets{' and was more accurate on ' + plist(harm_worse) if harm_worse else ''}), and executes one expert per input, which needs {rng(sav_avg)}% fewer floating-point "
        f"operations than averaging and {rng(sav_st)}% fewer than stacking the two architectures. (3) The choice is task-dependent rather than a fixed preference: on the "
        "contrast task the same design routes most inputs to the cheaper Mamba expert, and a single network trained on "
        "both tasks at once (multi-task learning; Caruana, 1997) reproduces the allocation. (4) A penalty on the use of "
        f"the attention expert turns the router into a cost dial: in a pre-specified experiment the penalised hybrid "
        f"needed {lam_sav}% fewer floating-point operations than the Transformer on {lam_n} markets while remaining "
        "non-inferior to it within a 2% margin. (5) The evaluation is "
        "pre-specified and complete: the main hypotheses were fixed on exploratory seeds and tested on independent ones, "
        "the follow-up analyses were fixed in written analysis plans before they were run, and on the "
        "four currency pairs every pre-specified test for both targets is reported, including those that "
        "failed, and the code reproduces every table and figure.")
    D.para(
        "Section 2 presents the experts, the router, the expected computational cost and the comparators. Section 3 "
        "describes the data, the walk-forward protocol and the hypotheses. Section 4 reports the results for the "
        "24-hour target: the choice between the architectures, the routing, the comparison with volatility benchmarks, "
        "model confidence sets and Value-at-Risk, robustness checks and the contrast task. Section 5 reports a "
        "pre-specified experiment on the cost–accuracy trade-off controlled by the sparsity penalty, Section 6 gives implementation details, Section 7 discusses the results and their "
        "limitations, and Section 8 concludes. Supplementary Tables S1–S17 report all pre-specified tests for both "
        "targets on the four currency pairs.")

    # ================================================================ 2 methodology (kept from v5)
    D.keep(11)
    D.keep(12, [("The core contribution of this study is a novel, dynamic hybrid architecture designed to optimize",
                 "This section describes the dynamic hybrid architecture, designed to optimize")])
    assert "The core contribution" not in ptxt(D.body[-2]), "methodology opening not replaced"
    for i in range(13, 21):
        D.keep(i)
    D.keep(21)
    D.keep(22)
    D.keep(23, [("the Mamba expert is often superior", "the Mamba expert may be superior")])
    D.keep(24)
    D.keep(25)
    D.keep(26, [("Section 3.6", "Section 4.2")])
    for i in range(27, 39):
        D.keep(i)
    fx = r.flx.set_index("N")
    f8 = r.fl8.set_index("N")
    D.para(
        f"Table 1 reports the forward cost per input of the experts, of the hybrid at two Transformer shares "
        f"(p = 0.21 and p = 0.99, close to the shares learned on GBP/USD for the contrast and the primary task) and of "
        f"the two alternatives that execute both experts for every input: expert averaging and the static hybrid "
        f"described in Section 2.5. The router costs about 4 kFLOP per input and is negligible. At the window length "
        f"used in this study (L = 48) a Transformer input costs "
        f"{fx.loc[48, 'Transformer_MFLOP'] / fx.loc[48, 'Mamba_MFLOP']:.1f} times a Mamba input and the attention matrix "
        f"accounts for {f8.loc[48, 'attention_share_pct']:.0f}% of the Transformer's cost. As L grows the quadratic term "
        f"dominates; at L = 720 the ratio reaches {fx.loc[720, 'Transformer_MFLOP'] / fx.loc[720, 'Mamba_MFLOP']:.1f}. "
        f"The cost analysis is stated in floating-point operations, i.e. in terms of computational complexity; "
        f"realising a corresponding wall-clock speed-up requires an optimised selective-scan kernel and is outside the "
        f"scope of this study (Section 7).")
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
        "in the style of the Mambaformer, a Mamba layer followed by attention (see Xu et al., 2025). It uses the same embedding, the same Mamba layer (pre-layer "
        "normalisation and a residual connection, but returning all time steps), followed by the same Transformer block "
        "and the same linear head as the experts, with identical hidden size, number of heads, state-space settings, "
        "optimiser and training budget. Both blocks are applied to every input, so its cost is the sum of the two "
        "experts plus the read-out of all Mamba steps (Table 1).")
    D.para(
        "As econometric benchmarks we use GARCH(1,1) (Bollerslev, 1986) and EGARCH(1,1) (Nelson, 1991) with zero mean "
        "and Student-t innovations (Bollerslev, 1987), estimated by maximum likelihood on the hourly returns of the "
        "training period of each window and then run through the test period with the parameters held fixed, so that "
        "a forecast made at hour t uses returns up to t only. The variance forecasts are mapped to the targets "
        "(the logarithm of the square root of the average variance over the next 24 hours, and the expected absolute "
        "return for the contrast task) and then to the standardised scale of the neural models. Because hourly "
        "foreign-exchange volatility has a strong intraday pattern (Andersen & Bollerslev, 1997), we also estimate both "
        "models on returns divided by an hour-of-day volatility factor estimated on the training period and multiply "
        "the variance forecasts back by the factors of the target hours (GARCH-S and EGARCH-S). The hour of a future bar "
        "is calendar information, so this adjustment uses no future prices. Multi-step EGARCH variances are obtained by "
        "simulation (500 paths). We also include ridge regression on the latest feature vector, a logarithmic HAR model "
        "(Corsi, 2009) whose regressors are the logarithms of the current absolute hourly return and of the realised "
        "volatility over the past 24 and 120 hours, estimated by least squares (with a negligible ridge penalty of "
        "10⁻³ on standardised regressors) on the training period of each window. A constant ε = 10⁻⁶ is added before "
        "every logarithm of an absolute return or a realised volatility, in the HAR regressors, the realised-volatility "
        "features and the 24-hour target alike, so that an hour with an unchanged close (r = 0) gives log ε instead of "
        f"log 0; such hours made up {100 * ZR.share_zero_r_test.min():.1f}–{100 * ZR.share_zero_r_test.max():.1f}% of "
        f"the test hours, depending on the pair"
        + (", and no 24-hour target window consisted of zero returns only" if (ZR.share_zero_rv24_test == 0).all() else "")
        + ". We also include three recent deep forecasters: "
        "DLinear, NLinear (Zeng et al., 2023) and PatchTST (Nie et al., 2023). Section 4.5 adds a monthly (528-hour) "
        "component to HAR.")

    # ================================================================ 3 data and protocol
    D.h1("3. Data, protocol and hypotheses")
    D.h2("3.1. Data")
    dc = {a: r.t[a]["dc"].iloc[-1] for a in ASSETS}
    D.para(
        "The prices are the freely available one-minute bid quotes published by HistData.com (HistData.com, n.d.) for "
        "GBP/USD, EUR/USD, USD/JPY and EUR/GBP, aggregated to one-hour bars with timestamps in Eastern Standard Time "
        "without daylight-saving adjustment. The same scripts build the input features for every pair. Table 2 "
        "summarises the resulting series; gaps other than weekends are rare and short, and no duplicated timestamps "
        "remain. Foreign-exchange markets trade around the clock on weekdays, so the 24-hour horizon covers a full "
        "trading day without an overnight gap.")
    D.caption("Table", "Hourly data used in the study (from the data checks of each series).")
    rows = []
    for a in ASSETS:
        q = dc[a]
        rows.append([PAIR[a], f"{int(q.n_hours):,}", str(q["first"])[:10], str(q["last"])[:10], int(q.gaps_intraweek),
                     f"{int(q.missing_hours_intraweek):,}", int(q.duplicates), f"{r.t[a]['n_oos']['rv24']:,}"])
    D.table(["Pair", "Hours", "First", "Last", "Intraweek gaps", "Missing hours", "Duplicates", "Test hours, {rv}"],
            rows, [1100, 1100, 1250, 1250, 1100, 1100, 1050, 1300],
            note="Note: Intraweek gaps are steps longer than one hour outside the weekend closure; missing hours is "
                 "their total length. Test hours: forecast origins in the three out-of-sample windows combined. The "
                 "EUR/GBP series starts in 2002; its largest absolute hourly return is an isolated erroneous quote in "
                 "2004, outside every training and test period (the earliest training period starts in 2013).")
    D.h2("3.2. Features, targets and walk-forward protocol")
    D.para(
        "We use a walk-forward protocol with three consecutive out-of-sample windows: April 2021–March 2022, April "
        "2022–March 2023 (which contains the 2022 gilt crisis) and April 2023–December 2024. For each window, models are "
        "trained on the preceding eight years. Training samples are formed from every second input window (a stride of "
        "two hours between the end points of consecutive training windows), whereas every hour of the test windows is "
        "forecast; the final 10% of the training period, in chronological order, is held out for early stopping. A target is used for training only "
        "if its entire horizon ends before the test window starts.")
    D.keep(48, [("price data (open, high, low) and volume,",
                 "price data (open, high, low) and a volume field (identically zero in the HistData files and therefore "
                 "uninformative; it was kept so that the pre-specified feature set stayed unchanged),")])
    D.keep(49)
    D.keep(50)
    D.keep(51)
    D.para(
        "The 24-hour realised volatility {rv} is the primary target of this paper. The next-hour absolute return {abs} "
        "is a much noisier proxy of volatility and serves as a contrast task: it lets us check whether the router "
        "changes its choice when the task changes. Both targets were part of the pre-specified hypotheses; Section 4.6 "
        "summarises the contrast task and the supplementary tables report every test for both targets. Realised "
        "volatility computed from intraday returns estimates the integrated variance of the period, more precisely the "
        "finer the sampling (Andersen et al., 2003; Barndorff-Nielsen & Shephard, 2002). Our measure uses the 24 "
        "hourly returns of the next day and is therefore a noisier proxy than one built from five-minute returns. The "
        "squared error on log volatility is not robust to such noise in the sense of Patton (2011), whereas QLIKE "
        "evaluated against σ² = exp(2y), the average squared hourly return, is; we therefore report QLIKE alongside the "
        "squared error (Section 4.4) and discuss the choice of proxy in Section 7.")
    D.h2("3.3. Hypotheses and tests")
    D.para(
        "Exploratory runs on GBP/USD (seeds 0–2) informed three hypotheses, which were fixed before the confirmatory "
        "runs (seeds 3–5) and before any data of the other three pairs were processed. H1: the ranking of the experts "
        "depends on the task, the Transformer being more accurate for {rv} and Mamba for {abs}. H2: the hybrid is not "
        "worse than the better expert by more than 2% of its MSE; we also report a stricter margin of 0.5%. H3: the "
        "hybrid is more accurate than the worse expert. The better and the worse expert are identified ex post, on the "
        "test data of each market and target; the better expert is therefore an oracle benchmark rather than a "
        "deployable alternative. For the replication no hyperparameter, margin or design choice was changed. These "
        "hypotheses, like the analysis plans below, were not deposited in a public, time-stamped register, so we call "
        "them pre-specified rather than pre-registered.")
    D.keep(70, [("Non-inferiority is a one sided test of H0: E[d] ≥ δ, where d is the loss differential and δ is 2% of the reference MSE (Wellek, 2010). The three pairwise tests per target form a pre-specified family, and p-values are Holm-adjusted within it (Holm, 1979). Because the pre-specified margin of 2% is wider than the gap between the two experts at the 1 hour horizon, we additionally report the test with a stricter margin of 0.5%, which is below the gap between the experts on both tasks.", "")])
    D.para(
        "H1 is a two-sided DM test of Mamba against the Transformer and is supported if the difference is significant "
        "with the stated sign; H2 is a one-sided non-inferiority test of H0: E[d] ≥ δ, where d is the loss differential "
        "and δ the margin times the MSE of the better expert (Wellek, 2010); H3 is a two-sided DM test of the hybrid "
        "against the worse expert. Within each market the eight tests (H1, H2 at both margins and H3 for both targets) "
        "form one family, and their p-values are Holm-adjusted (Holm, 1979); tests against further comparators are "
        "Holm-adjusted within their own table. The main loss is the squared error on the standardised target. For {rv} "
        "we also report QLIKE (Patton, 2011), computed on the variance scale implied by the forecast, "
        "σ̂² = exp(2(ŷ·s + m)) with the training mean m and standard deviation s of the target, against σ² = exp(2y): "
        "QLIKE = σ²/σ̂² − log(σ²/σ̂²) − 1. No Jensen correction is applied: for models that forecast log volatility "
        "(the networks, HAR and ridge) exp(2ŷ) understates the conditional variance, which QLIKE penalises, whereas the "
        "GARCH-type forecasts are made on the variance scale and are not affected; the QLIKE comparisons are therefore "
        "conservative for the log-scale models. Predictions of each neural model are averaged over the three "
        "confirmatory seeds.")
    D.para(
        "Two further analyses were fixed in a written analysis plan before they were computed. The model "
        "confidence set (MCS; Hansen et al., "
        "2011) at the 90% level is computed over 15 models (the two experts, the hybrid, the static hybrid, expert "
        "averaging, validation selection, ridge, HAR, PatchTST, DLinear, NLinear and the four GARCH-type models) with the "
        "range statistic and a stationary bootstrap (Politis & Romano, 1994; 1,000 replications, mean block length 48 "
        "hours for the 24-hour losses). For a risk-management use, the 24-hour forecast gives the volatility of the "
        "24-hour return, σ̂₂₄ = √24·exp(ŷ), and a Gaussian Value-at-Risk for a long position at α = 1% and 5%, evaluated "
        "with the quantile (tick) loss (Giacomini & Komunjer, 2005), by MCS membership, and for calibration with the "
        "Kupiec (1995) test on non-overlapping origins; the 1-hour VaR, which also uses the conditional coverage test of "
        "Christoffersen (1998), is reported in the supplement. The hypotheses of this analysis were: (E1) the hybrid "
        "belongs to the 90% MSE confidence set (both targets); (E2) it belongs to the tick-loss confidence set of the "
        "1- and 24-hour VaR at 1% and 5%; (E3) its tick loss is significantly lower than that of GARCH-S (DM test, Holm "
        "correction over the 12 cases); and (E4) the Kupiec test does not reject its coverage. E1–E4 were specified "
        "for GBP/USD, EUR/USD and EUR/GBP. These three pairs were chosen after the main confirmatory results of all four "
        "pairs were known, so USD/JPY is reported with the same tests but outside the hypothesis counts. Finally, a multi-task experiment trains one "
        "network on both tasks, with a constant input channel identifying the task (−1 for {abs}, +1 for {rv}); its "
        "hypotheses (PREREG_joint.md, written before the confirmatory runs) are: (J1) the joint hybrid uses the "
        "Transformer more for {rv} than for {abs}; (J2) it is non-inferior to the better joint single-architecture "
        "model (margins 2% and 0.5%); (J3) it is significantly more accurate than the worse one; and (J4) its "
        "worst-case regret over the two tasks is lower than that of both joint single-architecture models. Results are "
        "in Section 4.6 and Table S13.")

    # ================================================================ 4 results
    D.h1("4. Results")
    # ---- 4.1 choice of architecture
    D.h2("4.1. Which architecture forecasts 24-hour volatility better, and can validation tell?")
    D.para(
        f"Table {D.n_tab + 1} compares the two experts trained as standalone models. The Transformer was the more "
        f"accurate expert for {{rv}} on {'all four' if t_all else 'most'} markets, significantly so on {WORDS[h1rv]} "
        f"(Mamba's MSE was {rng([rv.loc[a, 'H1_rel_diff_M_vs_T_pct'] for a in ASSETS if rv.loc[a, 'H1_supported']], 2)}% higher), and it was the "
        f"better expert in {t_better_win} of the {n_win} individual walk-forward windows. On USD/JPY the difference was "
        f"small and not significant ({pct(rv.loc['USDJPY', 'H1_rel_diff_M_vs_T_pct'])}). The GBP/USD tests in "
        f"detail, for both targets, are in {S_GBP_H}.")
    D.para(
        f"A practitioner who had to choose one architecture before deployment would typically use the validation "
        f"period. Validation-based selection, which in each window deploys the expert with the lower validation MSE, "
        f"chose Mamba in {vs_mamba} of the {n_win} windows and picked the expert that turned out to be weaker on the "
        f"test window in {vs_wrong} of {n_win}. The gap between the architectures is small relative to the noise of a "
        f"single validation period, so the ex-ante choice is close to a coin flip even though the Transformer is "
        f"consistently better out of sample. This is the situation in which an automatic, data-driven choice is "
        f"useful.")
    D.caption("Table", "24-hour realised volatility: accuracy of the two experts and the choice made by validation-based "
                       "selection (confirmatory seeds 3–5).")
    rows = []
    for a in ASSETS:
        g = rv.loc[a]
        rows.append([PAIR[a], num(g.MSE_Mamba), num(g.MSE_Transformer),
                     f"{pct(g.H1_rel_diff_M_vs_T_pct)} ({pv(g.H1_p_holm)}) {mk(g.H1_supported)}",
                     f"{sum(b == 'Transformer' for _, b in vs[a])}/{len(vs[a])}",
                     "/".join(c[0] for c, _ in vs[a]), f"{sum(c != b for c, b in vs[a])}/{len(vs[a])}"])
    D.table(["Pair", "MSE Mamba", "MSE Transformer", "Mamba vs Transformer (H1)", "Windows with T better",
             "Validation choice (w1/w2/w3)", "Validation wrong"], rows, [1000, 1100, 1300, 2100, 1300, 1500, 1200],
            note="Note: MSE on the standardised target over April 2021–December 2024. H1: relative MSE difference "
                 "MSE(Mamba)/MSE(Transformer) − 1 with Holm-adjusted DM p-value (family: the eight tests of the market); "
                 "✓ supported. M: Mamba, T: Transformer. Validation wrong: windows in which the validation choice was "
                 "the less accurate expert on the test window.")

    # ---- 4.2 routing
    D.h2("4.2. The router finds the better architecture")
    rr = {a: r.t[a]["D"].set_index("target").loc["rv24"] for a in ASSETS}
    rr_sig = [a for a in ASSETS if rr[a].p_perm < 0.05]
    D.para(
        f"The router receives no information about which expert is stronger; it is trained only on the forecasting "
        f"loss. On every market it sent almost all {{rv}} inputs to the Transformer ({rng(us_rv, 1)}% on average over "
        f"seeds and windows; Fig 1, right panels), whereas on the contrast task it sent most inputs to Mamba (left "
        f"panels; Section 4.6). Reversing the router's choices, which for {{rv}} amounts to using Mamba for almost "
        f"every input, raised the MSE on every market (by {rng(anti, 1)}%). Which inputs go to which expert mattered "
        f"much less: a random assignment with the same Transformer share was not significantly less accurate on "
        f"{WORDS[n_mkt - len(rr_sig)]} markets"
        + (f"; on {plist(rr_sig)} the permutation p-value was "
           f"{', '.join(_p3(rr[a].p_perm) for a in rr_sig)}, at the boundary of significance" if rr_sig else "")
        + " (Table S17)"
        + ". At this horizon the value of the router therefore lies in the allocation it chooses, not in a per-input "
        f"selection.")
    D.figure(RES / "figures_v2" / "FigA_router_usage.png",
             "Seven-day share of inputs routed to the Transformer for the contrast task {abs} (left) and the primary "
             "task {rv} (right) on the four markets, averaged over the confirmatory seeds.",
             note="Note: Dashed lines mark the boundaries of the walk-forward windows; because the model is re-trained in "
                  "each window, the allocation can change at these boundaries.")
    exc = [a for a in ASSETS if not rv.loc[a, "H2_2pct_supported"]]
    exc_gap = ", ".join(f"{rv.loc[a, 'H2_rel_diff_vs_better_pct']:.2f}%" for a in exc)
    exc_p = ", ".join(f"{peq(hb(a, 'Transformer').p_holm)}; unadjusted {peq(hb(a, 'Transformer').p)}" for a in exc)
    nom_better = [a for a in ASSETS if rv.loc[a, "H2_rel_diff_vs_better_pct"] < 0]
    alt_sig = []
    for a in ASSETS:
        for m_ in ["AvgMT", "ValSelect", "StaticHybrid"]:
            q = r.b(a, "rv24", "Hybrid", "StaticHybrid", "K") if m_ == "StaticHybrid" else hb(a, m_)
            if q.p_holm < 0.05:
                alt_sig.append((a, m_, q.rel_diff_pct))
    D.para(
        f"Table {D.n_tab + 1} reports the pre-specified tests and the comparison with the alternatives that avoid the "
        f"choice. The hybrid was non-inferior to the better expert within the 2% margin on {WORDS[h2rv]} of the "
        f"{WORDS[n_mkt]} markets and within 0.5% on {WORDS[h205rv]}"
        + (f"; on {' and '.join(PAIR[a] for a in exc)} it was {exc_gap} less "
           f"accurate than the Transformer, a difference that was not significant in the two-sided test after the "
           f"Holm correction within Table {D.n_tab + 1} ({exc_p})" if exc else "")
        + f". On {' and '.join(PAIR[a] for a in nom_better)} it was nominally more accurate than the better expert "
        f"({' and '.join(pct(rv.loc[a, 'H2_rel_diff_vs_better_pct']) for a in nom_better)}). "
        f"It was more accurate than the worse expert on every market "
        f"({rng([-rv.loc[a, 'H3_rel_diff_vs_worse_pct'] for a in ASSETS], 1)}%), significantly on {WORDS[h3rv]}. Against "
        f"expert averaging, validation selection and the static hybrid, "
        + ("none of the differences was significant after correction"
           if not alt_sig else
           f"the only significant difference was in favour of the hybrid "
           f"({'; '.join(f'{PAIR[a]}, {LAB[m_]} {pct(d_)}' for a, m_, d_ in alt_sig)})"
           if all(d_ < 0 for _, _, d_ in alt_sig) else
           f"significant differences: {'; '.join(f'{PAIR[a]}, {LAB[m_]} {pct(d_)}' for a, m_, d_ in alt_sig)}")
        + ", so executing both architectures for every input bought no accuracy. It did raise the cost: at "
        f"L = 48 the hybrid needs {rng(fr.Hybrid_MFLOP.tolist(), 2)} MFLOP per input, "
        f"{rng(sav_avg)}% less than expert averaging and {rng(sav_st)}% less than the static hybrid. Validation "
        f"selection costs as little as the hybrid, but it deployed the weaker expert in {vs_wrong} of {n_win} windows "
        f"(Table {D.n_tab}). Taking the worse of the two targets for each market, the excess of the hybrid over the "
        f"better expert was at most {RG.regret_Hybrid_pct.max():.2f}%, smaller than for validation selection "
        f"({RG.regret_ValSelect_pct.max():.2f}%) but "
        + ("larger" if RG.regret_Hybrid_pct.max() > RG.regret_AvgMT_pct.max() else "not larger")
        + f" than for expert averaging ({RG.regret_AvgMT_pct.max():.2f}%), which executes both experts ({S_REGRET}; "
        f"Fig. S1).")
    D.caption("Table", "24-hour realised volatility: pre-specified tests of the hybrid and comparison with the "
                       "alternatives that avoid the choice (confirmatory seeds 3–5).")
    rows = []
    for a in ASSETS:
        g = rv.loc[a]
        k = r.b(a, "rv24", "Hybrid", "StaticHybrid", "K")
        av, vsl = hb(a, "AvgMT"), hb(a, "ValSelect")
        f = fr[fr.asset == a].iloc[0]
        rows.append([PAIR[a], f"{100 * g.trans_usage_hybrid:.1f}%",
                     f"{pct(g.H2_rel_diff_vs_better_pct)} ({pv(g.H2_2pct_p_holm)}) {mk(g.H2_2pct_supported)}",
                     f"{pv(g.H2_0_5pct_p_holm)} {mk(g.H2_0_5pct_supported)}",
                     f"{pct(g.H3_rel_diff_vs_worse_pct)} ({pv(g.H3_p_holm)}) {mk(g.H3_supported)}",
                     f"{pct(k.rel_diff_pct)} ({pv(k.p_holm)})", f"{pct(av.rel_diff_pct)} ({pv(av.p_holm)})",
                     f"{pct(vsl.rel_diff_pct)} ({pv(vsl.p_holm)})",
                     f"{f.Hybrid_MFLOP:.2f} / {f.StaticHybrid_MFLOP:.2f} / {f.AvgMT_MFLOP:.2f}"])
    D.table(["Pair", "Transf. usage", "H2: vs better (p NI 2%)", "H2: p NI 0.5%", "H3: vs worse", "vs static hybrid",
             "vs expert average", "vs validation selection", "MFLOP: hybrid / static / average"], rows,
            [900, 800, 1500, 1000, 1350, 1250, 1250, 1300, 1400], size=16,
            note="Note: Relative MSE difference of the hybrid; Holm-adjusted p-values in parentheses (H2, H3: family of "
                 "the eight pre-specified tests of the market; other comparisons: all comparisons of the hybrid on the "
                 "target). The better expert is the Transformer on every market. Cost at L = 48 with the Transformer "
                 f"share learned on each market. Both targets: {S_HYP}, {S_COMB}.")

    # ---- 4.3 benchmarks
    D.h2("4.3. Comparison with volatility benchmarks")
    ridge_ns = [a for a in ASSETS if hb(a, "Ridge").p_holm >= 0.05]
    D.para(
        f"Table {D.n_tab + 1} compares the hybrid with the standard volatility benchmarks and with recent deep "
        f"forecasters. It was more accurate than the seasonally adjusted GARCH-S and EGARCH-S models on every market, by "
        f"{rng(gs, 1)}% and {rng(egs, 1)}% in MSE (Holm-adjusted p < 0.001 throughout); without the seasonal "
        f"adjustment, GARCH and EGARCH were far less accurate still. Against HAR the hybrid was significantly more "
        f"accurate on {cnt(har_s)} markets, by {sig_rng('HAR', 1)}%"
        + "".join(f"; on {PAIR[a]} the difference was {pct(hb(a, 'HAR').rel_diff_pct, 1)} and not significant "
                  f"({peq(hb(a, 'HAR').p_holm)})" for a in ASSETS if a not in har_s)
        + f". Among the deep forecasters, the hybrid outperformed PatchTST on {cnt(pt_s)} markets (by "
        f"{sig_rng('PatchTST', 1)}%"
        + "".join(f"; {pct(hb(a, 'PatchTST').rel_diff_pct, 1)}, not significant, on {PAIR[a]}" for a in ASSETS
                  if a not in pt_s)
        + f"), DLinear by {rng(vs_m('DLinear'), 1)}% and NLinear by {rng(vs_m('NLinear'), 1)}%. Ridge regression on the latest feature "
        f"vector was the strongest simple model; the hybrid was {rng(vs_m('Ridge'), 1)}% more accurate"
        + (f", significantly except on {' and '.join(PAIR[a] for a in ridge_ns)}" if ridge_ns else "") + ".")
    D.caption("Table", "24-hour realised volatility: hybrid versus volatility benchmarks and deep forecasters (MSE).")
    rows = []
    for a in ASSETS:
        row = [PAIR[a], num(r.mse(a, "rv24", "Hybrid"))]
        for m_ in ["HAR", "Ridge", "PatchTST", "DLinear", "NLinear"]:
            q = hb(a, m_)
            row.append(f"{pct(q.rel_diff_pct, 1)} ({pv(q.p_holm)})")
        for g_ in ["GARCH_S", "EGARCH_S"]:
            row.append(f"{pct(rv.loc[a, f'vs_{g_}_rel_diff_pct'], 1)} ({pv(rv.loc[a, f'vs_{g_}_p_holm'])})")
        rows.append(row)
    D.table(["Pair", "Hybrid MSE", "vs HAR", "vs ridge", "vs PatchTST", "vs DLinear", "vs NLinear", "vs GARCH-S",
             "vs EGARCH-S"], rows,
            [900, 950, 1170, 1170, 1170, 1170, 1170, 1170, 1170], size=15,
            note="Note: Relative MSE difference of the hybrid with Holm-adjusted DM p-value (family: all comparisons of "
                 "the hybrid on the target and loss); negative values favour the hybrid. -S: hour-of-day volatility "
                 f"adjustment. All models for GBP/USD: {S_GBP}; GARCH and EGARCH without the adjustment: {S_GARCH}.")
    ql = lambda a, c: r.m(a, "rv24", "QLIKE", "Hybrid", c)
    ql_gs = sum(ql(a, "GARCH_S").rel_diff_pct > 0 for a in ASSETS)
    gs_sig = [a for a in ASSETS if ql(a, "GARCH_S").rel_diff_pct > 0 and ql(a, "GARCH_S").p_holm < 0.05]
    egs_sig = [a for a in ASSETS if ql(a, "EGARCH_S").rel_diff_pct > 0 and ql(a, "EGARCH_S").p_holm < 0.05]
    qlT_worse = [a for a in ASSETS if ql(a, "Transformer").rel_diff_pct > 0 and ql(a, "Transformer").p_holm < 0.05]
    qlT_txt = "; ".join(f"{pct(ql(a, 'Transformer').rel_diff_pct)}, Holm-adjusted {peq(ql(a, 'Transformer').p_holm)}"
                        for a in qlT_worse)
    ql_sig = [a for a in ASSETS for c in ["GARCH_S", "EGARCH_S"] if ql(a, c).rel_diff_pct > 0 and ql(a, c).p_holm < 0.05]
    D.para(
        f"Under QLIKE, which penalises under-prediction of volatility more heavily than over-prediction, the picture is "
        f"more balanced ({S_LOSS}): GARCH-S had a nominally lower QLIKE than the hybrid on {WORDS[ql_gs]} of the four "
        f"markets, "
        + ("none of them significantly" if not gs_sig else f"significantly on {plist(gs_sig)}")
        + (f"; EGARCH-S was significantly better than the hybrid on {plist(egs_sig)} ("
           + "; ".join(f"{pct(ql(a, 'EGARCH_S').rel_diff_pct)}, Holm-adjusted {peq(ql(a, 'EGARCH_S').p_holm)}" for a in egs_sig)
           + ")" if egs_sig else "")
        + f", and the hybrid belonged to the QLIKE confidence set on {WORDS[mcs_ql]} markets (Section 4.4). "
        + (f"Against the Transformer the hybrid was significantly worse under QLIKE on {plist(qlT_worse)} "
           f"({qlT_txt}). "
           if qlT_worse else "Against the Transformer no QLIKE difference was significant. ")
        + "The networks "
        f"are trained to minimise the squared error of log volatility, which treats over- and under-prediction "
        f"symmetrically; a QLIKE-based training loss is a natural extension.")

    # ---- 4.4 MCS and VaR
    D.h2("4.4. Model confidence sets and Value-at-Risk")
    only_rv = [m_ for m_ in in_all_rv]
    mcs_odd = [a for a in ASSETS if inm(a, "rv24|MSE", "Mamba") and not inm(a, "rv24|MSE", "Transformer")
               and rv.loc[a, "H1_rel_diff_M_vs_T_pct"] > 0]
    EH = ES[ES.hypothesis_asset.astype(bool)]
    ecount = {k: (int((EH[k] == 1).sum()), int(EH[k].notna().sum())) for k in ["E1", "E2", "E3", "E4"]}
    not_all = {m_: [a for a in ASSETS if not inm(a, "rv24|MSE", m_)] for m_ in ["Transformer", "ValSelect", "StaticHybrid"]}
    D.para(
        f"Pairwise tests show whether the hybrid differs from a given comparator; the model confidence set shows whether "
        f"it belongs to the group of best models. For {{rv}} the hybrid belonged to the 90% MSE confidence set on "
        f"{'all four' if mcs_rv == n_mkt else WORDS[mcs_rv]} markets (Table {D.n_tab + 1}). The only models in the set on "
        f"every market were the {' and '.join(LAB[m_] for m_ in sorted(only_rv, key=lambda x: x != 'Hybrid'))}; "
        + "; ".join(f"the {LAB[m_]} was missing on {', '.join(PAIR[a] for a in v)}" for m_, v in not_all.items() if v)
        + (". No GARCH-type model entered the MSE set on any market" if not any(
            inm(a, "rv24|MSE", g_) for a in ASSETS for g_ in ["GARCH", "EGARCH", "GARCH_S", "EGARCH_S"]) else "")
        + "".join(f"; {LAB[m_]} entered it on {', '.join(PAIR[a] for a in ASSETS if inm(a, 'rv24|MSE', m_))}"
                  for m_ in ["Ridge", "HAR", "PatchTST", "DLinear", "NLinear"]
                  if any(inm(a, "rv24|MSE", m_) for a in ASSETS))
        + ". The hybrid thus belonged to the group of best models on every market without knowing in advance which "
          "architecture is better, and without executing both."
        + (f" On {plist(mcs_odd)} the set contained Mamba but not the Transformer although the Transformer had the lower "
           f"MSE; membership depends on the bootstrap distribution of the loss differences, not only on the average loss."
           if mcs_odd else ""))
    keys = [("rv24|MSE", "MSE"), ("rv24|QLIKE", "QLIKE"), ("VaR24h_1pct|tick", "VaR 1%"), ("VaR24h_5pct|tick", "VaR 5%")]
    D.caption("Table", "24-hour target: membership of the hybrid in the 90% model confidence set (15 models) and the "
                       "composition of the MSE set.")
    rows = []
    for a in ASSETS:
        M_ = r.t[a]["mcs"].set_index(["loss", "model"])
        rows.append([PAIR[a]] + [f"{mk(M_.loc[(k_, 'Hybrid'), 'in_mcs90'])} {pv(M_.loc[(k_, 'Hybrid'), 'mcs_p'])} [{sz(a, k_)}]"
                                 for k_, _ in keys] + [", ".join(SHORT[m_] for m_ in members(a, "rv24|MSE"))])
    D.table(["Pair", "MSE", "QLIKE", "VaR 1% (tick)", "VaR 5% (tick)", "Models in the MSE set"], rows,
            [950, 1250, 1250, 1250, 1250, 3400], size=16,
            note="Note: ✓/✗ membership, MCS p-value and set size in brackets (range statistic, stationary bootstrap, "
                 f"1,000 replications). {legend(SHORT[m_] for a in ASSETS for m_ in members(a, 'rv24|MSE'))}. "
                 f"All losses and both targets: {S_MCS}.")
    excl = [a for a in ASSETS if not any(inm(a, k_, "Hybrid") for k_ in var_keys)]
    v1 = var24[var24.loss == "VaR24h_1pct|tick"]
    over1 = int((v1.hit_rate > 0.01).sum())
    gsp_ = lambda q: q.vs_GARCH_S_p_holm if q.hypothesis_asset else q.vs_GARCH_S_p
    tsig = [(q.asset, q.loss, q.vs_GARCH_S_rel_diff_pct) for _, q in var24.iterrows() if gsp_(q) < 0.05]
    D.para(
        f"For the 24-hour Value-at-Risk the hybrid belonged to the tick-loss confidence set in {var_mcs} of {var_n} "
        f"cases" + (f"; on {' and '.join(PAIR[a] for a in excl)} it was excluded at both levels" if excl else "")
        + f". Calibration was weaker: the Kupiec test did not reject correct coverage in {kup24} of the {var_n} "
        f"cases (Table {D.n_tab + 1}), and at the 1% level the violation rate exceeded the nominal level on "
        f"{WORDS[over1]} of the {WORDS[n_mkt]} markets. The forecasts are mapped to a VaR with a Gaussian quantile of "
        f"the 24-hour return, common to all models; daily currency returns have fatter tails than the normal "
        f"distribution, so a fat-tailed or empirical quantile is the natural refinement. The tick loss of the hybrid "
        + ("did not differ significantly from that of GARCH-S in any case." if not tsig else
           f"did not differ significantly from that of GARCH-S except "
           + "; ".join(f"on {PAIR[a]} at the {k_.split('|')[0].split('_')[1].replace('pct', '%')} level, where it was "
                       f"{'lower' if d_ < 0 else 'higher'} ({pct(d_)})" for a, k_, d_ in tsig) + ".")
        + " Of the pre-specified hypotheses on the three hypothesis pairs, E1 held in "
        + f"{ecount['E1'][0]} of {ecount['E1'][1]} cases, E2 in {ecount['E2'][0]} of {ecount['E2'][1]}, E3 in "
        + f"{ecount['E3'][0]} of {ecount['E3'][1]} and E4 in {ecount['E4'][0]} of {ecount['E4'][1]} ({S_MCS}, {S_VAR}).")
    D.caption("Table", "24-hour Value-at-Risk of the hybrid: violation rate, Kupiec test and tick loss relative to GARCH-S.")
    rows = []
    for a in ASSETS:
        for k_, l_ in [("VaR24h_1pct|tick", "1%"), ("VaR24h_5pct|tick", "5%")]:
            q = ES[(ES.asset == a) & (ES.loss == k_)].iloc[0]
            b = r.t[a]["bt"]
            b = b[(b.case == k_.split("|")[0]) & (b.model == "Hybrid")].iloc[0]
            gsp = q.vs_GARCH_S_p_holm if q.hypothesis_asset else q.vs_GARCH_S_p
            rows.append([PAIR[a], l_, f"{100 * q.hit_rate:.2f}%", int(b.n), pv(q.p_kupiec),
                         f"{pct(q.vs_GARCH_S_rel_diff_pct)} ({pv(gsp)}{'' if q.hypothesis_asset else '†'})"])
    D.table(["Pair", "α", "Violations", "n", "p Kupiec", "Tick loss vs GARCH-S"], rows,
            [1100, 700, 1300, 1000, 1200, 2400], size=16,
            note="Note: Backtest on non-overlapping 24-hour origins (n); the tick-loss comparison uses all origins. Last "
                 "column: relative tick-loss difference of the hybrid, DM p-value Holm-adjusted over the 12 pre-specified "
                 f"cases; † USD/JPY, unadjusted. 1-hour VaR and the pre-specified hypotheses E1–E4: {S_MCS}, {S_VAR}.")

    # ---- 4.5 robustness
    D.h2("4.5. Robustness")
    Cw = r.t[gb]["Cw"]
    cw = lambda w, a_, b_: Cw[(Cw.target == "rv24") & (Cw.window == w) & (Cw.A == a_) & (Cw.B == b_)].iloc[0]
    X = r.X6
    xg = lambda a_, b_: X[(X.target == "rv24") & (X.A == a_) & (X.B == b_)].iloc[0]
    D.para(
        f"Windows and market stress. Table {D.n_tab + 1} reports the GBP/USD tests separately for the three windows. In "
        f"the window containing the 2022 gilt crisis the MSE of the hybrid was "
        f"{lh(cw(1, 'Hybrid', 'Transformer').rel_diff_pct)} than that of the Transformer "
        f"({peq(cw(1, 'Hybrid', 'Transformer').p)}); in the last window the Transformer was clearly the better expert "
        f"(Mamba {pct(cw(2, 'Mamba', 'Transformer').rel_diff_pct)}, {peq(cw(2, 'Mamba', 'Transformer').p)}) and the "
        f"hybrid matched it (MSE {lh(cw(2, 'Hybrid', 'Transformer').rel_diff_pct)}). Fig {D.n_fig + 1} shows the "
        f"forecasts around the September 2022 mini-budget: all models under-predicted the jump in volatility, the "
        f"seasonally adjusted GARCH reacted faster after it, and the hybrid tracked the Transformer, to which it routed "
        f"almost all inputs.")
    D.caption("Table", "GBP/USD, 24-hour realised volatility: relative MSE difference (p-value of the DM test) in each "
                       "walk-forward window.")
    rows = []
    for w in range(3):
        rows.append([["1 (2021/22)", "2 (2022/23)", "3 (2023/24)"][w]] +
                    [f"{pct(cw(w, a_, b_).rel_diff_pct)} ({pv(cw(w, a_, b_).p)})"
                     for a_, b_ in [("Mamba", "Transformer"), ("Hybrid", "Mamba"), ("Hybrid", "Transformer"),
                                    ("Hybrid", "AvgMT")]])
    D.table(["Window", "Mamba vs Transformer", "Hybrid vs Mamba", "Hybrid vs Transformer", "Hybrid vs average"],
            rows, [1500, 1900, 1900, 1900, 1900],
            note=f"Note: Negative values mean that the first model is more accurate; unadjusted p-values. Both targets: "
                 f"{S_WIN}.")
    D.figure(RES / "figures_v2" / "FigD_crisis_forecast.png",
             "GBP/USD: realised 24-hour log volatility and the forecasts of the hybrid, the two experts, HAR and GARCH-S "
             "around the 2022 mini-budget (seed averages).",
             note="Note: Gaps are weekends. Forecasts are shown on the scale of the target; GARCH-S forecasts are clipped "
                  "at the same bound as the target. The realised series is shown after the clipping of the standardised "
                  "target at ±5 standard deviations, which binds for 24 hours at the peak of the mini-budget; "
                  "the evaluation on the unclipped target is reported below.")
    cs = RU.drop_duplicates("asset").set_index("asset")
    clipped = [a for a in ASSETS if cs.loc[a, "clip_hi"] + cs.loc[a, "clip_lo"] > 0]
    ru_n = RU[RU.model != "Hybrid"]
    dmax = float((ru_n.hyb_vs_rel_pct_unclipped - ru_n.hyb_vs_rel_pct_clipped).abs().max())
    clip_txt = " and ".join(f"{int(cs.loc[a, 'clip_hi'] + cs.loc[a, 'clip_lo'])} of the {int(cs.loc[a, 'n']):,} "
                            f"test targets of {PAIR[a]}" for a in clipped)
    rk_same = bool((RU[RU.model == "Hybrid"].rank_clipped == RU[RU.model == "Hybrid"].rank_unclipped).all())
    D.para(
        f"Target clipping. As in training, the standardised target is clipped at ±5 in the main evaluation. The bound "
        + (f"binds for {clip_txt}"
           f" (the peak of the 2022 mini-budget) and for none on the other markets" if clipped else "never binds")
        + f". Evaluated against the unclipped target, the relative MSE differences between the hybrid and every other "
        f"model changed by at most {dmax:.2f} percentage points"
        + (", and the rank of the hybrid among the 15 models was unchanged on every market" if rk_same else "")
        + " (result file robust_unclipped.csv in the code repository).")
    worse_txt = "; ".join(f"{PAIR[a]}: {pct(hmq(a, 'Hybrid vs HAR_M').rel_pct)}, {peq(hmq(a, 'Hybrid vs HAR_M').p)}"
                          for a in harm_worse)
    D.para(
        f"HAR with a monthly component. The HAR benchmark of the main comparison has hourly, daily and weekly "
        f"components. Adding a monthly (528-hour) realised-volatility component lowered its MSE by "
        f"{rng([-hmq(a, 'HAR_M vs HAR').rel_pct for a in ASSETS], 1)}% (significant on "
        f"{cnt([a for a in ASSETS if hmq(a, 'HAR_M vs HAR').p < 0.05])}). The hybrid remained significantly more accurate "
        f"than this stronger HAR on {plist(harm_better)} (by {rng([-hmq(a, 'Hybrid vs HAR_M').rel_pct for a in harm_better], 1)}%)"
        + (f", but on {plist(harm_worse)} it was significantly less accurate "
           f"({worse_txt}; "
           "unadjusted DM tests)" if harm_worse else " (unadjusted DM tests)")
        + ". This model was added after the main analysis and was not part of "
        "the pre-specified comparison or of the model confidence set.")
    mzm = ["Hybrid", "Transformer", "HAR", "GARCH_S"]
    mz_steep = [a for a in ASSETS if MZ.loc[(a, "Hybrid"), "b"] > 1 and MZ.loc[(a, "Hybrid"), "p_b_eq_1"] < 0.05]
    frm = lambda xs: f"from {num(min(xs), 2)} to {num(max(xs), 2)}"
    eg_me = [MZ.loc[("EURGBP", m_), "mean_error"] for m_ in mzm]
    gs_me = [MZ.loc[(a, "GARCH_S"), "mean_error"] for a in ASSETS]
    assert all(x < 0 for x in eg_me) and all(x < 0 for x in gs_me), "sign of the bias statement"

    def dirn(xs):                                   # mean error = target - forecast
        return "over-predicted" if all(x < 0 for x in xs) else "under-predicted" if all(x > 0 for x in xs) else "missed"
    mz_rej = {m_: [a for a in ASSETS if MZ.loc[(a, m_), "p_wald"] < 0.05] for m_ in mzm}
    D.para(
        f"Forecast bias. Mincer–Zarnowitz regressions of the unclipped target on each forecast (Mincer & Zarnowitz, "
        f"1969), with Newey–West standard errors (48 lags), estimated the slope of the hybrid at "
        f"{rng([MZ.loc[(a, 'Hybrid'), 'b'] for a in ASSETS], 2)} and its mean error "
        f"{frm([MZ.loc[(a, 'Hybrid'), 'mean_error'] for a in ASSETS])} target standard deviations. The joint "
        f"hypothesis of an unbiased forecast (intercept 0, slope 1) was rejected for the hybrid on "
        f"{cnt(mz_rej['Hybrid'])}, for the Transformer on {cnt(mz_rej['Transformer'])}, for HAR on "
        f"{cnt(mz_rej['HAR'])} and for GARCH-S on {cnt(mz_rej['GARCH_S'])} markets. The largest bias was common to all "
        f"models: on EUR/GBP every forecast {dirn(eg_me)} the realised volatility (mean errors, target minus forecast, "
        f"{frm(eg_me)}), and the GARCH-S forecasts {dirn(gs_me)} it on every market ({frm(gs_me)}); for GARCH-type "
        f"forecasts this is consistent with Jensen's inequality, since the logarithm of a variance forecast exceeds the "
        f"expected log volatility. "
        + (f"Slopes significantly above one for the hybrid on {plist(mz_steep)} indicate forecasts that vary too "
           f"little rather than a shift in level. " if mz_steep else "")
        + "A simple recalibration could therefore improve all models (Table S16).")
    Hh = r.t[gb]["H"]
    hm = lambda rg: Hh[(Hh.target == "rv24") & (Hh.regime == rg) & (Hh.A == "Mamba") & (Hh.B == "Transformer")].iloc[0]
    sess = ["sess_asia_00-07", "sess_london_07-12", "sess_overlap_12-16", "sess_ny_16-21", "sess_late_21-24"]
    t_sess = all(hm(g).mean_rel_pct > 0 for g in sess)
    rlab = {"vol_low": "lowest volatility tercile", "vol_mid": "middle tercile", "vol_high": "highest tercile",
            "atr_top10": "top ATR decile", "mini_budget_2022": "2022 mini-budget"}
    t_reg = [g for g in rlab if hm(g).mean_rel_pct > 0]
    m_reg = [g for g in rlab if hm(g).mean_rel_pct <= 0]
    m_sig = [g for g in m_reg if hm(g).p_holm < 0.05]
    D.para(
        f"Regimes. Within GBP/USD the Transformer was more accurate in the "
        f"{', '.join(rlab[g] + ' (Mamba ' + pct(hm(g).mean_rel_pct) + ')' for g in t_reg)}"
        f"{' and in every trading session' if t_sess else ''}, whereas Mamba was nominally more accurate in the "
        f"{', '.join(rlab[g] + ' (' + pct(hm(g).mean_rel_pct, 1) + ')' for g in m_reg)} ({S_REG}, Fig. S2); the two stress "
        f"episodes fall within a single window, and "
        f"{'none of these differences survived' if not m_sig else 'only some of these differences survived'} the Holm "
        f"correction. The regime analysis gives no support for a routing rule based on a volatility threshold; the "
        f"task, not the market state, is the dominant factor.")
    D.para(
        f"Random seeds. The exploratory seeds 0–2, re-trained on the same hardware, reproduce the ranking of the experts "
        f"(Mamba {pct(xg('Mamba', 'Transformer').rel_diff_pct)} against the Transformer, {peq(xg('Mamba', 'Transformer').p)}), "
        f"but there the hybrid was {abs(xg('Hybrid', 'Transformer').rel_diff_pct):.2f}% less accurate than the "
        f"Transformer ({peq(xg('Hybrid', 'Transformer').p)}; {S_SEEDS}). Seed-level variation is thus of the same order "
        f"as the differences between the hybrid and its better expert, which is why all confirmatory results average "
        f"three seeds.")
    E = r.t[gb]["E"].set_index(["target", "variant"])
    el = lambda a: r.t[a]["E"].set_index(["target", "variant"]).loc[("rv24", "Abl_LinearRouter")]
    var = [("Hybrid_ref", "Full model"), ("Abl_LinearRouter", "Linear router"),
           ("Abl_SoftGumbel", "Soft Gumbel-Softmax in training"), ("Abl_NoExpertWarmup", "No expert warm-up"),
           ("Abl_Tau1.0", "Fixed τ = 1.0"), ("Abl_Tau0.2", "Fixed τ = 0.2"),
           ("Abl_SoftInference", "Soft routing at inference (both experts)"), ("Mamba_ref", "Pure Mamba"),
           ("Transformer_ref", "Pure Transformer")]

    def star(p):
        return "" if V.pd.isna(p) else "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    D.para(
        f"Design choices. Table {D.n_tab + 1} retrains the GBP/USD hybrid with one component changed at a time (single "
        f"seed). Replacing the MLP router with a linear one raised the {{rv}} error "
        f"({pct(E.loc[('rv24', 'Abl_LinearRouter')].delta_vs_full_pct)}) and lowered the Transformer share to "
        f"{100 * E.loc[('rv24', 'Abl_LinearRouter')].trans_usage:.0f}%; on the other markets the change was "
        f"{', '.join(PAIR[a] + ' ' + pct(el(a).delta_vs_full_pct) for a in ASSETS if a != gb)}. Soft routing at "
        f"inference, which executes both experts, did not improve accuracy. A fixed temperature of 1.0 gave a lower error "
        f"than the annealed schedule ({pct(E.loc[('rv24', 'Abl_Tau1.0')].delta_vs_full_pct)}"
        f"{star(E.loc[('rv24', 'Abl_Tau1.0')].p_vs_full)}), and τ = 0.2 a nominally lower one "
        f"({pct(E.loc[('rv24', 'Abl_Tau0.2')].delta_vs_full_pct)}); the schedule was fixed before the confirmatory runs "
        f"and was not changed in the light of this result. Because the ablation uses a single seed, it "
        f"is indicative only ({S_ABL} for both targets).")
    D.caption("Table", "GBP/USD, 24-hour realised volatility: ablation (seed 3, full out-of-sample period).")
    rows = []
    for v, lab_ in var:
        e = E.loc[("rv24", v)]
        rows.append([lab_, num(e.MSE), "–" if v == "Hybrid_ref" else pct(e.delta_vs_full_pct) + star(e.p_vs_full),
                     f"{100 * e.trans_usage:.1f}%"])
    D.table(["Variant", "MSE", "Δ vs full", "Transf. usage"], rows, [3800, 1500, 1500, 1500],
            note="Note: Δ is the relative MSE difference to the full model trained with the same seed; * p < 0.05, "
                 "** p < 0.01, *** p < 0.001 (DM test).")

    # ---- 4.6 contrast task
    D.h2("4.6. Contrast task: the next-hour absolute return")
    abs_better = ab.better_expert.value_counts().to_dict()
    ab_sav_t = fa.saving_vs_Transformer_pct.tolist()
    ridge_abs = sum(inm(a, "abs|MSE", "Ridge") for a in ASSETS)
    rdv = r.RD.set_index(["asset", "target", "group"])
    ru = lambda a, g: 100 * float(rdv.loc[(a, "abs", g), "trans_usage"])
    D.para(
        f"The contrast task asks whether the router changes its choice when the task changes. For the next-hour absolute "
        f"return the two experts were within {abs_gap:.2f}% of each other on every market (Mamba was the better expert "
        f"on {WORDS[abs_better.get('Mamba', 0)]}, and H1 held only on "
        f"{' and '.join(PAIR[a] for a in ASSETS if ab.loc[a, 'H1_supported']) or 'no market'}; Table {D.n_tab + 1}). The router "
        f"responded accordingly: it used the Transformer for only {rng(us_ab)}% of the inputs, which reduces the cost to "
        f"{rng(fa.Hybrid_MFLOP.tolist(), 2)} MFLOP per input, {rng(ab_sav_t)}% less than a pure Transformer, while the "
        f"hybrid stayed within {ab.H2_rel_diff_vs_better_pct.max():.2f}% of the better expert (non-inferior within 2% on "
        f"{WORDS[int(ab.H2_2pct_supported.sum())]} markets). The share of the Transformer rose with the volatility "
        f"state, from {rng([ru(a, 'vol_low') for a in ASSETS])}% in the lowest tercile of trailing volatility to "
        f"{rng([ru(a, 'vol_high') for a in ASSETS])}% in the highest ({S_DRIVERS}).")
    D.para(
        f"A single network trained on both tasks at once makes the task dependence explicit. With the task channel as "
        f"the only indication of the task, the joint hybrid sent {rng(100 * jm.trans_usage_rv24)}% of the {{rv}} inputs "
        f"and {rng(100 * jm.trans_usage_abs)}% of the {{abs}} inputs to the Transformer, so the pre-specified hypothesis "
        f"J1 (higher Transformer usage for {{rv}}) held on {'all four' if j1 == n_mkt else WORDS[j1]} markets. The "
        f"accuracy hypotheses replicated only in part: J2 held in {int(JS.J2_2pct.sum())} of {len(JS)} market–task cases "
        f"(0.5% margin: {int(JS.J2_05pct.sum())}), J3 in {int(JS.J3.sum())} of {len(JS)} and J4 on "
        f"{int(jm.J4.astype(bool).sum())} of {n_mkt} markets, and sharing one network did not improve accuracy over the "
        f"separate models ({S_JOINT}).")
    D.para(
        f"The contrast task also marks the limits of the approach. On the noisy 1-hour target the within-task switching "
        f"did not pick the ex-post better expert more often than chance (among the inputs sent to the Transformer, the "
        f"Transformer had the lower squared error in {rng([100 * float(rdv.loc[(a, 'abs', 'routed_to_T'), 'share_T_better']) for a in ASSETS])}% "
        f"of cases), and the hybrid did not belong to the model "
        f"confidence set on any market ({'none' if mcs_abs == 0 else mcs_abs} of {n_mkt}); the set contained ridge "
        f"regression on {WORDS[ridge_abs]} markets ({S_MCS}). Where neither architecture has an advantage, routing "
        f"delivers a cheaper model, not a more accurate one.")
    D.caption("Table", "Contrast task (next-hour absolute return) next to the primary task: expert ranking, routing, cost "
                       "and the multi-task model.")
    rows = []
    for a in ASSETS:
        g = ab.loc[a]
        f = fa[fa.asset == a].iloc[0]
        rows.append([PAIR[a], f"{pct(g.H1_rel_diff_M_vs_T_pct)} ({pv(g.H1_p_holm)})",
                     f"{pct(g.H2_rel_diff_vs_better_pct)} ({pv(g.H2_2pct_p_holm)}) {mk(g.H2_2pct_supported)}",
                     f"{100 * g.trans_usage_hybrid:.1f}% / {100 * rv.loc[a, 'trans_usage_hybrid']:.1f}%",
                     f"{100 * jm.loc[a, 'trans_usage_abs']:.1f}% / {100 * jm.loc[a, 'trans_usage_rv24']:.1f}% {mk(jm.loc[a, 'J1'])}",
                     f"{f.saving_vs_Transformer_pct:.0f}%",
                     f"{mk(inm(a, 'abs|MSE', 'Hybrid'))} [{', '.join(SHORT[m_] for m_ in members(a, 'abs|MSE'))}]"])
    D.table(["Pair", "{abs}: Mamba vs Transf.", "{abs}: hybrid vs better (p NI 2%)", "Transf. usage {abs} / {rv}",
             "Joint model usage {abs} / {rv} (J1)", "{abs}: FLOP saving vs Transf.", "{abs}: hybrid in MCS [set]"], rows,
            [900, 1450, 1650, 1350, 1600, 1200, 1650], size=16,
            note="Note: Relative MSE differences with Holm-adjusted p-values. Usage: share of inputs routed to the "
                 "Transformer by the single-task hybrids and by the joint (multi-task) hybrid, averaged over windows and "
                 "seeds (Table S9 pools all test hours instead, which gives slightly different shares). FLOP saving at "
                 "L = 48. "
                 f"MCS set: {legend(SHORT[m_] for a in ASSETS for m_ in members(a, 'abs|MSE'))}. "
                 f"Full results for the contrast task: {S_HYP}–{S_DRIVERS}, {S_JOINT}–{S_VAR}.")

    # ================================================================ 5 cost-accuracy trade-off (lambda; PREREG_lambda.md)
    D.h1("5. Trading accuracy for cost: the attention-usage penalty")
    D.keep(109)
    D.keep(110)
    D.keep(111)
    LP = LS[LS.lam > 0]
    l1 = int(LS.drop_duplicates("asset").L1_monotone.astype(bool).sum())
    n_l = len(LP)
    l2_ok = LP[LP.L2.astype(str) == "True"]
    l2_fail = LP[LP.L2.astype(str) != "True"]
    l205 = int((LP.L2_05.astype(str) == "True").sum())
    l3_ok = LP[LP.L3.astype(str) == "True"]
    l3_none = [a for a in ASSETS if not (l3_ok.asset == a).any()]
    l3_all = [a for a in ASSETS if (l3_ok.asset == a).sum() == 3]
    lam0 = LS[LS.lam == 0].set_index("asset")
    small = [a for a in ASSETS if a not in big]
    top_ni = all(str(top.loc[a, "L2"]) == "True" for a in ASSETS)
    sig_worse_T = LP[(LP.vs_Transformer_p < 0.05) & (LP.vs_Transformer_rel_pct > 0)]
    sig_better_T = LP[(LP.vs_Transformer_p < 0.05) & (LP.vs_Transformer_rel_pct < 0)]
    lamf = lambda x: f"{x:g}"

    exp_u = [95.5, 94.3, 90.3, 51.2]            # exploratory GBP/USD, seeds 0-2 (as disclosed in PREREG_lambda.md)
    X7 = r.X7.set_index(["target", "model"])
    exp_chk = [100 * X7.loc[("rv24", m_), "trans_usage"] for m_ in ["Hybrid", "Hybrid_l0.001", "Hybrid_l0.003", "Hybrid_l0.01"]]
    assert all(abs(a_ - b_) < 0.05 for a_, b_ in zip(exp_u, exp_chk)), exp_chk
    gap_m = lambda a: 100 * ((1 + lam0.loc[a, "vs_Transformer_rel_pct"] / 100) / (1 + lam0.loc[a, "vs_Mamba_rel_pct"] / 100) - 1)
    D.para(
        f"With λ = 0 the router sent {rng(us_rv)}% of the 24-hour inputs to the Transformer (Section 4.2), so the "
        "hybrid cost almost as much as the Transformer alone, and its saving was relative to averaging or stacking the "
        "two experts. To measure how much of the Transformer's cost can be removed without losing its accuracy, we ran "
        "an additional experiment whose design and hypotheses were written down and committed to version control "
        "before any of its runs started (PREREG_lambda.md in the code repository). The three values λ ∈ {0.001, 0.003, 0.01} were fixed during the exploratory "
        "phase; on GBP/USD with the exploratory seeds 0–2 they had reduced the Transformer usage from "
        f"{exp_u[0]:.1f}% to {exp_u[1]:.1f}%, {exp_u[2]:.1f}% and {exp_u[3]:.1f}%. The penalised hybrids were then "
        "trained on the confirmatory seeds 3–5 for the 24-hour target on all four markets, with everything else "
        "unchanged, and compared with the existing forecasts of the experts and of the unpenalised hybrid. Three "
        "hypotheses were stated per market: (L1) the Transformer usage decreases monotonically in λ; (L2) at each λ the "
        "penalised hybrid is non-inferior to the Transformer within a 2% MSE margin (0.5% as a secondary margin); and "
        "(L3) at each λ it is significantly more accurate than Mamba. L2 and L3 use the same tests as H2 and H3, with "
        "a Holm correction over the three values of λ within each market. All values of λ are reported; none is "
        "selected as best.")
    D.caption("Table", "Cost–accuracy trade-off of the attention-usage penalty λ for the 24-hour target (confirmatory "
                       "seeds 3–5, four markets).")
    rows = []
    for a in ASSETS:
        for _, q in LS[LS.asset == a].sort_values("lam").iterrows():
            pen = q.lam > 0
            rows.append([PAIR[a] if q.lam == 0 else "", lamf(q.lam), f"{100 * q.trans_usage:.2f}%", f"{q.MFLOP:.2f}",
                         f"{q.saving_vs_Transformer_pct:.1f}% / {q.saving_vs_AvgMT_pct:.1f}%",
                         f"{pct(q.vs_Transformer_rel_pct)} ({pv(q.vs_Transformer_p)})",
                         f"{pv(q.L2_p_holm)} {mk(str(q.L2) == 'True')}" if pen else "–",
                         f"{pct(q.vs_Mamba_rel_pct)} ({pv(q.L3_p_holm)}) {mk(str(q.L3) == 'True')}" if pen
                         else f"{pct(q.vs_Mamba_rel_pct)} ({pv(q.vs_Mamba_p)})"])
    D.table(["Pair", "λ", "Transf. usage", "MFLOP", "FLOP saving vs Transf. / vs averaging",
             "MSE vs Transf. (p)", "L2: p NI 2%", "L3: MSE vs Mamba (p)"], rows,
            [1000, 700, 1050, 900, 1700, 1600, 1150, 1700], size=16,
            note="Note: λ = 0 is the hybrid of Section 4. Usage: share of inputs routed to the Transformer (mean over "
                 "windows and seeds). MFLOP: expected cost per input at L = 48 (router plus usage-weighted experts; "
                 f"Transformer {LS.MFLOP_Transformer.iloc[0]:.2f}, averaging {LS.MFLOP_AvgMT.iloc[0]:.2f}). Relative "
                 "MSE differences of the seed-averaged forecasts; p-values of two-sided DM tests (vs Transformer, "
                 "unadjusted), one-sided non-inferiority tests (L2) and two-sided DM tests (L3), both Holm-adjusted "
                 "over the three penalised λ within each market (for λ = 0 the unadjusted DM p-value vs Mamba). "
                 "✓/✗: hypothesis supported or not.")
    txt = (f"The usage decreased monotonically in λ on {'all four' if l1 == n_mkt else WORDS[l1] + ' of the four'} markets (L1), "
           f"so the penalty acts as a cost dial (Table {D.n_tab}, Fig. {D.n_fig + 1}), but how strongly it acts depended "
           f"on the market. At λ = 0.01 the Transformer usage fell to "
           f"{rng([100 * top.loc[a, 'trans_usage'] for a in big])}% on {plist(big)}, which removed "
           f"{rng([top.loc[a, 'saving_vs_Transformer_pct'] for a in big], 1)}% of the Transformer's floating-point "
           f"operations and {rng([top.loc[a, 'saving_vs_AvgMT_pct'] for a in big], 1)}% of those of expert averaging")
    if small:
        txt += (f", whereas on {plist(small)} it stayed at {rng([100 * top.loc[a, 'trans_usage'] for a in small])}% "
                f"(a saving of {rng([top.loc[a, 'saving_vs_Transformer_pct'] for a in small], 1)}% relative to the Transformer)")
    txt += (f". The MSE relative to the Transformer at λ = 0.01 ranged from {pct(top.vs_Transformer_rel_pct.min())} "
            f"to {pct(top.vs_Transformer_rel_pct.max())}")
    if sig_worse_T.empty:
        txt += ", and no penalised hybrid was significantly less accurate than the Transformer in the unadjusted DM test"
    else:
        det = "; ".join(f"{PAIR[q.asset]}, λ = {lamf(q.lam)}: {pct(q.vs_Transformer_rel_pct)}, {peq(q.vs_Transformer_p)}"
                        for _, q in sig_worse_T.iterrows())
        txt += (f"; the penalised hybrid was significantly less accurate than the Transformer in {len(sig_worse_T)} of "
                f"the {n_l} market–λ combinations in the unadjusted DM test ({det}), as was the unpenalised hybrid on "
                f"the same markets (rows λ = 0; "
                + ("after the Holm correction of Section 4.2 these differences of the unpenalised hybrid were not "
                   "significant" if all(hb(a_, "Transformer").p_holm >= 0.05 for a_ in set(sig_worse_T.asset)) else
                   "see Section 4.2 for the Holm-adjusted tests")
                + ")")
    if not sig_better_T.empty:
        det = "; ".join(f"{PAIR[q.asset]}, λ = {lamf(q.lam)}: {pct(q.vs_Transformer_rel_pct)}, {peq(q.vs_Transformer_p)}"
                        for _, q in sig_better_T.iterrows())
        txt += (f". In {WORDS[len(sig_better_T)]} combination{'s' if len(sig_better_T) > 1 else ''} the penalised "
                f"hybrid was significantly more accurate than the Transformer ({det}); this was not a pre-specified "
                "hypothesis and the p-value is not adjusted for multiplicity, so we do not interpret it as evidence that "
                "the penalty improves accuracy")
    txt += f". Non-inferiority to the Transformer within 2% (L2) held in {len(l2_ok)} of the {n_l} market–λ combinations"
    if top_ni:
        txt += ", including λ = 0.01 on every market"
    if not l2_fail.empty:
        det = "; ".join(f"{PAIR[q.asset]} at λ = {lamf(q.lam)} ({pct(q.vs_Transformer_rel_pct)}, Holm-adjusted "
                        f"p = {q.L2_p_holm:.3f})" for _, q in l2_fail.iterrows())
        txt += f"; it failed for {det}"
    txt += (f". With the stricter 0.5% margin it held in {l205} of the {n_l} combinations. The penalised hybrid remained "
            f"significantly more accurate than Mamba (L3) in {len(l3_ok)} of the {n_l} combinations")
    if l3_all:
        txt += f", at every λ on {plist(l3_all)}"
    if l3_none:
        txt += (f", but at no λ on {plist(l3_none)}, where the two experts differed by only "
                f"{rng([gap_m(a) for a in l3_none], 2)}% in MSE")
    D.para(txt + ".")
    D.figure(RES / "figures_v2" / "FigL_lambda_frontier.png",
             "Cost–accuracy frontier of the attention-usage penalty for the 24-hour target: FLOP saving relative to "
             "the Transformer against the relative MSE difference to the Transformer, for λ = 0, 0.001, 0.003 and 0.01 "
             "(filled markers, connected in order of increasing λ) and for the Mamba expert (open markers).",
             note="Note: Confirmatory seeds 3–5; seed-averaged forecasts over the three walk-forward windows; cost at "
                  "L = 48. The dashed line marks the 2% non-inferiority margin of L2.")
    txt = ("The penalty therefore answers the question of why a router that sends almost all inputs to one expert is "
           "needed at all. Without the penalty it acts as an automatic architecture selector; with it, the same model "
           "moves the inputs on which the Transformer adds least to the cheaper expert")
    if big_ni:
        txt += (f", and on {plist(big)} {rng([100 * (1 - top.loc[a, 'trans_usage']) for a in big])}% of the inputs "
                "were handled by Mamba while the hybrid stayed non-inferior to the Transformer")
    txt += (". The size of the saving at a given λ is market-specific, because the penalty competes with the accuracy "
            "gap between the experts on each input; a practitioner with a compute budget would choose λ on validation "
            "data for the market at hand, which we deliberately did not do here.")
    D.para(txt)

    # ================================================================ 6 implementation
    D.h1("6. Reproducibility and implementation details")
    env = r.lat.iloc[0]
    gpu = r.lat[r.lat.device == "cuda"].hardware.iloc[0] if (r.lat.device == "cuda").any() else "a GPU"
    D.para(
        "The hybrid uses a hidden dimension of 64, four attention heads, a router hidden size of 32 and dropout 0.1 over "
        "an input window of 48 hours. Features are scaled with a robust scaler and the target with a standard scaler, both "
        "fitted on the training period only, with values clipped to ±5. Training uses AdamW (learning rate 3e-4, weight "
        "decay 1e-4), batch size 256, gradient clipping at 1.0, up to 6 epochs with early stopping (patience 2), a "
        f"one-epoch expert warm-up and a Gumbel temperature annealed from 1.0 to 0.5 (Table {D.n_tab + 1}). All models, "
        "including the static hybrid and the baselines, share the input window, optimiser, learning rate, weight decay, "
        "batch size, gradient clipping and scaling. DLinear uses a moving-average kernel of 25, NLinear subtracts the "
        "last value of the window, and PatchTST uses patches of length 16 with stride 8 and one encoder layer with the "
        "same hidden dimension as the Transformer expert. The selective state-space expert is implemented as a "
        f"pure-PyTorch selective scan for hardware portability. All results were computed with Python {env.python}, "
        f"PyTorch {env.torch}, NumPy {env.numpy}, pandas, SciPy and the arch package on a single {gpu} GPU. GARCH-type "
        "models were estimated with the arch package (returns multiplied by 1000 for numerical stability). All tests use "
        "a significance level of 0.05; DM tests are two-sided, non-inferiority tests one-sided. The code, including the "
        "scripts that download the HistData.com files, build the hourly series and features, run all experiments and "
        "produce every table and figure of this paper and its supplement from the result files, is available at "
        "https://github.com/DariusKsWielki/hard-routing-fx-volatility.")
    D.caption("Table", "Full configuration of the proposed hybrid model.")
    D.keep_table(10)
    D.para("", "note")

    # ================================================================ 7 discussion and limitations
    D.h1("7. Discussion and limitations")
    D.para(
        "The results support a simple practical message. For daily-horizon realised volatility from intraday currency "
        "data, an attention-based expert was consistently the better of the two architectures, but this was not visible "
        "on the validation period, and a forecaster who selected the architecture there would often have deployed the "
        "weaker one. The hard-routed hybrid removed this choice: it settled on the Transformer, the more accurate expert "
        f"on every market (significantly on {WORDS[h1rv]}), from the "
        "training loss alone, matched its accuracy within the confidence-set sense, and did so at the cost of a single "
        "expert per input. When the task changed to a noisy one-hour target, the same design moved most of its inputs to "
        "the cheaper expert. A plausible reason for the ranking at the 24-hour horizon is that a target aggregated over "
        "the next day benefits from relating the current window to specific earlier patterns, which attention can "
        "retrieve directly; we did not test this mechanism.")
    D.para(
        "Several limitations qualify these conclusions. First, all four series are major currency pairs from one data "
        "vendor, aggregated with the same procedure. Where the two experts are equally accurate, as on the contrast "
        "task, routing offers no accuracy gain. The results should therefore not be read as a claim "
        "that one architecture is generally better for a given task. Second, the differences between the hybrid and its "
        "better expert are small and of the same order as the variation across random seeds (Section 4.5); on EUR/USD "
        "the hybrid narrowly missed the 2% non-inferiority margin. Third, a forecaster who knew in advance that the "
        "Transformer is the better expert would obtain the same accuracy at almost the same cost as the hybrid; the "
        "value of the router lies in not needing that knowledge, and the better expert used in H2 and H3 is identified "
        "ex post. The usage penalty of Section 5 narrows the cost gap to that informed forecaster, but by how much "
        "depends on the market, and the value of λ would have to be chosen on validation data in practice. The "
        "validation-based selection we compare with uses a single validation period per window; selection over "
        "several rolling origins might choose more reliably, and we did not evaluate it. Fourth, the networks are trained with a squared-error loss; under QLIKE seasonally adjusted GARCH "
        "models were competitive, and the Gaussian mapping to a 24-hour VaR under-covered at the 1% level. Fifth, on "
        "the contrast task routing reduced cost but did not improve accuracy, and simple models such as ridge regression "
        "were among the best. Sixth, the cost analysis is stated in floating-point operations; our selective scan is a "
        "sequential pure-PyTorch implementation, so we make no claim about measured speed. Seventh, only two experts, "
        "one window length (L = 48) and one router input (the last embedded time step) were studied. Eighth, the "
        "realised volatility is computed from hourly returns, a noisier proxy than the five-minute measures standard "
        "in this literature; a check with five-minute realised volatility, and stronger benchmarks built on it such "
        "as HARQ (Bollerslev et al., 2016) and Realized GARCH (Hansen et al., 2012), remain to be done. Ninth, the "
        "benchmarks are deliberately simple to reproduce: the GARCH-type models keep their parameters fixed over each "
        "test year, the deep forecasters share the untuned hyperparameters and the training budget of the experts, and "
        "a HAR model with a monthly component, added after the main analysis, was more accurate than the hybrid on "
        "EUR/GBP (Section 4.5).")

    # ================================================================ 8 conclusions
    D.h1("8. Conclusions")
    D.para(
        f"We studied a hard-routed hybrid that selects, for each input, either a linear-complexity selective state-space "
        f"expert or a quadratic-complexity Transformer, and executes only the selected expert, for forecasting the 24-hour "
        f"realised volatility of four major currency pairs. The Transformer was the better architecture on every market, "
        f"but validation-based selection chose Mamba in {vs_mamba} of {n_win} windows. The router, trained only on the "
        f"forecasting loss, sent {rng(us_rv)}% of the inputs to the Transformer, and the hybrid belonged to the model "
        f"confidence set on {'every market' if mcs_rv == n_mkt else f'{mcs_rv} markets'}, outperforming seasonally "
        f"adjusted GARCH by {rng(gs, 1)}% in MSE on every market and HAR by {sig_rng('HAR')}% on {cnt(har_s)} (a HAR "
        f"with a monthly component by {rng([-hmq(a, 'Hybrid vs HAR_M').rel_pct for a in harm_better], 1)}% on "
        f"{plist(harm_better)}"
        + (f", while it was more accurate than the hybrid on {plist(harm_worse)}" if harm_worse else "")
        + f"), with "
        f"{rng(sav_avg)}% fewer floating-point operations than averaging and {rng(sav_st)}% fewer than stacking the two "
        f"architectures. With a penalty on Transformer usage, the hybrid needed {lam_sav}% fewer operations than the "
        f"Transformer on {lam_n} markets while remaining non-inferior to it. On a contrast task the same design shifted to the "
        f"cheaper expert, and a single multi-task network reproduced the task-dependent choice. Hard routing between "
        f"architecturally different experts is therefore a practical way to avoid committing to an architecture by hand, "
        f"provided its benefit is stated as automatic selection at low cost rather than as accuracy beyond the best "
        f"expert.")
    D.para(
        "Future work could train the networks with volatility-specific losses such as QLIKE, combine the volatility "
        "forecasts with fat-tailed quantiles for risk management, evaluate longer contexts (L = 336–720), where the cost "
        "gap between the experts reaches a factor of four to six, add further experts, extend the analysis to other "
        "asset classes, and replace the recurrent expert with an optimised selective-scan kernel so that the complexity "
        "advantage also becomes a wall-clock advantage.")

    # ================================================================ declarations
    D.h1("Acknowledgments")
    D.para("This research received no external funding.", "plain")
    D.h1("Declarations")
    D.para("§Competing interests.§ The authors declare no competing interests.", "plain")
    D.para("§Data availability.§ The price data are freely available from HistData.com; the scripts that download "
           "them and build the hourly series are part of the code repository.", "plain")
    D.para("§Code availability.§ https://github.com/DariusKsWielki/hard-routing-fx-volatility", "plain")
    D.para("§Author contributions.§ Dariusz Kęsicki: conceptualisation, methodology, software, formal analysis, investigation, data curation, writing – original draft. Michał Bernardelli: supervision, methodology, writing – review and editing.", "plain")
    D.para("§Use of AI tools.§ Claude (Anthropic) was used to assist with programming and with language editing of the manuscript. The authors reviewed and verified all code, results and text and take full responsibility for the content of the article.", "plain")

    # ================================================================ references (same list as v5)
    D.h1("References")
    old = [D.P[i] for i in range(126, 157)]
    src = Path(V.__file__).read_text(encoding="utf8")
    blk = src[src.index("    new_refs = ["):]
    blk = blk[:blk.index("    ]\n") + 6]
    ns = {}
    exec(blk.strip().replace("new_refs", "NR", 1), {}, ns)
    drop = ("Toubeau", "Sønderby", "Li, Y., Yu", "Malhotra")          # cited only in the removed opening paragraph
    old = [p for p in old if not ptxt(p).startswith(drop)]
    entries = [(ptxt(p), p) for p in old] + [(s, None) for s in ns["NR"] + NEW_REFS]
    for text, p in sorted(entries, key=lambda e: e[0].lower()):
        if p is None:
            D.para(text, "ref")
        else:
            el = copy.deepcopy(p)
            ppr = el.find(qn("w:pPr"))
            if ppr is not None:
                el.remove(ppr)
            el.insert(0, V.parse_xml(f'<w:pPr {V.W_NS}>{V.PPR["ref"]}</w:pPr>'))
            D._add(el)
    polish(D)
    polish2(D)
    D.save(out)
    strip_unused_images(out)
    facts = dict(vs_mamba=vs_mamba, n_win=n_win, us_rv=rng(us_rv), us_ab=rng(us_ab), mcs_rv=mcs_rv, n_mkt=n_mkt,
                 gs=rng(gs, 1), har=sig_rng("HAR"), n_har=cnt(har_s), sav_avg=rng(sav_avg), sav_st=rng(sav_st),
                 j1=j1, mcs_abs=mcs_abs, lam_sav=lam_sav, lam_n=lam_n)
    return D, abstract, nw, facts


TITLE = ("Choosing the Architecture Automatically: Hard Routing Between Mamba and Transformer Experts for 24-Hour "
         "Realised Volatility Forecasting in Currency Markets")


def cover_letter(f, out):
    d = docx.Document()
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", Pt(11)
    P = d.add_paragraph
    P("[Date]")
    P("The Editor\nJournal of Forecasting")
    P("Dear Editor,")
    P(f"We are pleased to submit the manuscript “{TITLE}” for consideration as a research article in the Journal of "
      "Forecasting.")
    P("The paper addresses a practical forecasting question: which deep sequence architecture to deploy for next-day "
      "realised volatility when the better architecture is not known in advance. On hourly data for four major currency "
      f"pairs, a Transformer was the more accurate expert on every market, yet validation-based selection chose the "
      f"state-space model (Mamba) in {f['vs_mamba']} of {f['n_win']} walk-forward windows. We study a hard-routed "
      "hybrid in which a small router, trained jointly with both experts, selects one of them for each input and only "
      f"that expert is executed. Without being told which expert is stronger, the router sent {f['us_rv']}% of the "
      f"inputs to the Transformer; the hybrid belonged to the 90% model confidence set on all {WORDS[f['n_mkt']]} "
      f"markets, outperformed seasonally adjusted GARCH by {f['gs']}% in mean squared error on every market and HAR by "
      f"{f['har']}% on {f['n_har']}, and required {f['sav_avg']}% fewer floating-point operations than averaging the two "
      "experts. On a contrast task, the next-hour absolute return, the same design shifted most inputs to the cheaper "
      "expert, showing that the choice is task-dependent rather than a fixed preference. In a further pre-specified "
      f"experiment with a penalty on the use of the attention expert, the hybrid needed {f['lam_sav']}% fewer "
      f"operations than the Transformer on {f['lam_n']} markets while remaining non-inferior to it.")
    P("We believe the paper fits the Journal of Forecasting because its contribution lies in the forecast evaluation. "
      "The hypotheses were fixed on exploratory runs, tested on independent random seeds and replicated without any "
      "change on three further markets; the comparison uses Diebold–Mariano and non-inferiority tests with Holm "
      "correction, QLIKE, the model confidence set and Value-at-Risk backtests against HAR, GARCH-type models with "
      "intraday seasonal adjustment, ridge regression and recent deep forecasters. Every pre-specified test is reported, "
      "including those that were not supported, and the main text states openly where the approach does not help: on "
      "the noisy one-hour target routing reduced cost but not error. The claims are therefore stated in terms of "
      "automatic selection and computational cost rather than accuracy beyond the best expert. The complete code, which "
      "reproduces every table and figure from freely available data, is publicly available.")
    P("An earlier version of this work, limited to one currency pair (GBP/USD), was submitted to PLOS ONE and "
      "rejected; that submission is closed. The present manuscript differs substantially: it adds three further "
      "currency pairs, re-centres the analysis on 24-hour realised volatility, adds "
      "volatility benchmarks (HAR, GARCH-type models with intraday seasonal adjustment), the model confidence set, "
      "Value-at-Risk backtests, a multi-task model and a pre-specified cost–accuracy experiment.")
    P("The manuscript is original, has not been published, and is not under consideration elsewhere. All authors have "
      "approved the submission and declare no competing interests. [Optional: suggested reviewers.]")
    P("Yours sincerely,\n[Corresponding author, affiliation, e-mail]\non behalf of Dariusz Kęsicki and Michał Bernardelli")
    d.save(out)


def words_before_refs(path):
    d = docx.Document(path)
    paras = [p.text for p in d.paragraphs]
    k = paras.index("References")
    body = sum(len(p.split()) for p in paras[:k])
    tables = sum(len(c.text.split()) for t in d.tables for row in t.rows for c in row.cells)
    return body, tables


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", default=str(ROOT.parent / "paper" / "Mamba_Transformer_Router_final_v3.docx"))
    ap.add_argument("--out", default=str(ROOT.parent / "paper" / "Mamba_Transformer_Router_v6.docx"))
    ap.add_argument("--sup", default=str(ROOT.parent / "paper" / "Mamba_Transformer_Router_v6_Supplement.docx"))
    a = ap.parse_args()
    D, abstract, nw, facts = build(a.v3, a.out)
    cl = str(Path(a.out).with_name("Cover_letter_Journal_of_Forecasting.docx"))
    cover_letter(facts, cl)
    print(f"saved {cl}")
    keys, missing = check_citations(a.out)
    body, tw = words_before_refs(a.out)
    print(f"saved {a.out} | abstract {nw} words | {D.n_tab} tables, {D.n_fig} figures | {len(keys)} references | "
          f"{body} words in paragraphs before references (+{tw} in tables)")
    if missing:
        print("references possibly not cited:", missing)
    with tempfile.TemporaryDirectory() as td:
        v5 = Path(td) / "v5.docx"
        V.build(a.v3, str(v5))
        SD = build_supplement(a.v3, v5, a.sup)
    print(f"saved {a.sup} | {SD.n_tab} tables, {SD.n_fig} figures")


if __name__ == "__main__":
    main()
