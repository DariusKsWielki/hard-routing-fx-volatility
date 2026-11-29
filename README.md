# Hard routing between Mamba and Transformer experts for 24-hour realised volatility

Code and result files for the paper

> Kęsicki D, Bernardelli M. *Choosing the Architecture Automatically: Hard Routing Between Mamba and
> Transformer Experts for 24-Hour Realised Volatility Forecasting in Currency Markets.*

A learnable router, trained with the straight-through Gumbel-Softmax estimator, sends each input window
either to a selective state-space (Mamba) expert or to a Transformer expert; at inference only the selected
expert is executed. The experiments use hourly data for GBP/USD, EUR/USD, USD/JPY and EUR/GBP
(HistData.com), a three-window walk-forward design (test periods April 2021 – December 2024), the 24-hour
realised volatility as the primary target and the next-hour absolute return as a contrast task.

Every number in the manuscript and its supplement is read from the CSV files in `results/` by
`paper/build_paper_v6.py`; nothing is typed in by hand.

## Analysis plans

The hypotheses of the main analysis (H1–H3) were fixed on exploratory seeds 0–2 and tested on the
confirmatory seeds 3–5. The follow-up analyses were written down before they were run:

| File | Analysis |
|---|---|
| `PREREG_joint.md` | multi-task model, hypotheses J1–J4 |
| `PREREG_lambda.md` | attention-usage penalty λ (cost–accuracy trade-off), hypotheses L1–L3 |

## Layout

| File | Purpose |
|---|---|
| `mtr/config.py` | all settings reported in the paper |
| `mtr/data.py` | loading, features, targets, walk-forward splits, scaling |
| `mtr/models.py` | pure-PyTorch Mamba (S6) block, Transformer block, routed hybrid, static hybrid, DLinear/NLinear/PatchTST |
| `mtr/training.py` | training with early stopping, hard-routed prediction, ridge and HAR baselines |
| `mtr/garch.py` | GARCH(1,1)/EGARCH(1,1) with Student-t innovations, optional hour-of-day adjustment |
| `mtr/stats.py` | Diebold–Mariano (HAC/HLN), non-inferiority, Holm, regime tests, FLOP model |
| `download_histdata.py`, `aggregate_histdata.py`, `build_features.py`, `check_data.py` | data download, hourly bars, features, data checks |
| `run_main.py` | experts and hybrid (and penalised hybrids `Hybrid_l<λ>`), core tests, per-seed results |
| `run_extended.py` | baselines, validation selection, expert averaging, static hybrid, random router, ablation |
| `run_benchmarks.py` | GARCH-type benchmarks, MAE and QLIKE, DM tests with Holm correction |
| `make_summary.py`, `make_flops.py` | hypotheses H1–H3 for every pair, FLOPs |
| `run_joint.py`, `make_joint_summary.py` | multi-task model (J1–J4) |
| `run_econ.py` | model confidence set and Value-at-Risk backtests (E1–E4) |
| `make_router_drivers.py` | descriptive analysis of the router decisions |
| `run_lambda_analysis.py`, `make_figure_lambda.py` | penalty experiment (L1–L3) and its cost–accuracy figure |
| `run_robust_eval.py` | unclipped-target evaluation, HAR with a monthly component, Mincer–Zarnowitz regressions |
| `make_zero_returns.py` | share of zero hourly returns (where the constant ε = 10⁻⁶ before logarithms matters) |
| `make_figures_v2.py` | figures (black-and-white readable) |
| `paper/build_paper_v6.py` | manuscript, supplement and cover letter from the result files |

The selective scan is written in plain PyTorch, so no `mamba_ssm` CUDA kernels are needed.

## Requirements

Python 3, the packages in `requirements.txt`, plus `arch` (GARCH, model confidence set) and `statsmodels`
(Mincer–Zarnowitz regressions). The results were computed on a single NVIDIA GeForce MX250 GPU
(PyTorch 2.7.1, CUDA 12.6); the code also runs on CPU.

## Data

Free one-minute bid quotes from [HistData.com](https://www.histdata.com), aggregated to hourly bars:

```bash
python download_histdata.py --pair EURUSD --first 2000 --last 2024 --out-dir raw_histdata/EURUSD
python aggregate_histdata.py --input-dir raw_histdata/EURUSD --output data/eurusd_1h_ohlc.csv
python build_features.py --input data/eurusd_1h_ohlc.csv --output data/eurusd_1h_features.csv
python check_data.py --asset EURUSD
```

GBP/USD uses `data/gbpusd_1h_features.csv` and writes to `results/`; the other pairs write to
`results/<PAIR>/`. See `data/README.md` for the column definitions.

## Reproducing the results

```bash
PY=python bash run_all_assets.sh                     # experts, hybrid, baselines, GARCH, ablation; H1-H3
python make_flops.py
python run_joint.py --asset GBPUSD --seeds 3 4 5     # and the other pairs; then make_joint_summary.py
python run_econ.py --assets GBPUSD EURUSD EURGBP USDJPY
python make_router_drivers.py
for a in GBPUSD EURUSD USDJPY EURGBP; do             # penalty experiment (24-hour target)
  out=results/lambda; [ $a != GBPUSD ] && out=results/$a/lambda
  python run_main.py --asset $a --seeds 3 4 5 --targets rv24 \
      --models Mamba Transformer Hybrid Hybrid_l0.001 Hybrid_l0.003 Hybrid_l0.01 --out $out
done
python run_lambda_analysis.py && python make_figure_lambda.py
python run_robust_eval.py
python make_zero_returns.py
python make_figures_v2.py
python paper/build_paper_v6.py
```

`paper/build_paper_v6.py` (with `paper/build_paper_v5.py`) takes the formatting and some unchanged
paragraphs from an earlier manuscript file (`--v3`), which is not part of this repository; the result
CSV files and the code that produces them are complete without it.

Forecasts are cached in `preds/` folders, so interrupted runs resume where they stopped, and
`run_main.py --no-train` recomputes the statistics from the cached forecasts. Seeds are set for Python,
NumPy and PyTorch. The cached forecasts themselves are not committed (size); the result CSV files are.

The cost analysis is stated in theoretical FLOPs. With the sequential pure-PyTorch selective scan the
Mamba expert is not faster than the Transformer in wall-clock time, so no speed claim is made.

## Licence

MIT (see `LICENSE`).
