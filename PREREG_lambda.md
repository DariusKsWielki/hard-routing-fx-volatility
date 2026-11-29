# Pre-registration: attention-usage penalty λ on the 24-hour target (four currency pairs)

Written and committed before any of the runs below were started.

## Motivation
With λ = 0 the hybrid routes 97–100% of the 24-hour inputs to the Transformer, so it costs almost as
much as the Transformer. The penalty λ·mean(g_T) (already implemented, `Hybrid_l<λ>`; grid
`C.LAMBDA_GRID = [0.001, 0.003, 0.01]`, fixed during the exploratory phase) trades accuracy for cost.
This analysis measures that trade-off on all four markets with the confirmatory seeds.

## What was already seen (disclosed)
Exploratory seeds 0–2 on GBP/USD only (results/exploratory/7_mse_full_oos_and_usage.csv): for the 24-hour
target the Transformer usage was 95.5% (λ=0), 94.3% (0.001), 90.3% (0.003) and 51.2% (0.01), with the MSE
changing by −0.2%, −0.4% and +0.9% relative to λ=0. No confirmatory-seed or other-market λ result has been seen.

## Design (fixed)
- Markets: GBPUSD, EURUSD, USDJPY, EURGBP. Target: rv24 only. Seeds 3, 4, 5. Three walk-forward windows.
- Models trained: Hybrid_l0.001, Hybrid_l0.003, Hybrid_l0.01 (everything else unchanged).
  Mamba, Transformer and Hybrid (λ=0) are taken from the existing cached forecasts (not retrained).
- Output: results/<ASSET>/lambda (GBPUSD: results/lambda). Existing result files are not modified.
- Seed-averaged forecasts, out-of-sample MSE on the standardised target, as in the main analysis.

## Hypotheses (per market; Holm correction over the 3 λ values within each hypothesis and market)
- L1 (cost dial): the Transformer usage decreases monotonically in λ (0 > 0.001 > 0.003 > 0.01). Descriptive
  check, no test.
- L2 (accuracy preserved): at each λ the penalised hybrid is non-inferior to the Transformer (the better
  expert on all four markets) within a 2% MSE margin (one-sided NI test, HAC/HLN as in H2); 0.5% reported as a
  secondary margin.
- L3 (still better than the worse expert): at each λ the penalised hybrid is significantly more accurate than
  Mamba (two-sided DM test, HAC/HLN as in H3).

## Reported for every market and λ (no selection of a "best" λ)
Transformer usage, expected MFLOP at L = 48 (router + (1−p)·Mamba + p·Transformer, from make_flops),
relative MSE and DM p-values vs Transformer, Mamba, expert averaging and the unpenalised hybrid.
The result is presented as a cost–accuracy frontier. All values are reported whether or not the hypotheses hold.
