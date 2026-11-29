# Pre-registration: joint (multi-task) experiment

Written on 2026-11-19, after the exploratory run on GBP/USD (seeds 0, 1, 2; results in
`results/joint_exploratory/`) and **before** any confirmatory run. The commit that adds this file
fixes the hypotheses, tests and seeds below. Nothing in `run_joint.py` or in the model,
training and test code is changed after this commit.

## Design (unchanged from the exploratory run)

One model is trained on both targets at once (`run_joint.py`). An extra constant channel
identifies the task (-1: y_abs, +1: y_rv24). Three joint models are trained with the unchanged
training routine and settings: Joint_Mamba, Joint_Transformer and Joint_Hybrid (hard router,
λ as in the main experiment). Same walk-forward windows, scaling, early stopping and seed
averaging as in the single-task experiments.

## Confirmatory runs

Seeds 3, 4, 5; markets GBP/USD, EUR/USD, USD/JPY, EUR/GBP; all three windows; forecasts
averaged over seeds. Command: `python run_joint.py --asset <ASSET> --seeds 3 4 5`.
Every market and task is reported, whatever the outcome.

## Hypotheses (per market and task)

The "better" and "worse" joint single-architecture model are defined per market and task
by the full out-of-sample MSE of Joint_Mamba and Joint_Transformer.

- **J1 (task-adaptive allocation).** The Transformer usage of Joint_Hybrid is higher for
  y_rv24 than for y_abs. Descriptive, per market.
- **J2 (non-inferiority).** Joint_Hybrid is non-inferior to the better joint
  single-architecture model: one-sided non-inferiority test (HAC), margin 2% (primary) and
  0.5% (secondary), α = 0.05.
- **J3 (superiority over the worse model).** Joint_Hybrid has a significantly lower MSE than
  the worse joint single-architecture model: two-sided DM test (HAC, HLN), Holm-corrected
  within task (family = all comparisons in `J2_tests.csv` for that task), α = 0.05.
- **J4 (worst-case regret).** Over the two tasks, Joint_Hybrid has a lower worst-case regret
  (relative to the better joint single-architecture model of each task) than both
  Joint_Mamba and Joint_Transformer. Descriptive, per market.

Secondary (no directional hypothesis): Joint_Hybrid vs the single-task Mamba, Transformer
and hybrid (same seeds), reported in `J2_tests.csv`.

## Counting

The number of (market, task) cases in which J2 and J3 hold, and the number of markets in
which J1 and J4 hold, are reported. Failures are reported in the same way as successes.
