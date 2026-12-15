# Changelog

## v1.0.1 (2026-12)

Additional analyses for the manuscript revision. No dataset value, model output or v1.0.0 table changed.

- Added `scripts/revision_analysis.py` and its outputs in `results/revision_v4/` (SI Tables S4–S8):
  - masked residual chi vs. total masked ln gamma (with combinatorial term) and vs. unmasked residual chi;
  - number of distinct predicted chi values and exact match with training-set chi;
  - permutation test (10,000 repetitions) of rows predicted wrongly by XGBoost, Qwen2.5-7B and Qwen2.5-32B;
  - residual correlation between XGBoost and Qwen models and MAE of a simple average;
  - QLoRA training time per fold from the trainer logs.
- Added `scripts/plot_figure_s1.py` (`figures/figS1_chi_vs_total.png`) and `scripts/time_xgboost.py` (cost table).
- `evaluate.py` now also runs the revision analyses (`--skip_revision` to turn off).
- README: corrected the "discrete chi" finding (limited set of output levels, not copying of training values), added shared-error and residual-correlation findings, and documented the Qwen2.5-32B LoRA adapters archived on Zenodo.

## v1.0.0

Initial release: 2,100-row COSMO-RS dataset, XGBoost and QLoRA LLM results, manuscript tables and figures.
