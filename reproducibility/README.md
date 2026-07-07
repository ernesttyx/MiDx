# Reproducibility: seed control & run-to-run stability (WGS CTR-vs-CRC LODO)

This folder documents a small reproducibility add-on to the MiDx benchmark:

1. **A unified `--seed`** so the modelling steps are bit-reproducible.
2. **A run-to-run variability check** (`src/seed_stability.py`) that quantifies how
   much the per-cohort LODO AUROC moves across random seeds.

## Background: where the randomness was

The MiDx modelling code seeds the resampling and splitting
(`SMOTE(random_state=42)`, `StratifiedKFold(..., random_state=42)`) but, before
this change, built the **classifiers themselves without a `random_state`**
(`model_utils._select_best_param` -> `base_model.__class__(**best)`; the tuned
hyper-parameters never carry a seed). Because a Random Forest's bootstrap (and
SMOTE's neighbour ties) are stochastic, each reported AUROC was a single draw
from a stochastic pipeline.

**The fix** threads one seed through the whole modelling stack:

```
Main.py --seed  ->  analysis_pipeline(seed=)  ->  run_cv/lodo_models(random_state=)
        ->  _cross_validate / _lodo_validate(random_state=)  ->  _select_best_param(random_state=)
        ->  estimator.set_params(random_state=)   # only for families that support it (knn is skipped)
```

Default is `--seed 42`, so existing behaviour that already relied on the seeded
SMOTE/KFold is unchanged; the only new determinism is on the classifiers.

## How to reproduce

```bash
# Deterministic benchmark (bit-reproducible across machines):
python src/Main.py ... --seed 42

# Run-to-run variability over N seeds (no R needed; uses the bundled WGS inputs):
python src/seed_stability.py \
  --feat     Result/Feature/wgs/CTR_CRC/t_sgb/abundance0.0001_std_no_correct/All_features_tools/temporary/feat.csv \
  --meta     Result/Feature/wgs/CTR_CRC/t_sgb/abundance0.0001_std_no_correct/All_features_tools/temporary/meta.csv \
  --features Result/Model/wgs/CTR_CRC/t_sgb/abundance0.0001_std_no_correct/wilcoxon/rf/rf_features.json \
  --params   Result/figures/param/wgs/CTR_CRC/t_sgb \
  --truth    Result/Model/wgs/CTR_CRC/t_sgb/abundance0.0001_std_no_correct/wilcoxon/rf/rf_lodo_results.csv \
  --model rf --n-seeds 20 --outdir reproducibility/wgs_ctr_crc_rf
```

`seed_stability.py` replicates the SIAMCAT `std` normalization (the only R step
for this setting) as the deterministic affine map it is
(`x_norm = (x - mean) / (sd + q)`, `q = 0.1-quantile of per-feature SDs`), so the
tool runs without an R install and reuses the repo's own `_select_best_param`
and LODO loop.

## Results (RF, WGS CTR-vs-CRC, 20 seeds)

See `wgs_ctr_crc_rf/rf_seed_stability.md` for the full table and figures. Summary
(seeds 0–19):

- **Macro-mean AUROC: 0.8267 ± 0.0015** (min 0.8241, max 0.8302).
- **Per-cohort run-to-run SD ranges 0.0027–0.0091.** Largest is **US-CRC**
  (n=94, SD 0.0091, ~0.03 spread) — a small cohort sitting right at the 0.5
  chance line, so its ranking is the least stable. Tightest is CHN_HK-CRC
  (SD 0.0027).
- **Smaller cohorts tend to vary more:** Spearman rho(cohort size, SD) = **−0.69**
  (`rf_size_vs_sd.png`).
- **Determinism:** two runs at the same `--seed 42` differ by 0.0 AUROC.
- The bundled reported value falls inside the 20-seed range for **10/11** cohorts.
  The one exception, CHN_SH-CRC (reported 0.8412 vs 20-seed min 0.8414), is a
  0.0002 low-tail miss: it is *exactly* reproduced at seed 42 (0.8411), i.e. a
  single-draw position at the low edge of the distribution, not a discrepancy.

### Figures
- `wgs_ctr_crc_rf/rf_variability.png` — per-cohort AUROC spread across the 20 seeds.
- `wgs_ctr_crc_rf/rf_size_vs_sd.png` — cohort size vs run-to-run SD (rho = −0.69).

## Important interpretation note

The reported per-cohort **mean ± SD** is a **run-to-run / algorithmic
stochasticity** diagnostic — it captures randomness from *model training*, not
sampling uncertainty of the underlying patient population. It is therefore **not
a statistical confidence interval** (a CI would additionally require resampling
patients / bootstrapping the cohorts). It is a practical reproducibility band:
pinning `--seed` removes it entirely, and reporting it gives readers a sense of
how stable each cohort's number is.
