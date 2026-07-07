# Seed-stability of the MiDx WGS CTR-vs-CRC LODO benchmark (RF)

- Seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
- Macro-mean AUROC over 20 seeds: **0.8267 ± 0.0015** (min 0.8241, max 0.8302).
- Largest per-cohort run-to-run SD: **0.0091** (US-CRC, n=94); smallest: 0.0027 (CHN_HK-CRC).
- Cohort size vs SD: Spearman rho = **-0.69** (negative => smaller cohorts show larger run-to-run variation).
- Determinism check: two runs at the same `--seed 42` (fix on) differ by **0.0e+00** AUROC => bit-reproducible.

## Per-cohort AUROC mean ± SD (sorted by cohort size)

| cohort | n | mean | SD | min | max | reported | in range |
|---|---|---|---|---|---|---|---|
| IND-CRC | 54 | 0.9569 | 0.0055 | 0.9465 | 0.9657 | 0.9561 | ✓ |
| DE-CRC | 72 | 0.8742 | 0.0061 | 0.8652 | 0.8858 | 0.8663 | ✓ |
| CHN_SH-CRC-2 | 73 | 0.9163 | 0.0052 | 0.9083 | 0.9271 | 0.9240 | ✓ |
| US-CRC | 94 | 0.5187 | 0.0091 | 0.5023 | 0.5322 | 0.5168 | ✓ |
| ITA-CRC | 103 | 0.8258 | 0.0061 | 0.8167 | 0.8352 | 0.8235 | ✓ |
| AT-CRC | 104 | 0.8856 | 0.0055 | 0.8759 | 0.8932 | 0.8876 | ✓ |
| CHN_HK-CRC | 128 | 0.8809 | 0.0027 | 0.8737 | 0.8843 | 0.8795 | ✓ |
| FR-CRC | 151 | 0.7908 | 0.0035 | 0.7843 | 0.7972 | 0.7870 | ✓ |
| CHN_SH-CRC | 162 | 0.8494 | 0.0033 | 0.8414 | 0.8539 | 0.8412 | ✗ |
| CHN_SH-CRC-3 | 195 | 0.8215 | 0.0047 | 0.8110 | 0.8290 | 0.8228 | ✓ |
| JPN-CRC | 349 | 0.7740 | 0.0028 | 0.7694 | 0.7809 | 0.7743 | ✓ |

## Interpretation

This SD reflects **algorithmic run-to-run randomness** from model training (forest bootstrap, SMOTE neighbour selection), *not* a statistical confidence interval — the latter would require resampling the underlying patient population. It is a reproducibility diagnostic: pinning `--seed` removes it entirely (determinism check above), and reporting mean ± SD over seeds gives readers a run-to-run stability band. Smaller cohorts tend to vary more (Spearman rho below), and the widest band here is the small, near-chance US-CRC cohort (n=94, AUROC ~0.5), which is the least stable to rank.