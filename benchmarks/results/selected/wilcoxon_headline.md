# Paired Wilcoxon signed-rank tests on headline CRPS

Source: `benchmarks/results/tuning/eval/*.jsonl`. Each family's CRPS is averaged over 5 evaluation folds per dataset; the paired test runs across the 10-dataset suite (n=10). Lower CRPS is better, so a negative signed difference favours the left-hand family.

`ct_slices` is excluded: its rows are patient-grouped, and it is reported separately as a grouped-split case study.

The signed-rank test uses only the signs and rank order of the per-dataset differences. Effect sizes and confidence intervals for the same comparisons are in `bootstrap_ci.md`.

## Headline comparisons

Pre-specified; not multiplicity-adjusted.

| Pair | Alt. | n | a-wins | b-wins | ties | median Δ | W | p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DiffGBM (score-flex) vs Treeffuser (published) | less | 10 | 10 | 0 | 0 | -0.0406 | 0.0 | 9.77e-04 |
| DiffGBM-FM vs Treeffuser (published) | less | 10 | 6 | 4 | 0 | -0.0145 | 15.0 | 0.116 |
| DiffGBM (score-flex) vs DiffGBM-FM | two-sided | 10 | 8 | 2 | 0 | -0.0149 | 14.0 | 0.193 |

## Competitor comparisons

Two-sided, Holm-adjusted across the 7 comparisons in this block.

| Pair | n | a-wins | b-wins | ties | median Δ | W | p | p (Holm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DiffGBM (score-flex) vs QReg-LightGBM | 10 | 8 | 2 | 0 | -0.0280 | 16.0 | 0.275 | 0.551 |
| DiffGBM (score-flex) vs QRF | 10 | 7 | 3 | 0 | -0.0259 | 21.0 | 0.557 | 0.557 |
| DiffGBM (score-flex) vs CatBoost-unc. | 10 | 9 | 1 | 0 | -0.0735 | 10.0 | 0.084 | 0.336 |
| DiffGBM (score-flex) vs NGBoost | 10 | 9 | 1 | 0 | -0.0734 | 5.0 | 0.020 | 0.117 |
| DiffGBM (score-flex) vs Deep ensemble | 10 | 8 | 2 | 0 | -0.1816 | 12.0 | 0.131 | 0.393 |
| DiffGBM (score-flex) vs iBUG | 10 | 9 | 1 | 0 | -0.0691 | 6.0 | 0.027 | 0.137 |
| DiffGBM (score-flex) vs CARD-style diffusion | 10 | 9 | 1 | 0 | -0.1579 | 2.0 | 0.006 | 0.041 |

## Per-dataset mean CRPS (5-fold average)

| dataset | Treeffuser (published) | DiffGBM (score-flex) | DiffGBM-FM | QReg-LightGBM | QRF | CatBoost-unc. | NGBoost | Deep ensemble | iBUG | CARD-style diffusion |
|---|---|---|---|---|---|---|---|---|---|---|
| california_housing | 0.2003 | 0.1904 | 0.2051 | 0.2088 | 0.2221 | 0.2369 | 0.2424 | 0.2356 | 0.2219 | 0.2453 |
| concrete | 2.7126 | 2.2702 | 2.1825 | 2.2068 | 2.5462 | 2.5580 | 2.6456 | 3.1136 | 2.9813 | 3.3669 |
| diabetes | 36.0370 | 33.9772 | 34.5457 | 32.8518 | 31.5399 | 32.5727 | 34.0985 | 31.2506 | 33.8603 | 36.8289 |
| energy | 0.2364 | 0.1988 | 0.2138 | 0.2364 | 0.2687 | 0.3053 | 0.2288 | 0.6264 | 0.3259 | 0.3778 |
| kin8nm | 0.0652 | 0.0560 | 0.0586 | 0.0625 | 0.0761 | 0.0698 | 0.0933 | 0.0367 | 0.0719 | 0.0401 |
| naval | 0.0002 | 0.0001 | 0.0002 | 0.0003 | 0.0002 | 0.0003 | 0.0004 | 0.0003 | 0.0004 | 0.0002 |
| power_plant | 1.6295 | 1.4748 | 1.5660 | 1.5903 | 1.5985 | 1.9350 | 4.5612 | 2.0654 | 1.7651 | 2.0696 |
| protein | 1.7036 | 1.5678 | 1.7834 | 1.6824 | 1.3991 | 2.0001 | 2.2949 | 1.8454 | 1.7036 | 1.7046 |
| wine | 0.2942 | 0.2778 | 0.3173 | 0.3192 | 0.2465 | 0.3715 | 0.3727 | 0.3633 | 0.3223 | 0.3756 |
| yacht | 0.4474 | 0.4037 | 0.2788 | 1.0907 | 0.4627 | 0.4570 | 0.3500 | 0.6879 | 0.4974 | 1.1371 |

## Per-dataset signed differences, headline pairs

### DiffGBM (score-flex) vs Treeffuser (published) (alt=less)

| dataset | Δ CRPS |
|---|---:|
| california_housing | -0.0099 |
| concrete | -0.4424 |
| diabetes | -2.0598 |
| energy | -0.0376 |
| kin8nm | -0.0092 |
| naval | -0.0000 |
| power_plant | -0.1547 |
| protein | -0.1359 |
| wine | -0.0164 |
| yacht | -0.0436 |

### DiffGBM-FM vs Treeffuser (published) (alt=less)

| dataset | Δ CRPS |
|---|---:|
| california_housing | +0.0048 |
| concrete | -0.5302 |
| diabetes | -1.4912 |
| energy | -0.0225 |
| kin8nm | -0.0066 |
| naval | +0.0001 |
| power_plant | -0.0636 |
| protein | +0.0797 |
| wine | +0.0231 |
| yacht | -0.1685 |

### DiffGBM (score-flex) vs DiffGBM-FM (alt=two-sided)

| dataset | Δ CRPS |
|---|---:|
| california_housing | -0.0147 |
| concrete | +0.0877 |
| diabetes | -0.5685 |
| energy | -0.0151 |
| kin8nm | -0.0026 |
| naval | -0.0001 |
| power_plant | -0.0912 |
| protein | -0.2156 |
| wine | -0.0395 |
| yacht | +0.1249 |
