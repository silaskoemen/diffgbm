# Robustness summary

Source: `benchmarks/results/tuning/eval/*.jsonl` (665 fold-level rows). Each displayed value first averages folds 1--5 within each dataset/model family, then averages over datasets unless stated otherwise. rel-CRPS is normalized by the best displayed family on each dataset.

## Aggregate metrics with dataset standard errors

| Model | CRPSS | SE | rel-CRPS | SE | q-MACE | \|cE\|@90 | \|cE\|@95 | PIT pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DiffGBM (score-flex) | 0.699 | 0.079 | 1.135 | 0.061 | 0.038 | 0.046 | 0.037 | 0.36 |
| DiffGBM-FM | 0.678 | 0.085 | 1.222 | 0.082 | 0.029 | 0.021 | 0.017 | 0.64 |
| Treeffuser (published) | 0.671 | 0.084 | 1.280 | 0.072 | 0.049 | 0.044 | 0.026 | 0.30 |
| QRF | 0.690 | 0.073 | 1.306 | 0.113 | 0.086 | 0.061 | 0.047 | 0.36 |
| CatBoost-unc. | 0.637 | 0.088 | 1.540 | 0.143 | 0.043 | 0.069 | 0.056 | 0.32 |
| iBUG | 0.651 | 0.081 | 1.560 | 0.173 | 0.071 | 0.051 | 0.064 | 0.38 |
| QReg-LightGBM | 0.668 | 0.078 | 1.569 | 0.284 | 0.034 | 0.044 | 0.044 | 0.34 |
| CARD-style diffusion | 0.638 | 0.089 | 1.643 | 0.281 | 0.048 | 0.058 | 0.045 | 0.26 |
| Deep ensemble | 0.654 | 0.081 | 1.668 | 0.224 | 0.051 | 0.036 | 0.021 | 0.24 |
| NGBoost | 0.582 | 0.093 | 1.794 | 0.259 | 0.052 | 0.115 | 0.103 | 0.20 |

## Mean ranks across datasets

| Model | CRPS rank | CRPSS rank | \|cE\|@95 rank |
|---|---:|---:|---:|
| DiffGBM (score-flex) | 2.30 | 2.30 | 5.30 |
| DiffGBM-FM | 3.70 | 3.70 | 2.50 |
| QRF | 4.30 | 4.30 | 5.20 |
| QReg-LightGBM | 4.60 | 4.50 | 6.20 |
| Treeffuser (published) | 4.80 | 4.90 | 4.10 |
| Deep ensemble | 6.60 | 6.60 | 3.30 |
| iBUG | 6.60 | 6.60 | 6.90 |
| CatBoost-unc. | 6.70 | 6.70 | 7.10 |
| NGBoost | 7.60 | 7.60 | 8.30 |
| CARD-style diffusion | 7.80 | 7.80 | 6.10 |

## Friedman and Nemenyi rank diagnostic

Friedman test on per-dataset CRPS ranks over 10 families and 10 datasets: chi^2=32.49, p=0.000. Nemenyi critical difference at alpha=0.05: 4.28 mean-rank points.

| Pair | mean-rank gap |
|---|---:|
| DiffGBM (score-flex) vs CatBoost-unc. | 4.40 |
| DiffGBM (score-flex) vs NGBoost | 5.30 |
| DiffGBM (score-flex) vs Deep ensemble | 4.30 |
| DiffGBM (score-flex) vs iBUG | 4.30 |
| DiffGBM (score-flex) vs CARD-style diffusion | 5.50 |

## Paired Wilcoxon tests for DiffGBM headline rows

| Pair | Alt. | left wins | right wins | median delta CRPS | W | p |
|---|---|---:|---:|---:|---:|---:|
| score-flex vs published | less | 10 | 0 | -0.0406 | 0.0 | 0.001 |
| FM vs published | less | 6 | 4 | -0.0145 | 15.0 | 0.116 |
| score-flex vs FM | two-sided | 8 | 2 | -0.0149 | 14.0 | 0.193 |

## Per-dataset winners

| Dataset | Raw-CRPS winner | CRPS | DiffGBM CRPSS winner | CRPSS |
|---|---|---:|---|---:|
| california_housing | DiffGBM (score-flex) | 0.190435 | DiffGBM (score-flex) | 0.698 |
| concrete | DiffGBM-FM | 2.18247 | DiffGBM-FM | 0.768 |
| diabetes | Deep ensemble | 31.2506 | DiffGBM (score-flex) | 0.241 |
| energy | DiffGBM (score-flex) | 0.198761 | DiffGBM (score-flex) | 0.965 |
| kin8nm | Deep ensemble | 0.0366765 | DiffGBM (score-flex) | 0.627 |
| naval | DiffGBM (score-flex) | 0.000128857 | DiffGBM (score-flex) | 0.970 |
| power_plant | DiffGBM (score-flex) | 1.47479 | DiffGBM (score-flex) | 0.849 |
| protein | QRF | 1.39906 | DiffGBM (score-flex) | 0.539 |
| wine | QRF | 0.246493 | DiffGBM (score-flex) | 0.395 |
| yacht | DiffGBM-FM | 0.278806 | DiffGBM-FM | 0.962 |

Raw-CRPS winner counts:
- DiffGBM (score-flex): 4
- Deep ensemble: 2
- DiffGBM-FM: 2
- QRF: 2

## Dataset-size groups

| Group | n datasets | Model | CRPSS | rel-CRPS |
|---|---:|---|---:|---:|
| small | 4 | Treeffuser (published) | 0.701 | 1.297 |
| small | 4 | DiffGBM (score-flex) | 0.728 | 1.144 |
| small | 4 | DiffGBM-FM | 0.731 | 1.045 |
| small | 4 | QReg-LightGBM | 0.711 | 1.791 |
| small | 4 | QRF | 0.729 | 1.297 |
| small | 4 | CatBoost-unc. | 0.722 | 1.347 |
| small | 4 | NGBoost | 0.718 | 1.177 |
| small | 4 | Deep ensemble | 0.692 | 2.011 |
| small | 4 | iBUG | 0.701 | 1.468 |
| small | 4 | CARD-style diffusion | 0.650 | 2.175 |
| medium | 4 | Treeffuser (published) | 0.680 | 1.335 |
| medium | 4 | DiffGBM (score-flex) | 0.710 | 1.164 |
| medium | 4 | DiffGBM-FM | 0.677 | 1.423 |
| medium | 4 | QReg-LightGBM | 0.665 | 1.558 |
| medium | 4 | QRF | 0.687 | 1.426 |
| medium | 4 | CatBoost-unc. | 0.612 | 1.834 |
| medium | 4 | NGBoost | 0.501 | 2.579 |
| medium | 4 | Deep ensemble | 0.672 | 1.521 |
| medium | 4 | iBUG | 0.638 | 1.836 |
| medium | 4 | CARD-style diffusion | 0.667 | 1.305 |
| large | 2 | Treeffuser (published) | 0.591 | 1.135 |
| large | 2 | DiffGBM (score-flex) | 0.619 | 1.060 |
| large | 2 | DiffGBM-FM | 0.575 | 1.176 |
| large | 2 | QReg-LightGBM | 0.587 | 1.149 |
| large | 2 | QRF | 0.618 | 1.083 |
| large | 2 | CatBoost-unc. | 0.518 | 1.337 |
| large | 2 | NGBoost | 0.471 | 1.457 |
| large | 2 | Deep ensemble | 0.542 | 1.278 |
| large | 2 | iBUG | 0.574 | 1.191 |
| large | 2 | CARD-style diffusion | 0.555 | 1.253 |

## Interpretation notes

- Suite: 10 datasets, 10 displayed families.
- Best mean CRPS rank: DiffGBM (score-flex) at 2.30.
- Best cross-dataset rel-CRPS: DiffGBM (score-flex) at 1.135, ahead of DiffGBM-FM by 0.087, against a dataset standard error of 0.061.
- Raw-CRPS winners: DiffGBM (score-flex) 4, Deep ensemble 2, QRF 2, DiffGBM-FM 2.
- Best PIT pass rate: DiffGBM-FM at 0.64; lowest |cE|@95: DiffGBM-FM at 0.017.
- By size group, leading rel-CRPS: small (n=4): DiffGBM-FM at rel-CRPS 1.045; medium (n=4): DiffGBM (score-flex) at rel-CRPS 1.164; large (n=2): DiffGBM (score-flex) at rel-CRPS 1.060.
- Friedman/Nemenyi is a rank robustness check; at 10 datasets it is supporting context, not a headline significance claim. Effect sizes and intervals for the headline and competitor comparisons are in `bootstrap_ci.md`.

## `ct_slices` grouped-split case study

Not available: no evaluation under `benchmarks/results/ct_slices_case_study/eval`. The random-split `ct_slices` rows in the main evaluation directory split patients across the train/test boundary and are deliberately not reported here.
