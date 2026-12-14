# Release checks

Local validation used Python 3.13.15 on an Apple silicon CPU with the pinned analysis packages. The archived research environments are listed separately in [environments.json](environments.json).

| Check | Observed outcome |
|---|---|
| Six unit tests | Passed for split boundaries, missing values, zero denominators, fixed model, ALA budget and weather parameters |
| Offline demo | One training epoch, 63,491 trainable parameters, 117 synthetic test origins |
| Screening plus ALA demo | Training-only ranking, 20 validation trials and finite held-out scores |
| Forward passes | M1–M6 plus all eight neural comparators returned finite four-step forecasts |
| Optimizer accounting | Each of ALA, SSA, RIME, WOA, PSO and CPO made 300 synthetic evaluations |
| Input integrity | Both local model-ready CSV files matched the archival digests. Cached meter serialization was checked separately. |
| Weather input | Conversion matched the archived weather CSV byte for byte and aligned with all 8,760 campus hours |

## Public-data training check

The local check used an already checksum-verified BDG2 extract. The full remote download was not tested. The feature ranking was regenerated from training data. The electricity M5 run used seed 42, the default early-stopping rule and a cap of 50 epochs. It selected epoch 23 and stopped at epoch 33. The selected predictors in order were hour_sin, chilledwater and hour_cos.

| Metric | Local CPU run | Archived run |
|---|---:|---:|
| Test origins | 3,482 | 3,482 |
| MAE | 4.758106 | 4.758430 |
| RMSE | 6.593173 | 6.592940 |
| R² | 0.809644 | 0.809657 |

Numerical results can vary across hardware, software versions and kernels. This check covers one seed of one fixed configuration. The entire GPU queue, weather refits and final statistical tables were not rerun during packaging.
