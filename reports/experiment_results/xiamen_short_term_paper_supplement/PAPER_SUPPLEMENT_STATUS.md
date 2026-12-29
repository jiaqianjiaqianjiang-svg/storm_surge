# Xiamen paper supplement status

## Completed on frozen data

The audit checked both seed-42 archives against their rolling metadata, long CSV, wide table and rounded RMSE summary. No rolling RMSE discrepancy was detected. See audit/existing_experiment_inventory.csv, data_split_audit.json, model_config_audit.json and paper_gap_report.md. The archived 1997 metadata labels the split as test despite a legacy validation_year field. Training years 1970–1995 come from the station audit. Exact usable training endpoints, the actual grid, UTide constants and scaler state still require laboratory records. Code inspection supports a 1995 cutoff and train-only scaling.

Validation spans 1996-01-01 00 UTC to 1996-12-31 23 UTC, with 8,713 common origins. Independent evaluation spans 1997-01-01 00 UTC to 1997-12-31 15 UTC, with 8,681 common origins. These are historical hindcasts conditional on known future ERA5 forcing.

| 1997 lead (h) | CNN-GRU RMSE (cm) | Rollout-6 RMSE (cm) | Reduction (%) |
|---:|---:|---:|---:|
|1|3.484|3.461|0.66|
|3|6.407|6.079|5.12|
|6|6.789|6.362|6.29|
|12|7.108|6.566|7.63|
|24|7.932|7.106|10.41|
|48|10.118|8.670|14.31|
|72|12.139|10.003|17.60|

At 72 h the validation RMSE fell from 11.992 to 9.846 cm. On the test set the absolute P95 subset (435 samples) fell from 19.641 to 17.319 cm and the rapid-rise subset (430 samples) from 15.158 to 11.699 cm. These archived subsets do not establish performance on positive high surges. The point estimates suggest a larger benefit at longer leads. They cannot establish significance, the optimal training horizon or seed stability. Sources are audit/frozen.csv and audit/frozen_gain.csv.

The archived 1997 ACF rebounds between 6 and 12 h. See audit/tide_residual_diagnostic/archived_note.md. No second filter, tidal recalibration or cyclone attribution was performed. Figures frozen and archive_acf are available in figures/ as PNG and PDF. Eight additional panel groups remain pending in figure_manifest.csv.

## Implemented and smoke-tested

All 39 Xiamen tests passed, including eleven new cases. CPU synthetic tests exercised all five models, epoch continuation, validation without 1997, recursive feedback, simultaneous 72-output prediction, per-origin exports, paired bootstrap, gap handling, extreme masks, event separation, spectral recovery and journal rendering. The laboratory launcher was tested with a single synthetic seed through the validation lock and ZIP export. The local CUDA check stopped on missing prepared inputs as expected. Synthetic results are temporary test fixtures. See [实验室运行.md](实验室运行.md) for offline execution.

## Implemented but not run on formal inputs

| Task | Destination | Blocker |
|---|---|---|
| Two-year PSD, ACF and quality checks | audit/tide_residual_diagnostic/ | Missing time.npy and surge.npy |
| Base and Rollout-3/6/12 comparison | rolling_ablation/ | Missing aligned arrays and preparation report |
| Direct 72 h model | direct_mimo/ | Same prepared data needed |
| Three seeds and dispersion | multi_seed/ | No comparable matrix of trained weights |
| Paired 24/72 h bootstrap | bootstrap/ or frozen42/bootstrap/ | No per-origin predictions in the frozen archive |
| Positive extremes and independent peaks | positive_extremes/ | Missing predictions and hourly observations |

No new formal training or test inference has run. The original base and Rollout-6 weights, complete base history, preparation report and per-origin CSVs were unavailable at the checked paths. The H-drive paths from metadata were inaccessible here. The F-drive raw input location was not mounted. The archived rollout history and metadata remain available. No equivalence claim is made for a newly trained seed 42.

## Resources and next run

CUDA was detected with PyTorch 2.11.0+cu128 and an RTX 3060, about 9.3 GiB GPU memory free at inspection. D and E had approximately 296 and 334 GiB free. No job was blocked solely by demonstrated resource exhaustion. The 15-fit matrix was not launched. See README.md for staged commands, local paths, workload estimates and validation protocol. The frozen archives and pre-existing untracked files were left unchanged.
