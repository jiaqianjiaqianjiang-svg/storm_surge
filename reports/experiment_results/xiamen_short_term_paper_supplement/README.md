# Xiamen single-station supplement

For the offline laboratory workflow, see [实验室运行.md](实验室运行.md). The single-command launcher runs tests, training, validation locking, historical evaluation and packaging under the ignored lab/ directory.

Known-future-ERA5 historical hindcasts. Work from the repository root in PowerShell with the project's Python environment, including pytest and SciPy. Use trusted local checkpoints only.

## Before training

```powershell
$project = 'projects/xiamen_short_term/short_term_forecast'
$env:PYTHONPATH = "$PWD/$project;$env:PYTHONPATH"
$data = "$project/outputs/processed/xiamen/aligned_dataset"
$out = 'reports/experiment_results/xiamen_short_term_paper_supplement'
python -m pytest "$project/tests" -q
python -m src.xiamen_forecast.paper_analysis audit
python -m src.xiamen_forecast.paper_analysis tide --data-dir $data
```

Use the laboratory Python environment with PyTorch, NumPy, SciPy, pandas, xarray and Matplotlib. The tests create temporary synthetic arrays, exercise all five models on CPU, resume, validate, predict, bootstrap and plot. Temporary results are excluded from research outputs.

Restore the formal aligned_dataset directory containing time.npy (UTC), surge.npy (m), atmosphere.npy (hourly U10, V10, MSL fields) and its sibling preparation_report.json. Check the station, variable order, 40 × 40 field and training-only calibration against the original laboratory log. The grid is a code default pending confirmation. Do not relabel an alternative dataset. The tide command only needs the first two arrays. Neither validation nor test is used for refitting UTide.

If the laboratory has the original wide 1997 table, run this first. It writes to frozen42/ independently of new training. Seven archived leads are sufficient. Without prepared observations it uses exact previous-hour matches within each lead for rises and skips event attribution.

```powershell
$old = "$project/outputs/experiments/xiamen/rolling_1997_seed42/rolling_predictions_selected_leads.csv"
python -m src.xiamen_forecast.paper_analysis analyze --frozen-csv $old --data-dir $data
```

The original schema requires forecast_origin, valid_time, lead_hours, observed_m, cnn_gru_m, cnn_gru_rollout6_m and optionally direct_mimo_m. Lead 1 verifies at forecast_origin. History ends one hour earlier. Do not merge legacy and supplement seed 42 without identical data, configuration and source provenance. The legacy checkpoints alone cannot certify this. The new checkpoint loader accepts matching supplement runs.

## Training and final evaluation

Run the smoke pass first. It uses eight windows per split under smoke/. The full commands are separate so that validation can be reviewed before test access.

```powershell
python -m src.xiamen_forecast.paper_train train --smoke --epochs 1 --model-type all --seed 42 --device cuda --data-dir $data --output-dir $out --resume
$common = @('--data-dir',$data,'--output-dir',$out,'--device','cuda','--seed','42','123','2026')
python -m src.xiamen_forecast.paper_train train @common --model-type cnn_gru --resume
python -m src.xiamen_forecast.paper_train train @common --model-type rollout --rollout-steps 6 --resume
python -m src.xiamen_forecast.paper_train train @common --model-type direct_mimo --resume
python -m src.xiamen_forecast.paper_train train @common --model-type rollout --rollout-steps 3 12 --resume
python -m src.xiamen_forecast.paper_train validate @common --model-type all
```

Use validation_1996.csv to compare the unweighted mean RMSE across seven leads and then seeds. Lock the analysis before running the next commands. Report all prespecified models. Evaluation regenerates validation and test predictions using the best validation checkpoints.

```powershell
python -m src.xiamen_forecast.paper_train evaluate @common --model-type all
python -m src.xiamen_forecast.paper_analysis analyze --data-dir $data --output-dir $out --seed 42 123 2026
python -m src.xiamen_forecast.paper_analysis figures --output-dir $out --tiff
```

Use --model-type all for a sequential matrix or the staged commands above. --epochs sets the total maximum. --batch-size overrides the default and must match on evaluation. --resume restores optimizer, AMP, Torch RNG, weights, loss history and stopping state at epoch boundaries. Omit it for a fresh output directory. Finish base training before starting dependent models. A changed base hash invalidates downstream continuation. Keep the same environment and data. Bitwise CUDA reproducibility is not guaranteed.

The base and Direct MIMO train with Adam at 0.001, batch 32, patience 8 and up to 50 epochs. Direct MIMO replaces the final scalar layer with 72 outputs and uses the initial 24 h only. Each rollout starts from the same seed-specific base, freezes its CNN and uses Adam at 0.0001 with weight decay 0.00001, batch 256, patience 5 and up to 20 epochs. Teacher forcing decreases to zero by epoch 5. Epoch zero is eligible if tuning fails to improve recursive validation MSE. Windows must be continuous through the last label. Longer horizons can reduce eligible sample counts. The recursive strategies receive additional ERA5 fields through lead 71. This comparison cannot isolate feedback from forcing availability.

At roughly 227,000 training windows the 15 fits have a cap of 480 model-epochs, about 2.29 million optimizer updates before early stopping. Benchmark one epoch per family on the laboratory GPU before estimating elapsed time. Expect about 18.8 million origin-lead rows across both years. Allow several GB beyond the prepared data. Use a separate benchmark output.

## Outputs and estimands

- rolling_ablation/ and direct_mimo/ contain seed-specific training_metadata.json, loss_history.csv, best_model.pth, last.pt and yearly metrics and wide prediction tables. New tables contain all 72 leads despite the inherited selected_leads filename.
- multi_seed/metrics.csv and summary.csv contain individual values, arithmetic means, sample SD and counts. Gain is calculated within seed before aggregation.
- bootstrap/ uses common finite origin rows per lead. It samples overlapping contiguous 24 or 72 h blocks with replacement, truncates the last draw and keeps shorter isolated runs fixed. Inspect fixed_hours and dropped. Intervals are pointwise, conditional on seed. Positive differences favor the comparator. No independent-sample inference.
- positive_extremes/ distinguishes signed and absolute P90/P95/P99 and positive continuous rise P90 per lead. Thresholds are in cm or cm/h. Event selection uses at most five observed positive maxima spaced at least seven days, with complete ±24 h observations. Time errors use the first maximum, positive for late peaks. Missing forecast windows have no peak score. Under-fraction over individual samples differs from peak_under_fraction over complete events. The event plots use fixed 72 h lead forecasts from successive origins. Dates have no cyclone attribution.
- audit/tide_residual_diagnostic/ uses continuous runs, counts excluded data and reports 1–168 h paired correlations, PSD and constituent bands. Short runs under 1024 h contribute no PSD. The archived ACF remains separate.
- figure_manifest.csv lists CSV sources, missing panels and generated files. The journal extension writes PNG and PDF at 450 dpi with optional TIFF. Use a fresh output directory when changing model sets or data. Keep local weights, raw observations, ERA5 and prediction tables outside Git.
