# Frozen hindcast audit

The station audit identifies 1970–1995 training. Exact training target endpoints and run-time scaler, grid and UTide provenance require the preparation report and checkpoints. prepare_xiamen passes a 1995 cutoff to separate_tide. build_year_datasets fits moments only on training positions. The legacy base trainer loads a test split but selects on validation. The supplement separates evaluation.

The 1997 rolling JSON retains a misleading validation_year=1997 field. Its split is test. The copied rollout record describes 1996 validation. The 24 h input concatenates each hourly CNN embedding with standardized surge before the GRU. Fine-tuning freezes the CNN, decays teacher forcing over five epochs and selects by recursive validation MSE. Lead 1 verifies at the labelled origin. Later windows use predictions and known ERA5. One-step and common-origin samples differ.

No origin tables, weights or full base history in the compact archives. Do not pool archived and retrained seed 42. Rolling RMSE checks against the summary and wide table (0.000501 cm rounding tolerance):

No discrepancies detected.