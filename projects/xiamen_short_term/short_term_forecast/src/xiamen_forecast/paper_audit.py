"""Audit only the two frozen Xiamen archives and their station ACF."""

import json

import numpy as np
import pandas as pd

from .paper_train import BASE, DATA, MODELS, ROOT


def audit(root):
    out = root / "audit"
    out.mkdir(exist_ok=True, parents=True)
    splits = {}
    inventory = []
    rows = []
    issues = []
    for year in (1996, 1997):
        src = ROOT / f"xiamen_short_term_{year}_seed42"
        for path in sorted(src.rglob("*")):
            if path.is_file():
                inventory.append(
                    dict(
                        year=year,
                        file=path.relative_to(src).as_posix(),
                        bytes=path.stat().st_size,
                    )
                )
        meta = json.loads(
            (src / "rolling_experiment_metadata.json").read_text(encoding="utf8")
        )
        splits[year] = {
            k: meta[k]
            for k in (
                "loaded_time_min",
                "loaded_time_max",
                "first_origin",
                "last_origin",
                "common_origin_count",
                "latest_verification_time",
            )
        }
        splits[year]["split"] = meta.get("split", "validation")
        table = pd.read_csv(src / "rolling_metrics_long.csv")
        summary = (
            (src / "RESULTS_SUMMARY.md")
            .read_text(encoding="utf8")
            .split("## Recursive RMSE")[1]
            .split("##")[0]
        )
        wide = pd.read_csv(src / "rolling_rmse_table.csv").set_index("lead_hours")
        for line in summary.splitlines():
            cells = [v.strip() for v in line.strip("|").split("|")]
            if not cells[0].isdigit():
                continue
            lead = int(cells[0])
            for model, value in zip(wide.columns, cells[1:]):
                if model == "valid_samples":
                    continue
                actual = table[
                    (table.model == model) & (table.lead_hours == lead)
                ].iloc[0]
                if (
                    abs(actual.rmse_cm - float(value)) > 0.000501
                    or not np.isclose(actual.rmse_cm, wide.loc[lead, model])
                    or actual.n != meta["common_origin_count"]
                ):
                    issues.append(
                        f"{year} {model} {lead} h: CSV {actual.rmse_cm}, report {value}"
                    )
        rows.append(table[table.model.isin(MODELS[:2])].assign(year=year))
        for path in [
            DATA / "time.npy",
            DATA / "atmosphere.npy",
            DATA / "surge.npy",
            DATA.parent / "preparation_report.json",
            *[
                DATA.parents[3] / "models/xiamen/formal_seed42" / m / "best_model.pth"
                for m in MODELS[:2]
            ],
            DATA.parents[2]
            / f"experiments/xiamen/rolling_{year}_seed42/rolling_predictions_selected_leads.csv",
        ]:
            inventory.append(
                dict(
                    year=year,
                    file=path.relative_to(DATA.parents[3]).as_posix(),
                    bytes=path.stat().st_size if path.is_file() else "missing",
                )
            )
    pd.DataFrame(inventory).to_csv(
        out / "existing_experiment_inventory.csv", index=False
    )
    df = pd.concat(rows)
    df.to_csv(out / "frozen.csv", index=False)
    pivot = df.pivot(index=["year", "lead_hours"], columns="model", values="rmse_cm")
    pivot["gain_percent"] = 100 * (1 - pivot[MODELS[1]] / pivot[BASE])
    pivot.to_csv(out / "frozen_gain.csv")
    acf = pd.read_csv(ROOT / "station_mechanism_xiamen_1997/station_acf_full.csv")
    diag = out / "tide_residual_diagnostic"
    diag.mkdir(exist_ok=True)
    acf[acf.station == "Xiamen"].assign(year=1997).to_csv(
        diag / "archived_acf.csv", index=False
    )
    cfg = json.loads(
        (src / "rollout_training_metadata.json").read_text(encoding="utf8")
    )
    cfg.pop("base_checkpoint")
    cfg.update(
        seed=42,
        input_steps=meta["input_steps"],
        leads=meta["leads_hours"],
        future_era5=meta["future_era5"],
        future_surge_input=meta["future_observed_surge_used_as_model_input"],
        torch=meta["torch_version"],
        code_defaults_only=dict(
            grid=[40, 40],
            degrees=10,
            variables=["U10", "V10", "MSL"],
            gru_hidden=96,
            cnn_features=64,
        ),
    )
    for name, obj in [
        (
            "data_split",
            dict(
                train_years_from_station_audit=[1970, 1995],
                exact_training_targets=None,
                utide_cutoff_code_default="1995-12-31T23:00Z",
                scaler_fit_code="training years only",
                runtime_verified=False,
                evaluation=splits,
            ),
        ),
        ("model_config", cfg),
    ]:
        (out / f"{name}_audit.json").write_text(
            json.dumps(obj, indent=2), encoding="utf8"
        )
    (out / "paper_gap_report.md").write_text(
        """# Frozen hindcast audit

The station audit identifies 1970–1995 training. Exact training target endpoints and run-time scaler, grid and UTide provenance require the preparation report and checkpoints. prepare_xiamen passes a 1995 cutoff to separate_tide. build_year_datasets fits moments only on training positions. The legacy base trainer loads a test split but selects on validation. The supplement separates evaluation.

The 1997 rolling JSON retains a misleading validation_year=1997 field. Its split is test. The copied rollout record describes 1996 validation. The 24 h input concatenates each hourly CNN embedding with standardized surge before the GRU. Fine-tuning freezes the CNN, decays teacher forcing over five epochs and selects by recursive validation MSE. Lead 1 verifies at the labelled origin. Later windows use predictions and known ERA5. One-step and common-origin samples differ.

No origin tables, weights or full base history in the compact archives. Do not pool archived and retrained seed 42. Rolling RMSE checks against the summary and wide table (0.000501 cm rounding tolerance):

"""
        + ("\n".join(issues) or "No discrepancies detected."),
        encoding="utf8",
    )
    (diag / "archived_note.md").write_text(
        """# Archived Xiamen ACF

In 1997 the archived correlation rises from 0.329 at 6 h to 0.755 at 12 h. A roughly 12 h oscillation reverses phase near 6 h and returns near 12 h. This is compatible with residual semidiurnal variability, but cannot identify its source. The archived pair counts are retained as supplied. Raw hourly data are needed to verify continuity, compare PSDs and separate meteorological periodicity from tidal leakage. No filtering or refitting.
""",
        encoding="utf8",
    )
