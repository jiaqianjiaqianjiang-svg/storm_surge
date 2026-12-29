"""Analyze frozen summaries, prepared residuals or wide per-origin hindcasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..short_term_forecast.journal_figures.paper import figures
from .paper_audit import audit
from .paper_stats import (
    KEY,
    H,
    align,
    bootstrap,
    event_rows,
    events,
    scores,
    series,
    thresholds,
    tide,
)
from .paper_train import BASE, DATA, MIMO, MODELS, OUT, folder

R6 = MODELS[1]
FILE = "rolling_predictions_selected_leads.csv"


def read(path):
    f = pd.read_csv(path, parse_dates=["forecast_origin", "valid_time"])
    if not (f.valid_time == f.forecast_origin + (f.lead_hours - 1) * H).all():
        raise ValueError("Lead convention mismatch")
    return f


def analyze(root, seeds, observed=None, frozen=None):
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seeds")
    boot = root / "bootstrap"
    pos = root / "positive_extremes"
    multi = root / "multi_seed"
    ab = root / "rolling_ablation"
    direct = root / "direct_mimo"
    for d in (boot, pos, multi, ab, direct):
        d.mkdir(parents=True, exist_ok=True)
    metrics, intervals, extreme, errors, curves = [], [], [], [], []
    rng = np.random.default_rng(42)
    peaks = (
        events(observed[observed.index.year == 1997]) if observed is not None else []
    )
    for seed in seeds:
        for year in [1997] if frozen else [1996, 1997]:
            if frozen:
                frame = read(frozen)
                if not (frame.valid_time.dt.year == 1997).all():
                    raise ValueError("Expected 1997")
                tables = {m: frame for m in MODELS if m + "_m" in frame}
            else:
                tables = {
                    m: read(folder(root, seed, m) / str(year) / FILE)
                    for m in MODELS
                    if (folder(root, seed, m) / str(year) / FILE).is_file()
                }
            if not {BASE, R6} <= tables.keys():
                raise ValueError(f"Missing paired tables {seed} {year}")
            if any(not (f.valid_time.dt.year == year).all() for f in tables.values()):
                raise ValueError("Wrong verification year")
            models = list(tables)
            leads = set.intersection(*(set(f.lead_hours) for f in tables.values()))
            if not (set(KEY) if frozen else set(range(1, 73))) <= leads:
                raise ValueError("Missing key leads")
            for lead in sorted(leads):
                g, dropped = align(
                    {m: f[f.lead_hours == lead] for m, f in tables.items()}
                )
                meta = dict(seed=seed, year=year, lead_hours=lead, dropped=dropped)
                ref = scores(g.obs, g[BASE])["rmse_cm"]
                for m in models:
                    score = scores(g.obs, g[m])
                    metrics.append(
                        dict(
                            **meta,
                            model=m,
                            **score,
                            gain_percent=100 * (1 - score["rmse_cm"] / ref)
                            if ref
                            else np.nan,
                        )
                    )
                if year != 1997:
                    continue
                for m in (R6, MIMO):
                    if m in models:
                        for length in (24, 72):
                            intervals.append(
                                dict(**meta, **bootstrap(g, BASE, m, length, rng))
                            )
                if lead not in KEY:
                    continue
                g.index = g.index + (lead - 1) * H
                if observed is not None:
                    if not np.allclose(observed.reindex(g.index), g.obs, atol=0.00002):
                        raise ValueError(
                            "Prepared observations disagree with predictions"
                        )
                    rise = g.obs - observed.reindex(g.index - H).values
                else:
                    rise = g.obs - g.obs.reindex(g.index - H).values
                for label, cut, mask in thresholds(g.obs, rise):
                    for m in models:
                        extreme.append(
                            dict(
                                **meta,
                                condition=label,
                                threshold=cut,
                                model=m,
                                **scores(g.obs[mask], g[m][mask]),
                            )
                        )
                if peaks:
                    errors.extend(
                        dict(seed=seed, **r) for r in event_rows(g, models, peaks, lead)
                    )
                    for peak in peaks:
                        times = pd.date_range(peak - 24 * H, peak + 24 * H, freq="h")
                        curves.append(
                            g.reindex(times).assign(
                                time=times, event=peak, seed=seed, lead_hours=lead
                            )
                        )
    df = pd.DataFrame(metrics)
    df.to_csv(multi / "metrics.csv", index=False)
    summary = df.groupby(["year", "model", "lead_hours"])[
        ["rmse_cm", "mae_cm", "pearson_r", "gain_percent"]
    ].agg(["mean", "std", "count"])
    summary.columns = ["_".join(i) for i in summary.columns]
    summary.reset_index().to_csv(multi / "summary.csv", index=False)
    df[df.model != MIMO].to_csv(ab / "rollout_ablation_metrics.csv", index=False)
    df[df.model.isin([BASE, R6, MIMO])].to_csv(direct / "metrics.csv", index=False)
    pd.DataFrame(intervals).to_csv(boot / "bootstrap_results.csv", index=False)
    (boot / "bootstrap_config.json").write_text(
        json.dumps(
            dict(
                seed=42,
                reps=2000,
                block_hours=[24, 72],
                ci=[0.025, 0.975],
                seeds=seeds,
                source=str(frozen or "supplement"),
                paired=True,
            ),
            indent=2,
        )
    )
    dx = pd.DataFrame(extreme)
    dx.to_csv(pos / "metrics.csv", index=False)
    if errors:
        event_frame = pd.DataFrame(errors)
        event_frame.to_csv(pos / "events.csv", index=False)
        if "amplitude_error_cm" in event_frame:
            complete = event_frame.dropna(subset=["amplitude_error_cm"])
            complete.assign(under=complete.amplitude_error_cm < 0).groupby(
                ["model", "seed", "lead_hours"]
            ).under.agg(["mean", "count"]).rename(
                columns={"mean": "peak_under_fraction"}
            ).to_csv(pos / "peak_underestimation.csv")
        pd.concat(curves).to_csv(pos / "event_series.csv", index=False)
    for dest, models in [
        (ab / "rollout_ablation_report.md", MODELS[:-1]),
        (direct / "direct_mimo_report.md", [BASE, R6, MIMO]),
    ]:
        lines = [
            "# Historical hindcasts with known future ERA5",
            "Direct MIMO sees only the initial 24 h. Recursive models receive updated forcing. Differences include information availability. Positive gains favor the alternative over CNN-GRU. Use 1996 only for selection.",
        ]
        for year in sorted(df.year.unique()):
            for model in models:
                sub = df[(df.year == year) & (df.model == model)]
                if sub.empty:
                    lines.append(f"{year} {model} unavailable.")
                    continue
                means = sub.groupby("lead_hours").rmse_cm.mean()
                lines.append(
                    f"{year} {model} mean RMSE (cm) "
                    + ", ".join(f"{h} h {means[h]:.3f}" for h in KEY)
                )
                if year == 1997:
                    high = (
                        dx[(dx.model == model) & (dx.condition == "positive_P95")]
                        .groupby("lead_hours")
                        .rmse_cm.mean()
                    )
                    lines.append(
                        f"Positive P95 RMSE at 1 and 72 h = {high[1]:.3f}, {high[72]:.3f} cm."
                    )
        dest.write_text("\n\n".join(lines), encoding="utf8")
    (pos / "report.md").write_text(
        "# Positive extremes\n\nWithin-lead common observed quantiles, absolute quantiles and positive hourly rise P90. Under-fraction counts predictions below observations. Event errors use predicted minus observed maxima and their times within complete ±24 h windows. Up to five positive local maxima at least 168 h apart, selected only from observations.\n\n"
        + (
            f"{len(peaks)} selected. Dates carry no cyclone attribution."
            if peaks
            else "No complete observation source for event selection."
        )
    )
    lines = [
        "# Paired moving blocks",
        "CNN-GRU minus comparator RMSE (cm). Percentile intervals conditional on each trained seed. Short runs below block length stay fixed. No multiplicity adjustment. Fraction positive is not a p-value.",
    ]
    for r in intervals:
        if r["lead_hours"] in KEY:
            lines.append(
                "{seed} {other} {lead_hours} h, block {block_h} h, gain {improvement_cm:.3f} [{lower:.3f}, {upper:.3f}], fraction {p_better:.3f}".format(
                    **r
                )
            )
    (boot / "bootstrap_report.md").write_text("\n\n".join(lines), encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["audit", "tide", "analyze", "figures"])
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--output-dir", type=Path, default=OUT)
    p.add_argument("--seed", type=int, nargs="+", default=[42])
    p.add_argument("--frozen-csv", type=Path)
    p.add_argument("--tiff", action="store_true")
    a = p.parse_args()
    root = a.output_dir
    if a.frozen_csv:
        if a.action != "analyze" or a.seed != [42]:
            p.error("Frozen analysis requires seed 42")
        root = root / "frozen42"
    if a.action == "audit":
        audit(root)
    if a.action == "tide":
        tide(series(a.data_dir), root / "audit/tide_residual_diagnostic")
    if a.action == "analyze":
        obs = series(a.data_dir) if (a.data_dir / "surge.npy").exists() else None
        analyze(root, a.seed, obs, a.frozen_csv)
    figures(root, a.tiff)


if __name__ == "__main__":
    main()
