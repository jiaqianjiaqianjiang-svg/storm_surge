"""CSV-backed panels for the Xiamen supplement."""

import matplotlib.pyplot as plt
import pandas as pd

from .style import apply_axis_style, format_time_axis, setup_journal_style

NAMES = {
    "cnn_gru": "Recursive",
    "cnn_gru_rollout3": "Rollout-3",
    "cnn_gru_rollout6": "Rollout-6",
    "cnn_gru_rollout12": "Rollout-12",
    "direct_mimo": "Direct MIMO",
    "obs": "Observed",
}


def figures(root, tiff=False):
    setup_journal_style(language="en")
    dest = root / "figures"
    dest.mkdir(exist_ok=True, parents=True)
    manifest = []
    diag = "audit/tide_residual_diagnostic/"
    jobs = {
        "frozen": "audit/frozen.csv",
        "archive_acf": diag + "archived_acf.csv",
        "acf": diag + "acf.csv",
        "psd": diag + "psd.csv",
        "rollout": "rolling_ablation/rollout_ablation_metrics.csv",
        "strategy": "direct_mimo/metrics.csv",
        "seeds": "multi_seed/summary.csv",
        "bootstrap": "bootstrap/bootstrap_results.csv",
        "positive": "positive_extremes/metrics.csv",
        "events": "positive_extremes/event_series.csv",
    }

    def save(fig, name):
        for ax in fig.axes:
            apply_axis_style(ax)
            ax.legend(frameon=False, ncol=2, fontsize=7)
        fig.tight_layout()
        for ext in ["png", "pdf", "tiff"] if tiff else ["png", "pdf"]:
            path = dest / f"{name}.{ext}"
            fig.savefig(path, dpi=450, facecolor="white", bbox_inches="tight")
            manifest.append(
                [name, src, path.relative_to(root).as_posix(), "generated", ""]
            )
        plt.close(fig)

    for job, src in jobs.items():
        if not (root / src).exists():
            manifest.append([job, src, "", "pending", "missing source CSV"])
            continue
        f = pd.read_csv(root / src)
        if job == "events":
            for (peak, seed), g in f[f.lead_hours == 72].groupby(["event", "seed"]):
                fig, (ax, bx) = plt.subplots(2, 1, figsize=(6, 4), sharex=True)
                times = pd.to_datetime(g.time)
                for m in NAMES:
                    if m not in g:
                        continue
                    ax.plot(
                        times,
                        g[m],
                        label=NAMES[m],
                        color="black" if m == "obs" else None,
                    )
                    if m != "obs":
                        bx.plot(times, g[m] - g.obs, label=NAMES[m])
                ax.set(
                    ylabel="Surge (cm)",
                    title=f"{peak} UTC   |   72 h   |   Seed {seed}",
                )
                bx.set(ylabel="Error (cm)", xlabel="Valid time (UTC)")
                format_time_axis(bx)
                save(fig, f"event_{peak[:10]}_{seed}")
            continue
        required = {
            "rollout": list(NAMES)[:4],
            "strategy": ["cnn_gru", "cnn_gru_rollout6", "direct_mimo"],
        }.get(job, [])
        missing = set(required) - set(f.model) if required else set()
        if job == "seeds" and f.rmse_cm_count.min() < 2:
            missing.add("replicate seeds")
        if missing:
            manifest.append([job, src, "", "pending", ", ".join(sorted(missing))])
            continue
        if job == "positive":
            f = f[f.condition.isin(["positive_P90", "positive_P95", "positive_P99"])]
        if job == "bootstrap":
            f = f[f.other == "cnn_gru_rollout6"]
        groups = (
            list(f.groupby("condition" if job == "positive" else "seed"))
            if job in ("positive", "bootstrap")
            else [(None, f)]
        )
        fig, axes = plt.subplots(
            len(groups), 1, figsize=(5.8, 3 * len(groups)), squeeze=False
        )
        for ax, (key, g) in zip(axes[:, 0], groups):
            if job in ("archive_acf", "acf", "psd"):
                for year, h in g.groupby("year"):
                    if job == "psd":
                        ax.semilogy(h.frequency, h.psd_cm2_h, label=str(year))
                        ax.set(
                            xlim=(0, 0.12),
                            xlabel="Frequency (cycles per h)",
                            ylabel="PSD (cm² h)",
                        )
                    else:
                        ax.plot(h.lag_hours, h.acf, label=str(year))
                        ax.set(xlabel="Lag (h)", ylabel="Autocorrelation")
                if job == "psd":
                    for k, v in [
                        ("M2", 12.42),
                        ("S2", 12),
                        ("K1", 23.93),
                        ("O1", 25.82),
                    ]:
                        ax.axvline(1 / v, color="gray", ls=":", lw=0.7)
                        ax.text(
                            1 / v,
                            0.93,
                            k,
                            transform=ax.get_xaxis_transform(),
                            ha="right" if k in ("M2", "O1") else "left",
                        )
                continue
            ax.set(xlabel="Lead time (h)", ylabel="RMSE (cm)")
            if job == "bootstrap":
                ax.axhline(0, color="gray", lw=0.7)
                ax.set(title=f"Seed {key}", ylabel="RMSE improvement (cm)")
                for block, h in g.groupby("block_h"):
                    ax.plot(h.lead_hours, h.improvement_cm, label=f"{block} h blocks")
                    ax.fill_between(h.lead_hours, h.lower, h.upper, alpha=0.2)
            elif job == "seeds":
                for m, h in g[g.year == 1997].groupby("model"):
                    ax.plot(h.lead_hours, h.rmse_cm_mean, label=NAMES[m])
                    ax.fill_between(
                        h.lead_hours,
                        h.rmse_cm_mean - h.rmse_cm_std,
                        h.rmse_cm_mean + h.rmse_cm_std,
                        alpha=0.15,
                    )
                ax.set_title("1997 hindcasts, mean ± one SD")
            else:
                if job == "positive":
                    ax.set_title(key.replace("_", " "))
                if job != "frozen":
                    g = g[g.year == 1997]
                for (year, m), h in g.groupby(["year", "model"]):
                    v = h.groupby("lead_hours").rmse_cm.mean()
                    ax.plot(
                        v.index,
                        v,
                        marker="o" if len(v) <= 7 else None,
                        ms=3,
                        ls="--" if year == 1996 else "-",
                        label=f"{year} {NAMES[m]}",
                    )
        save(fig, job)
    pd.DataFrame(
        manifest, columns=["figure", "source", "output", "status", "missing"]
    ).assign(script="src.short_term_forecast.journal_figures.paper").to_csv(
        root / "figure_manifest.csv", index=False
    )
