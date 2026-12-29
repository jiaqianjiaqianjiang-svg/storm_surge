"""Paired hindcast estimands, gap-safe diagnostics and observation-only selection."""

import numpy as np
import pandas as pd
from scipy.signal import welch

from .evaluate import calculate_metrics

H = pd.Timedelta(hours=1)
TIDES = {"M2": 12.42, "S2": 12.0, "K1": 23.93, "O1": 25.82}
KEY = [1, 3, 6, 12, 24, 48, 72]


def series(data):
    t = pd.DatetimeIndex(np.load(data / "time.npy"))
    if (
        t.hasnans
        or not t.is_unique
        or not t.is_monotonic_increasing
        or not t.equals(t.floor("h"))
    ):
        raise ValueError("Expected ordered unique hourly timestamps")
    return pd.Series(np.load(data / "surge.npy").astype(float) * 100, index=t).replace(
        [np.inf, -np.inf], np.nan
    )


def chunks(index):
    return np.split(
        np.arange(len(index)),
        np.flatnonzero(np.diff(index.values) != np.timedelta64(1, "h")) + 1,
    )


def tide(data, out):
    out.mkdir(parents=True, exist_ok=True)
    psd, acf, stats, bands = [], [], [], []
    note = [
        "# UTide residuals",
        "Hann Welch PSD (1024 h, 50% overlap), weighted by window count. Bands ±0.001 h⁻¹. Robust deviations >8 scaled MAD are flags only. No correction.",
    ]
    for year in (1996, 1997):
        raw = data[data.index.year == year]
        y = raw.dropna()
        seg = [y.values[i] for i in chunks(y.index)]
        spectra = []
        for v in seg:
            if len(v) >= 1024:
                f, p = welch(v, fs=1, nperseg=1024, noverlap=512)
                spectra.append((p, 1 + (len(v) - 1024) // 512))
        mad = (y - y.median()).abs()
        stats.append(
            dict(
                year=year,
                n=len(y),
                invalid=len(raw) - len(y),
                absent_hours=(8784 if year == 1996 else 8760) - len(raw),
                flagged=int((mad > 8 * 1.4826 * mad.median()).sum()),
                min_cm=y.min(),
                max_cm=y.max(),
                longest_hours=max(map(len, seg)),
                windows=sum(n for _, n in spectra),
            )
        )
        for lag in range(1, 169):
            pairs = [(v[:-lag], v[lag:]) for v in seg if len(v) > lag]
            a, b = [np.concatenate(z) for z in zip(*pairs)] if pairs else ([], [])
            r = (
                np.corrcoef(a, b)[0, 1]
                if len(a) > 1 and np.std(a) * np.std(b) > 0
                else np.nan
            )
            acf.append(dict(year=year, lag_hours=lag, acf=r, pair_count=len(a)))
        note.append(
            f"{year} ACF at 6 and 12 h = {acf[-163]['acf']:.3f}, {acf[-157]['acf']:.3f}."
        )
        if not spectra:
            note.append("No 1024 h continuous run. PSD unavailable.")
            continue
        power = np.average(
            [v for v, n in spectra], axis=0, weights=[n for v, n in spectra]
        )
        psd.append(pd.DataFrame(dict(year=year, frequency=f, psd_cm2_h=power)))
        for k, period in TIDES.items():
            mask = abs(f - 1 / period) <= 0.001
            energy = power[mask].sum() / 1024
            bands.append(
                dict(
                    year=year,
                    constituent=k,
                    period_h=period,
                    energy_cm2=energy,
                    fraction=power[mask].sum() / power.sum() if power.sum() else np.nan,
                )
            )
            note.append(f"{k} band {energy:.3f} cm².")
    note.append(
        "A semidiurnal oscillation contributes negative covariance near half a cycle (6 h) and positive covariance near 12 h. Compare both years and adjacent frequencies before attributing a rebound. Atmospheric periodicity and tide–surge interactions can also contribute."
    )
    for key, rows in [("acf", acf), ("quality", stats), ("bands", bands)]:
        pd.DataFrame(rows).to_csv(out / f"{key}.csv", index=False)
    if psd:
        pd.concat(psd).to_csv(out / "psd.csv", index=False)
    (out / "diagnostic.md").write_text("\n\n".join(note), encoding="utf8")


def align(tables):
    parts = []
    for model, frame in tables.items():
        g = frame.set_index("forecast_origin")
        if not g.index.is_unique:
            raise ValueError("Duplicate origin")
        parts.append(
            g[["observed_m", model + "_m"]].set_axis(["obs_" + model, model], axis=1)
        )
    joined = pd.concat(parts, axis=1).sort_index()
    good = joined.replace([np.inf, -np.inf], np.nan).dropna()
    if good.empty:
        raise ValueError("No paired samples")
    obs = good.filter(regex="^obs_").values
    if not np.allclose(obs, obs[:, [0]], atol=1e-7, rtol=0):
        raise ValueError("Observation mismatch")
    return good[list(tables)].assign(obs=obs[:, 0]) * 100, len(joined) - len(good)


def blocks(index, length):
    return np.array(
        [i for run in chunks(index) for i in run[: max(0, len(run) - length + 1)]],
        dtype=int,
    )


def bootstrap(frame, base, other, length, rng, reps=2000):
    if reps < 2000:
        raise ValueError("Need at least 2000 draws")
    starts = blocks(frame.index, length)
    if not len(starts):
        raise ValueError("No continuous blocks")
    errors = (frame[[base, other]].values - frame.obs.values[:, None]) ** 2
    # Retain short isolated runs in both the point estimate and resamples.
    short = [i for i in chunks(frame.index) if len(i) < length]
    fixed = errors[np.concatenate(short)].sum(0) if short else 0
    n = sum(map(len, short))
    size = len(frame) - n
    sums = np.vstack([np.zeros(2), errors.cumsum(0)])
    count, tail = divmod(size, length)
    chosen = rng.choice(starts, (reps, count))
    total = (sums[chosen + length] - sums[chosen]).sum(1) + fixed
    if tail:
        i = rng.choice(starts, reps)
        total += sums[i + tail] - sums[i]
    rmse = np.sqrt(total / len(frame))
    delta = rmse[:, 0] - rmse[:, 1]
    lo, hi = np.quantile(delta, [0.025, 0.975])
    return dict(
        block_h=length,
        n=len(frame),
        fixed_hours=n,
        base=base,
        other=other,
        improvement_cm=-np.diff(np.sqrt(errors.mean(0))).item(),
        lower=lo,
        upper=hi,
        p_better=(delta > 0).mean(),
        starts=len(starts),
    )


def scores(y, p):
    m = calculate_metrics(np.asarray(y) / 100, np.asarray(p) / 100)
    m["under_fraction"] = (
        float(np.mean(np.asarray(p) < np.asarray(y))) if len(y) else np.nan
    )
    return m


def thresholds(y, rise):
    for q in (90, 95, 99):
        for label, v in [("positive", y), ("absolute", abs(y))]:
            threshold = v.quantile(q / 100)
            yield f"{label}_P{q}", threshold, v >= threshold
    cutoff = rise[rise > 0].quantile(0.9)
    yield "rise_P90", cutoff, rise >= cutoff


def events(y):
    peaks = []
    for time, value in y.dropna().sort_values(ascending=False, kind="stable").items():
        if value <= 0 or len(peaks) == 5:
            break
        if (
            all(abs(time - t) >= 168 * H for t in peaks)
            and y.reindex(pd.date_range(time - 24 * H, time + 24 * H, freq="h")).max(
                skipna=False
            )
            == value
        ):
            peaks.append(time)
    return peaks


def event_rows(g, models, peaks, lead):
    rows = []
    for peak in peaks:
        times = pd.date_range(peak - 24 * H, peak + 24 * H, freq="h")
        window = g.reindex(times)
        for m in models:
            row = dict(event=peak, model=m, lead_hours=lead, n=int(window[m].count()))
            if row["n"] == 49:
                row.update(
                    amplitude_error_cm=window[m].max() - window.obs.max(),
                    timing_error_h=(window[m].idxmax() - peak) / H,
                    observed_peak_cm=window.obs.max(),
                )
            rows.append(row)
    return rows
