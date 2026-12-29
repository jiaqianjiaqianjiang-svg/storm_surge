import numpy as np
import pandas as pd
import pytest
import torch
from src.xiamen_forecast import paper_stats as st
from src.xiamen_forecast import paper_train as tr


def test_split_scaling():
    t = pd.date_range("1995-12-29", periods=150, freq="h").append(
        pd.DatetimeIndex(["1997-01-01"])
    )
    y = np.where(t.year > 1995, 999.0, 2.0)
    sc = tr.scales(y[:, None, None, None], y, t)
    assert all(s.mean.item() == 2 for s in sc.values())
    ids = tr.rollout_origins(t, np.ones(len(t), bool), y, {1995}, 24, 12)
    assert len(ids) and (t[ids + 11].year == 1995).all()


def test_mimo():
    net = tr.DirectMIMO(grid_size=8)
    assert net(torch.zeros(2, 72, 8, 8), torch.zeros(2, 24)).shape == (2, 72)


@pytest.mark.parametrize("length", [3, 6, 12])
def test_feedback(length):
    class Increment:
        def forward_encoded(self, w, h):
            return h[:, -1] + 1

    ds = tr.TemporalRolloutDataset(
        [24], np.zeros((50, 64)), np.zeros(50), 0, 1, 24, length
    )
    w, h, y = ds[0]
    pred = tr.temporal_rollout_forward(Increment(), w[None], h[None], y[None] + 999, 0)
    assert pred.tolist() == [list(range(1, length + 1))]


def test_paired_blocks():
    t = pd.date_range("1997", periods=200, freq="h")
    a = pd.DataFrame(dict(forecast_origin=t, observed_m=0, a_m=0.02, b_m=0.01))
    g, n = st.align({"a": a, "b": a.drop(100).iloc[::-1]})
    assert n == 1 and len(g) == 199
    assert all(
        g.index[i + 71] - g.index[i] == 71 * st.H for i in st.blocks(g.index, 72)
    )
    b = st.bootstrap(g, "a", "b", 72, np.random.default_rng(1))
    assert b["lower"] == b["upper"] == 1
    with pytest.raises(ValueError):
        st.align({"a": a, "b": a.assign(b_m=np.nan)})


def test_masks_events():
    y = pd.Series(np.arange(600.0), index=pd.date_range("1997", periods=600, freq="h"))
    y.iloc[[0, 100, 104, 400]] = [-999, 900, 890, 980]
    masks = {k: m for k, v, m in st.thresholds(y, y.diff())}
    assert masks["absolute_P99"].iloc[0] and not masks["positive_P99"].iloc[0]
    peaks = st.events(y)
    assert y.index[100] in peaks and y.index[104] not in peaks


def test_gap(tmp_path):
    y = pd.Series(
        np.arange(1500.0), index=pd.date_range("1997", periods=1500, freq="h")
    )
    y.iloc[750] = np.nan
    st.tide(y, tmp_path)
    assert not (tmp_path / "psd.csv").exists()
    assert pd.read_csv(tmp_path / "acf.csv").pair_count.iloc[168] == 1497


def test_smoke(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    t = np.concatenate(
        [
            pd.date_range(str(y), periods=178, freq="h").values
            for y in (1995, 1996, 1997)
        ]
    )
    np.save(tmp_path / "time.npy", t)
    np.save(tmp_path / "surge.npy", rng.normal(size=len(t)).astype("f"))
    np.save(tmp_path / "atmosphere.npy", rng.normal(size=(len(t), 3, 8, 8)).astype("f"))
    for action, n, kind in [
        ("train", 1, "cnn_gru"),
        ("train", 2, "cnn_gru"),
        ("train", 1, "all"),
        ("train", 2, "all"),
        ("validate", 2, "all"),
        ("evaluate", 2, "all"),
    ]:
        monkeypatch.setattr(
            "sys.argv",
            [
                "train",
                action,
                "--data-dir",
                str(tmp_path),
                "--output-dir",
                str(tmp_path),
                "--model-type",
                kind,
                "--smoke",
                "--device",
                "cpu",
                "--epochs",
                str(n),
                "--resume",
            ],
        )
        tr.main()
        if action == "validate":
            assert not (tr.folder(tmp_path / "smoke", 42, tr.BASE) / "1997").exists()
    for name in tr.MODELS:
        out = tr.folder(tmp_path / "smoke", 42, name)
        assert pd.read_csv(out / "loss_history.csv").epoch.max() == 2
        assert (
            pd.read_csv(
                out / "1997/rolling_predictions_selected_leads.csv"
            ).lead_hours.nunique()
            == 72
        )
    from src.xiamen_forecast.paper_analysis import analyze

    root = tmp_path / "smoke"
    analyze(root, [42], st.series(tmp_path))
    assert len(pd.read_csv(root / "bootstrap/bootstrap_results.csv")) == 288
    assert len(pd.read_csv(root / "positive_extremes/metrics.csv")) == 245


def test_psd_and_figures(tmp_path):
    from src.xiamen_forecast.paper_analysis import FILE, analyze, figures

    t = pd.date_range("1997", periods=1100, freq="h")
    y = pd.Series(20 * np.cos(np.arange(len(t)) * 2 * np.pi / 12), index=t)
    diag = tmp_path / "audit/tide_residual_diagnostic"
    st.tide(y, diag)
    bands = pd.read_csv(diag / "bands.csv")
    assert bands.loc[bands.fraction.idxmax(), "constituent"] == "S2"
    frames = []
    for lead in st.KEY:
        frame = pd.DataFrame(
            dict(
                forecast_origin=t[:999],
                valid_time=t[lead - 1 : lead + 998],
                lead_hours=lead,
                observed_m=y.values[lead - 1 : lead + 998] / 100,
            )
        )
        for i, model in enumerate(tr.MODELS):
            frame[model + "_m"] = frame.observed_m + (i + 1) * 0.01
        frames.append(frame)
    pd.concat(frames).to_csv(tmp_path / FILE, index=False)
    analyze(tmp_path, [42], y, tmp_path / FILE)
    # Exercise the replicate-SD panel on a separate synthetic summary.
    summary = tmp_path / "multi_seed/summary.csv"
    df = pd.read_csv(summary)
    df["rmse_cm_count"] = 3
    df["rmse_cm_std"] = 0.2
    df.to_csv(summary, index=False)
    figures(tmp_path)
    assert (tmp_path / "figures/seeds.png").exists()
    assert (tmp_path / "figures/strategy.pdf").exists()
    assert list((tmp_path / "figures").glob("event*.png"))
    assert (tmp_path / "figures/bootstrap.png").exists()


def test_lab_pipeline(tmp_path):
    import json
    import zipfile
    import run_paper as lab

    rng = np.random.default_rng(42)
    t = np.concatenate(
        [
            pd.date_range(str(year), periods=200, freq="h").values
            for year in [1995, 1996, 1997]
        ]
    )
    np.save(tmp_path / "time.npy", t)
    np.save(tmp_path / "surge.npy", rng.normal(size=len(t)).astype("f"))
    np.save(tmp_path / "atmosphere.npy", rng.normal(size=(len(t), 3, 8, 8)).astype("f"))
    lab.matrix(tmp_path, tmp_path, "cpu", smoke=True)
    root = tmp_path / "smoke"
    assert json.loads((root / "selection.json").read_text())["validation_year"] == 1996
    with zipfile.ZipFile(root / "xiamen_results.zip") as z:
        assert "multi_seed/summary.csv" in z.namelist()
        assert "figures/bootstrap.pdf" in z.namelist()
        assert not any(
            "prediction" in f or f.endswith((".pt", ".pth", ".npy", ".log"))
            for f in z.namelist()
        )
    with pytest.raises(ValueError):
        lab.lock_selection(root, lab.SEEDS)
    with pytest.raises(FileNotFoundError):
        lab.preflight(tmp_path)
