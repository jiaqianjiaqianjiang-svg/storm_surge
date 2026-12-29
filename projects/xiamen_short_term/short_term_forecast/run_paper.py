"""Offline laboratory launcher. Execute with the existing Xiamen Python environment."""

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
OUT = (
    PROJECT.parents[2]
    / "reports/experiment_results/xiamen_short_term_paper_supplement/lab"
)
DATA = PROJECT / "outputs/processed/xiamen/aligned_dataset"
OLD = (
    PROJECT
    / "outputs/experiments/xiamen/rolling_1997_seed42/rolling_predictions_selected_leads.csv"
)
SEEDS = ["42", "123", "2026"]
os.environ.setdefault("MPLBACKEND", "Agg")


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.log.write(text)
        self.console.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.log.flush()
        self.console.flush()


def progress(root, stage, **info):
    record = dict(
        time=datetime.now().isoformat(timespec="seconds"), stage=stage, **info
    )
    print(record)
    (root / "status.json").write_text(json.dumps(record, indent=2), encoding="utf8")


def package(root):
    """Allowlist reports. Do not include logs, raw data, predictions or checkpoints."""
    dest = root / "xiamen_results.zip"
    with zipfile.ZipFile(dest.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED) as z:
        for folder in (root, root / "frozen42"):
            for pattern in (
                "validation_1996.csv",
                "selection.json",
                "figure_manifest.csv",
                "figures/*.png",
                "figures/*.pdf",
                "audit/tide_residual_diagnostic/*.csv",
                "audit/tide_residual_diagnostic/*.md",
                "bootstrap/*.csv",
                "bootstrap/*.md",
                "positive_extremes/metrics.csv",
                "positive_extremes/events.csv",
                "positive_extremes/peak_underestimation.csv",
                "positive_extremes/report.md",
                "multi_seed/*.csv",
                "rolling_ablation/*.md",
                "direct_mimo/*.md",
                "*/seed*/*/loss_history.csv",
            ):
                for file in sorted(folder.glob(pattern)):
                    if file.is_file() and "predictions" not in file.name:
                        z.write(file, file.relative_to(root).as_posix())
    dest.with_suffix(".tmp").replace(dest)
    print("Results:", dest)


def ready(data):
    return all(
        (data / name).is_file()
        for name in (
            "time.npy",
            "surge.npy",
            "atmosphere.npy",
            "../preparation_report.json",
        )
    )


def choose_data(a):
    if a.data_dir:
        return a.data_dir.resolve()
    local = a.root / "prepared/aligned_dataset"
    if ready(local):
        return local
    if ready(DATA) or not a.prepare_if_missing:
        return DATA
    from src.xiamen_forecast.prepare_xiamen import prepare_xiamen

    if not a.gesla_file.is_file() or not a.era5_dir.is_dir():
        raise FileNotFoundError(f"Check {a.gesla_file} and {a.era5_dir}")
    if a.action == "check":
        print("Raw inputs located. Run will prepare local arrays.")
        return None
    progress(a.root, "prepare")
    return prepare_xiamen(a.era5_dir, a.gesla_file, local.parent)


def preflight(data):
    import numpy as np
    import pandas as pd

    if not ready(data):
        raise FileNotFoundError(
            f"Need time.npy, surge.npy, atmosphere.npy in {data} and preparation_report.json in its parent. Try --prepare-if-missing."
        )
    report = json.loads(
        (data.parent / "preparation_report.json").read_text(encoding="utf8")
    )
    if report["station_id"] != "xiamen" or report["utide_calibration_end_year"] != 1995:
        raise ValueError("Unexpected station or UTide calibration year")
    t = pd.DatetimeIndex(np.load(data / "time.npy"))
    w = np.load(data / "atmosphere.npy", mmap_mode="r")
    y = np.load(data / "surge.npy", mmap_mode="r")
    if (
        not t.is_unique
        or not t.is_monotonic_increasing
        or t.hasnans
        or not t.equals(t.floor("h"))
        or w.shape != (len(t), 3, 40, 40)
        or y.shape != (len(t),)
        or set(t.year) != set(range(1970, 1998))
        or t[0] != pd.Timestamp("1970-01-01")
        or t[t.year == 1996][-1] != pd.Timestamp("1996-12-31 23:00")
        or t[-1] != pd.Timestamp("1997-12-31 15:00")
    ):
        raise ValueError("Aligned data disagree with Xiamen time or grid requirements")
    print("Checked", data, w.shape, t[0], t[-1])


def lock_selection(root, seeds):
    import pandas as pd
    from src.xiamen_forecast.paper_train import MODELS, folder

    frame = pd.read_csv(root / "validation_1996.csv")
    expected = {(int(s), m) for s in seeds for m in MODELS}
    scores = frame.mean_key_rmse_cm
    if (
        len(frame) != len(expected)
        or set(zip(frame.seed, frame.model)) != expected
        or not ((scores >= 0) & (scores < float("inf"))).all()
    ):
        raise ValueError("Incomplete 1996 validation matrix")
    means = frame.groupby("model").mean_key_rmse_cm.mean().to_dict()
    record = dict(
        validation_year=1996,
        seeds=seeds,
        mean_key_rmse_cm=means,
        best_validation_model=min(means, key=means.get),
        checkpoint_sha256={
            f"{s}/{m}": hashlib.sha256(
                (folder(root, s, m) / "best_model.pth").read_bytes()
            ).hexdigest()
            for s, m in sorted(expected)
        },
    )
    path = root / "selection.json"
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError(
            "1996 selection already locked. Use a separate output directory for a different run."
        )
    path.write_text(json.dumps(record, indent=2), encoding="utf8")


def matrix(data, root, device, smoke=False):
    from src.xiamen_forecast import paper_train as train
    from src.xiamen_forecast.paper_analysis import analyze, figures, series, tide

    seeds = SEEDS[:1] if smoke else SEEDS
    results = root / "smoke" if smoke else root
    common = [
        "--data-dir",
        str(data),
        "--output-dir",
        str(root),
        "--device",
        device,
        "--seed",
        *seeds,
    ]
    if smoke:
        common.extend(["--smoke", "--epochs", "1"])
    for model, steps in [
        ("cnn_gru", []),
        ("rollout", ["6"]),
        ("direct_mimo", []),
        ("rollout", ["3", "12"]),
    ]:
        progress(root, "train", model=model, steps=steps, smoke=smoke)
        train.main(
            [
                "train",
                *common,
                "--resume",
                "--model-type",
                model,
                *(["--rollout-steps", *steps] if steps else []),
            ]
        )
    progress(root, "validate_1996", smoke=smoke)
    train.main(["validate", *common, "--model-type", "all"])
    lock_selection(results, seeds)
    progress(root, "evaluate_1997", smoke=smoke)
    train.main(["evaluate", *common, "--model-type", "all"])
    progress(root, "statistics", smoke=smoke)
    obs = series(data)
    tide(obs, results / "audit/tide_residual_diagnostic")
    analyze(results, list(map(int, seeds)), obs)
    figures(results)
    package(results)


def execute(a):
    root = a.root
    progress(root, "checking", action=a.action)
    print("Python", sys.executable, sys.version)
    print("Output", root, "Free GiB", round(shutil.disk_usage(root).free / 2**30, 1))
    if a.action == "pack":
        package(root)
        return
    from src.xiamen_forecast import paper_analysis as analysis
    import torch

    print("Torch", torch.__version__, "CUDA", torch.cuda.is_available())
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
    if a.action == "frozen":
        if not a.frozen_csv.is_file():
            raise FileNotFoundError(a.frozen_csv)
        data = a.data_dir or DATA
        obs = (
            analysis.series(data)
            if all((data / f).is_file() for f in ("time.npy", "surge.npy"))
            else None
        )
        analysis.analyze(root / "frozen42", [42], obs, a.frozen_csv)
        analysis.figures(root / "frozen42")
        package(root)
        return
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Activate the laboratory CUDA environment or explicitly use --device cpu."
        )
    if a.action != "check":
        progress(root, "tests")
        with subprocess.Popen(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                str(PROJECT / "tests/test_paper.py"),
                "--tb=short",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf8",
            errors="replace",
            env={
                **os.environ,
                "PYTHONIOENCODING": "utf8",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
            },
        ) as proc:
            for line in proc.stdout:
                print(line, end="")
        if proc.returncode:
            raise RuntimeError("Supplement tests failed")
    data = choose_data(a)
    if data is not None:
        preflight(data)
    if a.action == "check":
        return
    progress(root, "smoke")
    analysis_args = [
        "train",
        "--data-dir",
        str(data),
        "--output-dir",
        str(root),
        "--model-type",
        "all",
        "--seed",
        "42",
        "--device",
        a.device,
        "--epochs",
        "1",
        "--resume",
        "--smoke",
    ]
    from src.xiamen_forecast import paper_train

    paper_train.main(analysis_args)
    if a.action == "smoke":
        return
    print(
        "Starting 15 fits sequentially, at most 480 model-epochs. Ctrl+C to stop. Rerun to resume."
    )
    matrix(data, root, a.device)
    if a.frozen_csv.is_file():
        progress(root, "archived_predictions")
        analysis.analyze(root / "frozen42", [42], analysis.series(data), a.frozen_csv)
        analysis.figures(root / "frozen42")
        package(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "smoke", "run", "frozen", "pack"])
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--prepare-if-missing", action="store_true")
    parser.add_argument("--era5-dir", type=Path, default=Path(r"F:\ERA5-NEW\Xiamen"))
    parser.add_argument(
        "--gesla-file",
        type=Path,
        default=Path(r"F:\GESLA\GESLA3\xiamen-376a-chn-uhslc"),
    )
    parser.add_argument("--frozen-csv", type=Path, default=OLD)
    a = parser.parse_args()
    a.root = a.output_dir.resolve()
    a.root.mkdir(parents=True, exist_ok=True)
    with (
        (a.root / "run.log").open("a", encoding="utf8") as log,
        contextlib.redirect_stdout(Tee(sys.stdout, log)),
        contextlib.redirect_stderr(Tee(sys.stderr, log)),
    ):
        try:
            execute(a)
            progress(a.root, "complete", action=a.action)
        except (Exception, KeyboardInterrupt) as exc:
            traceback.print_exc()
            progress(a.root, "stopped", action=a.action, error=str(exc))
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
