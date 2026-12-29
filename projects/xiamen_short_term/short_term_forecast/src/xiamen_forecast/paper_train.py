"""Xiamen supplement. Run train before evaluating the locked models."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset_builder import SchemeBDataset, fit_scalers
from .rolling_diagnostics import (
    atmospheric_validity,
    find_common_origins,
    save_prediction_table,
)
from .temporal_models import CNNGRUForecastModel
from .train_rollout_cnn import rollout_origins
from .train_rollout_temporal import (
    TemporalRolloutDataset,
    precompute_hourly_embeddings,
    scheduled_teacher_ratio,
    temporal_rollout_forward,
)
from .train_xiamen import amp_context, load_prepared, make_grad_scaler, set_seed

BASE = "cnn_gru"
MIMO = "direct_mimo"
MODELS = [BASE, "cnn_gru_rollout6", "cnn_gru_rollout3", "cnn_gru_rollout12", MIMO]
ROOT = Path(__file__).resolve().parents[5] / "reports/experiment_results"
OUT = ROOT / "xiamen_short_term_paper_supplement"
DATA = Path(__file__).resolve().parents[2] / "outputs/processed/xiamen/aligned_dataset"


class DirectMIMO(CNNGRUForecastModel):
    """One history window, one GRU pass and 72 simultaneous outputs."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.regressor[-1] = nn.Linear(self.regressor[-1].in_features, 72)


class MultiTarget(SchemeBDataset):
    def __getitem__(self, index):
        weather, history, _ = super().__getitem__(index)
        i = self.targets[index]
        return (
            weather,
            history,
            torch.from_numpy(self.scalers["surge"].transform(self.surge[i : i + 72])),
        )


def folder(root, seed, name):
    return (
        root
        / ("direct_mimo" if name == MIMO else "rolling_ablation")
        / f"seed{seed}"
        / name
    )


def scales(weather, y, t):
    if not t.is_monotonic_increasing or not t.is_unique or t.year.min() < 1970:
        raise ValueError("Invalid time axis")
    return fit_scalers(weather, y, int((t.year <= 1995).sum()))


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def run(args, name, seed, arrays, device):
    w, y, t, valid, scalers = arrays
    set_seed(seed)
    out = folder(args.output_dir, seed, name)
    out.mkdir(parents=True, exist_ok=True)
    bestfile = out / "best_model.pth"
    last = out / "last.pt"
    roll = "rollout" in name
    steps = int(name.split("rollout")[-1]) if roll else (72 if name == MIMO else 1)
    model = (DirectMIMO if name == MIMO else CNNGRUForecastModel)(
        grid_size=w.shape[-1]
    ).to(device)
    batch = args.batch_size or (256 if roll else 32)
    amp = device.type == "cuda"
    state = {k: v.state_dict() for k, v in scalers.items()}
    cfg = dict(
        seed=seed,
        model=name,
        horizon=steps,
        train=[1970, 1995],
        validation=1996,
        test=1997,
        batch=batch,
        lr=1e-4 if roll else 0.001,
        optimizer="Adam",
        weight_decay=1e-5 if roll else 0,
        patience=5 if roll else 8,
        teacher_epochs=5 if roll else 0,
        encoder_frozen=roll,
        scalers=state,
        architecture=model.architecture_config(),
        dataset=str(args.data_dir.resolve()),
        torch=str(torch.__version__),
        amp=amp,
        smoke=args.smoke,
    )
    if roll:
        base = folder(args.output_dir, seed, BASE) / bestfile.name
        prior = load(base)
        if any(
            prior["config"][k] != cfg[k]
            for k in ("seed", "dataset", "scalers", "smoke")
        ):
            raise ValueError("Base mismatch")
        cfg["base_sha256"] = hashlib.sha256(base.read_bytes()).hexdigest()
        model.load_state_dict(prior["weights"])
        model.encoder.requires_grad_(False)
    if args.action in ("validate", "evaluate"):
        chosen = load(bestfile)
        if chosen["config"] != cfg:
            raise ValueError("Evaluation configuration mismatch")
        model.load_state_dict(chosen["weights"])
        return predict(model, arrays, out, device, name, batch, chosen["epoch"])
    epochs = args.epochs or (20 if roll else 50)
    if not args.resume and (last.exists() or bestfile.exists()):
        raise FileExistsError(f"Use --resume or another directory: {out}")
    previous = load(last) if args.resume and last.exists() else None
    if previous:
        if previous["config"] != cfg:
            raise ValueError("Resume configuration mismatch")
        if previous["stale"] >= cfg["patience"] or previous["epoch"] >= epochs:
            return
    origins = [
        rollout_origins(t, valid, y, years, 24, steps)
        for years in (set(range(1970, 1996)), {1996})
    ]
    if args.smoke:
        origins = [i[:8] for i in origins]
    if not all(map(len, origins)):
        raise ValueError("No continuous training or validation samples")
    if roll:
        positions = np.flatnonzero(valid)
        if args.smoke:
            positions = np.unique(
                np.concatenate(origins)[:, None] + np.arange(-24, steps - 1)
            )
        emb = precompute_hourly_embeddings(model, w, positions, cfg, device, 512, amp)
        z = scalers["surge"]
        sets = [
            TemporalRolloutDataset(i, emb, y, z.mean.item(), z.scale.item(), 24, steps)
            for i in origins
        ]
    else:
        cls = MultiTarget if name == MIMO else SchemeBDataset
        sets = [cls(w, y, t, i, 24, scalers, BASE) for i in origins]
    loaders = [
        DataLoader(ds, batch_size=batch, shuffle=j == 0) for j, ds in enumerate(sets)
    ]
    opt = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    grad = make_grad_scaler(amp)
    history = []
    best, stale, first = float("inf"), 0, 0 if roll else 1
    if previous:
        model.load_state_dict(previous["weights"])
        opt.load_state_dict(previous["optimizer"])
        grad.load_state_dict(previous["grad"])
        history, best, stale = previous["history"], previous["best"], previous["stale"]
        first = history[-1]["epoch"] + 1
        torch.set_rng_state(previous["rng"])
        if amp:
            torch.cuda.set_rng_state(previous["cuda"])
    meta = dict(
        config=cfg,
        epochs=epochs,
        samples=list(map(len, sets)),
        target_ranges=[[str(t[i[0]]), str(t[i[-1] + steps - 1])] for i in origins],
    )
    (out / "training_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf8"
    )
    for epoch in range(first, epochs + 1):
        ratio = scheduled_teacher_ratio(epoch, 5) if roll and epoch else 0.0
        row = dict(epoch=epoch, teacher_ratio=ratio)
        for j, loader in enumerate(loaders):
            training = j == 0
            if training and not epoch:
                continue
            model.train(training)
            if roll:
                model.encoder.eval()
            total = 0.0
            for weather, h, target in loader:
                weather, h, target = (v.to(device) for v in (weather, h, target))
                if training:
                    opt.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(training), amp_context(amp):
                    pred = (
                        temporal_rollout_forward(
                            model, weather, h, target, ratio if training else 0.0
                        )
                        if roll
                        else model(weather, h)
                    )
                    loss = nn.functional.mse_loss(pred, target)
                if training:
                    grad.scale(loss).backward()
                    grad.step(opt)
                    grad.update()
                total += loss.item() * len(h)
            mse = total / len(loader.dataset)
            if not np.isfinite(mse):
                raise ValueError("Nonfinite loss")
            row[("train_mse", "validation_mse")[j]] = mse
        row["validation_rmse_cm"] = np.sqrt(mse) * 100 * scalers["surge"].scale.item()
        history.append(row)
        print(seed, name, row, flush=True)
        record = dict(weights=model.state_dict(), config=cfg, epoch=epoch)
        if mse < best - 1e-8:
            best, stale = mse, 0
            save(record, bestfile)
        elif ratio == 0:
            stale += 1
        pd.DataFrame(history).to_csv(out / "loss_history.csv", index=False)
        save(
            dict(
                **record,
                history=history,
                optimizer=opt.state_dict(),
                grad=grad.state_dict(),
                rng=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if amp else None,
                best=best,
                stale=stale,
            ),
            last,
        )
        if stale >= cfg["patience"]:
            break


@torch.inference_mode()
def predict(model, arrays, out, device, name, batch, epoch):
    w, y, t, valid, scalers = arrays
    model.eval()
    z = scalers["surge"]
    leads = tuple(range(1, 73))
    emb = precompute_hourly_embeddings(
        model,
        w,
        np.flatnonzero(valid & (t.year >= 1995)),
        {"scalers": {"atmosphere": scalers["atmosphere"].state_dict()}},
        device,
        512,
        False,
    )
    for year in range(1996, int(t.year.max()) + 1):
        ids = find_common_origins(t, valid, y, year, 24, 72, leads)
        if not len(ids):
            raise ValueError(f"No complete {year} origins")
        values = []
        for i in range(0, len(ids), batch):
            start = ids[i : i + batch, None]
            hist = torch.as_tensor(
                z.transform(y[start + np.arange(-24, 0)]),
                device=device,
                dtype=torch.float32,
            )
            weather = torch.as_tensor(
                emb[start + np.arange(-24, 0 if name == MIMO else 71)], device=device
            )
            if name == MIMO:
                result = model.forward_encoded(weather, hist)
            else:
                windows = weather.unfold(1, 24, 1).transpose(2, 3)
                result = temporal_rollout_forward(model, windows, hist, None, 0.0)
            values.append(result.cpu().numpy() * z.scale + z.mean)
        dest = out / str(year)
        dest.mkdir(exist_ok=True)
        pred = np.concatenate(values)
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite predictions")
        save_prediction_table(dest, t, y, ids, {name: pred}, leads)
        from .evaluate import calculate_metrics

        rows = [
            dict(
                lead_hours=k,
                epoch=epoch,
                **calculate_metrics(y[ids + k - 1], pred[:, k - 1]),
            )
            for k in leads
        ]
        pd.DataFrame(rows).to_csv(dest / "metrics.csv", index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "validate", "evaluate"])
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--output-dir", type=Path, default=OUT)
    p.add_argument("--seed", nargs="+", type=int, default=[42])
    p.add_argument(
        "--model-type", choices=["all", "rollout", BASE, MIMO], required=True
    )
    p.add_argument(
        "--rollout-steps", nargs="+", type=int, choices=[3, 6, 12], default=[6]
    )
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cuda", "cpu"],
    )
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    if len(set(args.seed)) != len(args.seed) or (
        args.epochs is not None and args.epochs < 1
    ):
        p.error("Use distinct seeds and a positive epoch count")
    if args.smoke:
        args.output_dir = args.output_dir / "smoke"
    else:
        report = json.loads(
            (args.data_dir.parent / "preparation_report.json").read_text(
                encoding="utf8"
            )
        )
        if (
            report["station_id"] != "xiamen"
            or report["utide_calibration_end_year"] != 1995
        ):
            raise ValueError("Check Xiamen UTide provenance")
    w, y, t = load_prepared(
        args.data_dir, 1970, 1997 if args.action == "evaluate" else 1996
    )
    if not args.smoke and (
        w.shape[1:] != (3, 40, 40)
        or t[0] != pd.Timestamp("1970-01-01")
        or t[-1]
        != pd.Timestamp(
            "1997-12-31 15:00" if args.action == "evaluate" else "1996-12-31 23:00"
        )
    ):
        raise ValueError("Prepared data differ from formal time/grid expectations")
    arrays = w, y, t, atmospheric_validity(w), scales(w, y, t)
    names = (
        MODELS
        if args.model_type == "all"
        else (
            [f"cnn_gru_rollout{k}" for k in args.rollout_steps]
            if args.model_type == "rollout"
            else [args.model_type]
        )
    )
    for seed in args.seed:
        for name in names:
            run(args, name, seed, arrays, torch.device(args.device))
    if args.action == "validate":
        from .paper_stats import KEY

        scores = []
        for seed in args.seed:
            for name in names:
                df = pd.read_csv(
                    folder(args.output_dir, seed, name) / "1996/metrics.csv"
                )
                scores.append(
                    dict(
                        seed=seed,
                        model=name,
                        epoch=df.epoch.iloc[0],
                        mean_key_rmse_cm=df[df.lead_hours.isin(KEY)].rmse_cm.mean(),
                    )
                )
        pd.DataFrame(scores).to_csv(
            args.output_dir / "validation_1996.csv", index=False
        )


if __name__ == "__main__":
    main()
