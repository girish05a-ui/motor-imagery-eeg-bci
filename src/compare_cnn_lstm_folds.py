"""Paired development-participant evaluation. Run sequentially from the repository root."""
import json
import argparse
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from src.create_cross_subject_split import DEVELOPMENT_SUBJECTS, OUTPUT_ARCHIVE, WINDOW, _processed_dir
from src.train_cnn_lstm import CONFIG, CNNLSTM, evaluate, loader, metrics, run

ROOT = Path("results/cnn_lstm_development_folds")


def log(message):
    with Path("results/EXPERIMENT_LOG.md").open("a", encoding="utf8") as stream:
        stream.write(f"\n- {datetime.now():%Y-%m-%d %H:%M} development folds: {message}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temporal-mean", action="store_true")
    temporal_mean = parser.parse_args().temporal_mean
    root = ROOT.with_name("cnn_lstm_temporal_mean_folds") if temporal_mean else ROOT
    widths = (16,) if temporal_mean else (16, 64)
    root.mkdir(exist_ok=True)
    with np.load(_processed_dir() / OUTPUT_ARCHIVE) as z:
        def both(key):
            return np.concatenate([z[f"{key}_{part}"] for part in ("train", "val")])
        x, y, s, ids = [both(k) for k in ("X", "y", "subject_ids", "source_indices")]
        channels = z["channel_names"]
        original_train = np.arange(len(y)) < len(z["y_train"])
    assert set(s) == set(DEVELOPMENT_SUBJECTS) and len(np.unique(ids)) == len(ids) == 2016
    summary = {}
    for subject in DEVELOPMENT_SUBJECTS:
        masks = dict(train=(s != subject) & original_train, val=(s != subject) & ~original_train,
                     outer=s == subject)
        assert [m.sum() for m in masks.values()] == [1296, 432, 288]
        assert np.all(sum(m.astype(int) for m in masks.values()) == 1)
        train = x[masks["train"]]
        mean = train.mean(axis=(0, 2), keepdims=True)
        std = train.std(axis=(0, 2), keepdims=True)
        del train
        std = np.where(std == 0, 1., std)
        if temporal_mean:
            with np.load(ROOT / subject / "fold.npz") as ref:
                assert all(np.array_equal(ref[k], ids[m]) for k, m in masks.items())
                assert np.array_equal(mean, ref["mean"]) and np.array_equal(std, ref["std"])
                assert np.array_equal(channels, ref["channels"])
        folder = root / subject
        folder.mkdir(exist_ok=True)
        manifest = folder / "fold.npz"
        if not manifest.exists():
            np.savez(manifest, mean=mean, std=std, channels=channels,
                     **{part: ids[mask] for part, mask in masks.items()})
        arrays = {part: ((x[mask, :, WINDOW]-mean)/std, y[mask], None) for part, mask in masks.items()}
        for width in widths:
            out = folder / f"hidden{width}"
            result = out / "outer_metrics.json"
            if not result.exists():
                cfg = dict(CONFIG, hidden=width, validation_only=True, outer_participant=subject)
                if temporal_mean:
                    cfg["temporal_mean"] = True
                if not (out / "metrics.json").exists():
                    log(f"Training {out}, seed 42; best checkpoint selected on inner validation.")
                    with (folder / f"hidden{width}.log").open("a") as stream, redirect_stdout(stream):
                        run(out, (out / "last.pt").exists(), cfg,
                            split_loader=lambda part, **kw: arrays[part] if part in ("train","val") else None)
                model = CNNLSTM(hidden=width, temporal_mean=temporal_mean)
                ck = torch.load(out / "best_validation.pt", weights_only=True, map_location="cpu")
                model.load_state_dict(ck["model_state_dict"])
                xo, yo, _ = arrays["outer"]
                loss, actual, pred = evaluate(model, loader(xo, yo, 32), "cpu")
                scores = metrics(actual, pred)
                np.savez(out / "outer_predictions.npz", source_indices=ids[masks["outer"]], y_true=actual, y_pred=pred)
                result.write_text(json.dumps(dict(**scores, epoch=ck["epoch"], loss=loss), indent=2))
                log(f"{subject} hidden{width}, epoch {ck['epoch']}, outer accuracy {scores['accuracy']:.6f}, macro-F1 {scores['macro_f1']:.6f}.")
            summary.setdefault(subject, {})[width] = json.loads(result.read_text())["macro_f1"]
    means = {width: np.mean([scores[width] for scores in summary.values()]) for width in widths}
    (root / "comparison.json").write_text(json.dumps(dict(participants=summary, mean_macro_f1=means), indent=2))
    log(f"{root}: all {len(widths)*len(summary)} fits complete. Equal-participant mean macro-F1 {means}.")


if __name__ == "__main__":
    main()
