"""Run the fixed Stage 5 experiment with python -m src.train_cnn_lstm [--resume]."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.models.cnn_lstm import CNNLSTM
from src.train_eegnet import evaluate, loader, metrics
from src.load_data import load_split_data, DATASET_ARCHIVES, _get_processed_dir

OUTPUT = Path("results/cnn_lstm_cross_subject_seed42")
CONFIG = dict(seed=42, batch_size=32, lr=.001, weight_decay=.0001, max_epochs=150,
              patience=20, dataset="cross_subject", window="central", device="cpu",
              threads=2, filters=16, kernel=15, stride=5, pool=3, hidden=16, dropout=.5)


def replace_with_retry(tmp, path):
    for attempt in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.5 * (attempt + 1))


def atomic_save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    replace_with_retry(tmp, path)


def write_history(out, history):
    text = "".join(json.dumps(row) + "\n" for row in history)
    tmp = out / "history.tmp"
    tmp.write_text(text)
    replace_with_retry(tmp, out / "history.jsonl")


def run(out, resume, config, split_loader=None, model_factory=None):
    out.mkdir(parents=True, exist_ok=resume)
    if (out / "metrics.json").exists():
        raise ValueError("Completed experiment")
    torch.set_num_threads(config["threads"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    model = model_factory() if model_factory else CNNLSTM(config["filters"], config["hidden"], config["dropout"], config.get("layers", 1),
                    config.get("temporal_mean", False))
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    history, best, best_key = [], None, (-1., float("-inf"))
    if resume:
        state = torch.load(out / "last.pt", weights_only=False, map_location="cpu")
        if state["config"] != config:
            raise ValueError("Resume configuration mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        history, best, best_key = state["history"], state["best"], state["best_key"]
        write_history(out, history)
    else:
        (out / "config.json").write_text(json.dumps(config, indent=2))

    def dataset(part, shuffle=False):
        x, y, _ = (split_loader or load_split_data)(part, window=config["window"], dataset=config["dataset"])
        return loader(x, y, config["batch_size"], shuffle)

    train, val = dataset("train", True), dataset("val")
    start = time.monotonic()
    offset = history[-1]["elapsed_seconds"] if history else 0.
    for epoch in range(len(history) + 1, config["max_epochs"] + 1):
        if best and epoch - 1 - best["epoch"] >= config["patience"]:
            break
        model.train()
        total = 0.
        for x, y in train:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        vl, y, p = evaluate(model, val, "cpu")
        vm = metrics(y, p)
        key = (vm["macro_f1"], -vl)
        if key > best_key:
            best_key = key
            best = dict(epoch=epoch, model_state_dict=copy.deepcopy(model.state_dict()), val_metrics=vm)
        row = dict(epoch=epoch, train_loss=total/len(train.dataset), val_loss=vl,
                   val_accuracy=vm["accuracy"], val_macro_f1=key[0], learning_rate=config["lr"],
                   elapsed_seconds=offset + time.monotonic() - start)
        history.append(row)
        atomic_save(dict(epoch=epoch, config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         rng=torch.get_rng_state(), history=history, best=best, best_key=best_key), out / "last.pt")
        atomic_save(best, out / "best_validation.pt")
        write_history(out, history)
        print(json.dumps(row), flush=True)
    (out / "history.json").write_text(json.dumps(history, indent=2))
    if config.get("validation_only"):
        (out / "metrics.json").write_text(json.dumps(dict(best_validation_epoch=best["epoch"],
            best_validation=best["val_metrics"], epochs_completed=len(history)), indent=2))
        return
    model.load_state_dict(best["model_state_dict"])
    tl, y, p = evaluate(model, dataset("test"), "cpu")
    with np.load(_get_processed_dir() / DATASET_ARCHIVES["cross_subject"]) as archive:
        subjects = archive["subject_ids_test"]
    assert len(subjects) == len(y) and set(subjects) == {"A08", "A09"}
    np.savez_compressed(out / "test_predictions.npz", y_true=y, y_pred=p, subject_ids=subjects)
    result = dict(best_validation_epoch=best["epoch"], best_validation=best["val_metrics"],
                  epochs_completed=len(history), test_loss=tl, test=metrics(y, p),
                  test_per_subject={s: metrics(y[subjects == s], p[subjects == s]) for s in sorted(set(subjects))})
    (out / "metrics.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    run(OUTPUT, parser.parse_args().resume, CONFIG)
