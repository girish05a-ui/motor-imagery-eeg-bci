"""Sequential validation-only comparison. Run from the repository root."""
import csv
import argparse
import json
import traceback
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path

from src.train_cnn_lstm import CONFIG, OUTPUT, run

VARIANTS = dict(filters32={"filters":32}, hidden32={"hidden":32}, hidden64={"hidden":64},
                dropout025={"dropout":.25}, lr0005={"lr":.0005}, layers2={"layers":2},
                batch64={"batch_size":64})
ROOT = Path("results/cnn_lstm_tuning")


def record(name, folder):
    result = json.loads((folder / "metrics.json").read_text())
    epoch = result["best_validation_epoch"]
    row = json.loads((folder / "history.json").read_text())[epoch-1]
    return [name, epoch, result["epochs_completed"], row["val_macro_f1"], row["val_accuracy"], row["val_loss"]]


def log(message):
    with Path("results/EXPERIMENT_LOG.md").open("a", encoding="utf8") as stream:
        stream.write(f"\n- {date.today()} CNN+LSTM tuning: {message}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    resume = parser.parse_args().resume
    ROOT.mkdir(exist_ok=resume)
    previous = set()
    if resume:
        with (ROOT / "catalog.csv").open() as stream:
            previous = {r["configuration"] for r in csv.DictReader(stream)}
    with (ROOT / "catalog.csv").open("a" if resume else "x", newline="") as catalog:
        writer = csv.writer(catalog)
        if not resume:
            writer.writerow(["configuration","best_epoch","epochs","validation_macro_f1","validation_accuracy","validation_loss"])
        rows = [record("baseline", OUTPUT)]
        if "baseline" not in previous:
            writer.writerow(rows[0])
        for name, change in VARIANTS.items():
            folder = ROOT / name
            if name in previous:
                rows.append(record(name, folder))
                continue
            log(f"Starting {folder}, override {change}.")
            try:
                with (ROOT / f"{name}.out.log").open("a" if resume else "x") as output, redirect_stdout(output):
                    if not (folder / "metrics.json").exists():
                        run(folder, resume and folder.exists(), dict(CONFIG, layers=1, validation_only=True) | change)
                row = record(name, folder)
                writer.writerow(row)
                catalog.flush()
                rows.append(row)
                log(f"Completed {name}: epoch {row[1]} of {row[2]}, validation F1 {row[3]:.6f}, accuracy {row[4]:.6f}.")
            except Exception:
                (ROOT / f"{name}.err.log").write_text(traceback.format_exc())
                log(f"Failed {name}; see {name}.err.log.")
                raise
        winner = max(rows, key=lambda row: (row[3], -row[5]))
        log(f"Validation selection: {winner[0]}, macro-F1 {winner[3]:.6f}.")


if __name__ == "__main__":
    main()
