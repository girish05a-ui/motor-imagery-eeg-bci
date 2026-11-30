"""Final evaluation of the fixed validation winner, run from the repository root."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.load_data import DATASET_ARCHIVES, _get_processed_dir, load_split_data
from src.models.cnn_lstm import CNNLSTM
from src.train_eegnet import evaluate, loader, metrics


def main():
    run = Path("results/cnn_lstm_tuning/hidden64")
    config = json.loads((run / "config.json").read_text())
    path = run / "best_validation.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == 111 and config["hidden"] == 64
    torch.set_num_threads(config["threads"])
    model = CNNLSTM(config["filters"], config["hidden"], config["dropout"], config["layers"])
    model.load_state_dict(checkpoint["model_state_dict"])
    out = run / "final_evaluation"
    out.mkdir(exist_ok=False)
    x, labels, _ = load_split_data("test", dataset=config["dataset"], window=config["window"])
    with np.load(_get_processed_dir() / DATASET_ARCHIVES["cross_subject"]) as archive:
        subjects = archive["subject_ids_test"]
    assert len(labels) == len(subjects) and set(subjects) == {"A08", "A09"}
    loss, y, p = evaluate(model, loader(x, labels, config["batch_size"]), "cpu")
    assert np.array_equal(y, labels)
    np.savez_compressed(out / "test_predictions.npz", y_true=y, y_pred=p, subject_ids=subjects)
    report = dict(epoch=checkpoint["epoch"], checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  test_loss=loss, test=metrics(y, p), test_per_subject={
                      s: metrics(y[subjects == s], p[subjects == s]) for s in sorted(set(subjects))})
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    for label, scores in {"pooled": report["test"], **report["test_per_subject"]}.items():
        print(label, scores["accuracy"], scores["macro_f1"], scores["confusion_matrix"])


if __name__ == "__main__":
    main()
