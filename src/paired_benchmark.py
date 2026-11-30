"""Fixed CSP-LDA or EEGNet benchmark on the published development fold manifests."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from src.compare_cnn_lstm_folds import ROOT, log
from src.create_cross_subject_split import OUTPUT_ARCHIVE, _processed_dir, DEVELOPMENT_SUBJECTS
from src.models.eegnet import EEGNet
from src.train_cnn_lstm import CONFIG, run, metrics, evaluate, loader


def features(cov, filters):
    return np.log(np.maximum(np.einsum("fc,ncd,fd->nf", filters, cov, filters), 1e-12))


def covariance(x):
    v = x.astype(np.float64)
    v -= v.mean(axis=2, keepdims=True)
    c = v @ v.transpose(0, 2, 1)
    return c / np.maximum(c.trace(axis1=1, axis2=2)[:, None, None], 1e-12)


def fit_csp(cov, y):
    filters = []
    for k in range(4):
        a, b = cov[y == k].mean(0), cov[y != k].mean(0)
        _, w = eigh(a, a + b + 1e-8*np.eye(a.shape[0]))
        filters.extend(w[:, [0, -1]].T)
    filters = np.asarray(filters)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(features(cov, filters), y)
    return dict(filters=filters, coef=lda.coef_, intercept=lda.intercept_, classes=lda.classes_)


def classify(x, state):
    return state["classes"][(features(covariance(x), state["filters"]) @ state["coef"].T + state["intercept"]).argmax(1)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["csp_lda", "eegnet"])
    method = parser.parse_args().method
    root = Path("results/paired_benchmark") / method
    root.mkdir(parents=True, exist_ok=True)
    with np.load(_processed_dir()/OUTPUT_ARCHIVE) as z:
        def both(k):
            return np.concatenate([z[k+"_train"], z[k+"_val"]])
        x, y, ids, subjects = (
            np.concatenate([z["X_train_windowed"],z["X_val_windowed"]]), both("y"), both("source_indices"), both("subject_ids"))
        if method == "csp_lda" and not (root/"replay_model.npz").exists():
            state = fit_csp(covariance(z["X_train_norm_windowed"]), z["y_train"])
            np.savez(root/"replay_model.npz", **state)
    lookup = {int(k): i for i,k in enumerate(ids)}
    assert set(subjects)==set(DEVELOPMENT_SUBJECTS) and len(lookup)==2016
    for subject in DEVELOPMENT_SUBJECTS:
        out = root/subject
        if (out/"outer_metrics.json").exists():
            continue
        with np.load(ROOT/subject/"fold.npz") as f:
            parts = {}
            for part in ("train","val","outer"):
                ix = [lookup[int(k)] for k in f[part]]
                assert np.all((subjects[ix] == subject) == (part=="outer"))
                parts[part] = ((x[ix]-f["mean"])/f["std"], y[ix], None)
            outer_ids = f["outer"]
        xt, yt, _ = parts["outer"]
        log(f"Starting {method} {subject} using original fold manifest.")
        if method == "eegnet":
            cfg = {k:CONFIG[k] for k in ("seed","batch_size","lr","weight_decay","max_epochs","patience","threads","window","dataset","device")}
            cfg.update(architecture="EEGNet defaults", validation_only=True, outer_participant=subject)
            if not (out/"metrics.json").exists():
                run(out,(out/"last.pt").exists(),cfg,lambda part,**kw:parts[part],EEGNet)
            model = EEGNet()
            model.load_state_dict(torch.load(out/"best_validation.pt", weights_only=True)["model_state_dict"])
            _, _, pred = evaluate(model,loader(xt,yt,32),"cpu")
        else:
            out.mkdir(exist_ok=True)
            state = fit_csp(covariance(parts["train"][0]), parts["train"][1])
            np.savez(out/"model.npz", **state)
            pred = classify(xt,state)
        score = metrics(yt,pred)
        np.savez(out/"outer_predictions.npz",source_indices=outer_ids,y_true=yt,y_pred=pred)
        (out/"outer_metrics.json").write_text(json.dumps(score,indent=2))
        log(f"{method} {subject} accuracy {score['accuracy']:.6f}, macro-F1 {score['macro_f1']:.6f}.")


if __name__ == "__main__":
    main()
