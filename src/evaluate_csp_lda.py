"""Build the presentation replay from frozen models and published prediction files."""
import json
import hashlib
from pathlib import Path

import numpy as np
from src.create_cross_subject_split import OUTPUT_ARCHIVE, _processed_dir
from src.models.csp_lda import classify
from src.train_eegnet import metrics


def main():
    results = Path("results")
    model = results/"paired_benchmark/csp_lda/replay_model.npz"
    with np.load(_processed_dir()/OUTPUT_ARCHIVE) as data, np.load(model) as weights:
        y = data["y_test"]
        subjects = data["subject_ids_test"]
        ids = data["source_indices_test"]
        assert set(subjects)=={"A08","A09"} and len(np.unique(ids))==len(y)==576
        preds = {"csp_lda":classify(data["X_test_norm_windowed"],weights)}
    for name, directory in [("eegnet","selected_eegnet_baseline"),("cnn_lstm","cnn_lstm_tuning/hidden64/final_evaluation")]:
        with np.load(results/directory/"test_predictions.npz") as z:
            assert np.array_equal(y,z["y_true"]) and np.array_equal(subjects,z["subject_ids"])
            preds[name] = z["y_pred"]
    scores = {name: {s:metrics(y[mask],p[mask]) for s,mask in
                     [("pooled",np.ones(len(y),bool)),("A08",subjects=="A08"),("A09",subjects=="A09")]}
              for name,p in preds.items()}
    out = Path("handoff/presentation")
    out.mkdir(exist_ok=False)
    (out/"metrics.json").write_text(json.dumps(scores,indent=2))
    (out/"commands.json").write_text(json.dumps([dict(source_id=int(idx),participant=str(subjects[i]),
        **{name:int(p[i]) for name,p in preds.items()}) for i,idx in enumerate(ids)]))
    np.savez_compressed(out/"scoring.npz",source_ids=ids,subjects=subjects,y_true=y,**preds)
    print("Frozen CSP SHA256",hashlib.sha256(model.read_bytes()).hexdigest())
    for name, by in scores.items():
        print(name,[(s,round(v["accuracy"],6),round(v["macro_f1"],6)) for s,v in by.items()])


if __name__=="__main__":
    main()
