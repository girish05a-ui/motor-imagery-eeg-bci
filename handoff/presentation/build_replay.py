from pathlib import Path
import json
import numpy as np

root = Path("handoff/presentation")
rows = json.loads((root/"commands.json").read_text())
models = ["csp_lda", "eegnet", "cnn_lstm"]
with np.load(root/"scoring.npz") as archive:
    assert len(rows) == len(set(archive["source_ids"])) == 576
    for key, field in [("source_id","source_ids"), ("participant","subjects")] + [(m,m) for m in models]:
        np.testing.assert_array_equal([r[key] for r in rows], archive[field])
    for subject in ["A08","A09"]:
        mask = archive["subjects"] == subject
        np.testing.assert_array_equal(np.bincount(archive["y_true"][mask]), [72]*4)
        print(subject, [int((archive[m][mask]==archive["y_true"][mask]).sum()) for m in models])
    trials = [[r["source_id"], r["participant"], int(y), *(r[m] for m in models)]
              for r,y in zip(rows,archive["y_true"])]
    assert all(0 <= value <= 3 for row in trials for value in row[2:])
    print([sum(t[i]==t[2] for t in trials) for i in range(3,6)])
(root/"replay.html").write_text((root/"template.html").read_text(encoding="utf8").replace("/*TRIALS*/",json.dumps(trials)),encoding="utf8")
