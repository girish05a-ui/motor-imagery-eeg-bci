import numpy as np
from src.robot_demo import decode, HANDOFF

def test_all_recorded_trials():
    with np.load(HANDOFF/"presentation/scoring.npz") as z:
        for i in range(576):
            subject = str(z["subjects"][i])
            index = int(z["source_ids"][i]) - {"A08":2016, "A09":2304}[subject]
            result = decode(subject,index)
            assert result["cue"] == z["y_true"][i]
            assert result["predictions"] == {m:int(z[m][i]) for m in ("eegnet","cnn_lstm","csp_lda")}, (subject,index)
            assert np.shape(result["microvolts"]) == (3,1000)
            assert np.shape(result["filtered"]) == (3,1000)
            assert np.shape(result["normalized"]) == (3,750)
            for key in ("filtered","normalized","microvolts"):
                assert np.isfinite(result[key]).all()
