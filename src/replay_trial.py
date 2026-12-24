"""Cue-aligned offline replay. CLI runs the synthetic handoff check."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.signal import butter, filtfilt
from src.models.eegnet import EEGNet
from src.models.csp_lda import classify

REPO = Path(__file__).resolve().parents[1]
HANDOFF = REPO / "handoff"


def replay(epoch_volts, channel_names, include_cnn_lstm=False, *, stages=None):
    spec = json.loads((HANDOFF/"contract.json").read_text())
    if list(channel_names) != spec["channels"]:
        raise ValueError("Channel order differs from the training archive")
    x = np.asarray(epoch_volts, dtype=np.float32)
    if x.shape != (22,1000) or not np.isfinite(x).all():
        raise ValueError("Expected one finite 22 x 1000 EEG epoch in volts")
    b,a = butter(4,[8,30],btype="bandpass",fs=250)
    filtered = filtfilt(b,a,x,axis=-1).astype(np.float32)
    v = filtered[:,125:875]
    v = (v-np.asarray(spec["mean"],np.float32)[:,None])/np.asarray(spec["std"],np.float32)[:,None]
    if stages is not None:
        stages.update(filtered=filtered, normalized=v)
    model = EEGNet().eval()
    ck = torch.load(REPO/"results/selected_eegnet_baseline/model_weights.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(ck["model_state_dict"])
    with torch.no_grad():
        eeg = int(model(torch.from_numpy(v)[None,None]).argmax(1).item())
    with np.load(REPO/"results/paired_benchmark/csp_lda/replay_model.npz") as state:
        csp = int(classify(v[None],state)[0])
    output = {"eegnet":eeg, "csp_lda":csp}
    if include_cnn_lstm:
        from src.models.cnn_lstm import CNNLSTM
        recurrent = CNNLSTM(hidden=64).eval()
        ck = torch.load(REPO/"results/cnn_lstm_tuning/hidden64/best_validation.pt",
                        map_location="cpu", weights_only=True)
        assert ck["epoch"] == 111
        recurrent.load_state_dict(ck["model_state_dict"])
        with torch.no_grad():
            output["cnn_lstm"] = int(recurrent(torch.from_numpy(v)[None,None]).argmax(1).item())
    return output


if __name__ == "__main__":
    spec = json.loads((HANDOFF/"contract.json").read_text())
    fixture = np.random.default_rng(42).normal(0,1e-5,(22,1000)).astype(np.float32)
    print(json.dumps(replay(fixture,spec["channels"])))
