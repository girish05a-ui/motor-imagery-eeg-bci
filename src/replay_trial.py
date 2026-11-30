"""Cue-aligned offline replay. CLI runs the synthetic handoff check."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.signal import butter, filtfilt
from src.models.eegnet import EEGNet
from src.paired_benchmark import classify

REPO = Path(__file__).resolve().parents[1]
HANDOFF = REPO / "handoff"


def replay(epoch_volts, channel_names):
    spec = json.loads((HANDOFF/"contract.json").read_text())
    if list(channel_names) != spec["channels"]:
        raise ValueError("Channel order differs from the training archive")
    x = np.asarray(epoch_volts, dtype=np.float32)
    if x.shape != (22,1000) or not np.isfinite(x).all():
        raise ValueError("Expected one finite 22 x 1000 EEG epoch in volts")
    b,a = butter(4,[8,30],btype="bandpass",fs=250)
    v = filtfilt(b,a,x,axis=-1).astype(np.float32)[:,125:875]
    v = (v-np.asarray(spec["mean"],np.float32)[:,None])/np.asarray(spec["std"],np.float32)[:,None]
    model = EEGNet().eval()
    ck = torch.load(REPO/"results/selected_eegnet_baseline/model_weights.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(ck["model_state_dict"])
    with torch.no_grad():
        eeg = int(model(torch.from_numpy(v)[None,None]).argmax(1).item())
    with np.load(REPO/"results/paired_benchmark/csp_lda/replay_model.npz") as state:
        csp = int(classify(v[None],state)[0])
    return {"eegnet":eeg, "csp_lda":csp}


if __name__ == "__main__":
    spec = json.loads((HANDOFF/"contract.json").read_text())
    fixture = np.random.default_rng(42).normal(0,1e-5,(22,1000)).astype(np.float32)
    print(json.dumps(replay(fixture,spec["channels"])))
