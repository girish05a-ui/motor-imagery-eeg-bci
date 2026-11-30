import json
import numpy as np
import pytest
from src.replay_trial import HANDOFF, replay


def test_packaged_replay():
    channels = json.loads((HANDOFF/"contract.json").read_text())["channels"]
    x = np.random.default_rng(42).normal(0,1e-5,(22,1000)).astype(np.float32)
    assert replay(x,channels) == {"eegnet":2, "csp_lda":0}
    with pytest.raises(ValueError):
        replay(x,channels[::-1])
    with pytest.raises(ValueError):
        replay(x[:,:500],channels)
