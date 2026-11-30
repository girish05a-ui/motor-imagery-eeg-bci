import torch
import pytest
from src.models.cnn_lstm import CNNLSTM


def test_validation_only(tmp_path, monkeypatch):
    import numpy as np
    from src import train_cnn_lstm as trainer
    parts = []
    def synthetic(part, **kwargs):
        assert part in ("train", "val")
        parts.append(part)
        return np.ones((4,22,750), dtype="float32"), np.arange(4), None
    monkeypatch.setattr(trainer, "load_split_data", synthetic)
    out = tmp_path / "variant"
    trainer.run(out, False, dict(trainer.CONFIG, max_epochs=1, hidden=32, layers=2, validation_only=True))
    assert parts == ["train", "val"]
    assert (out / "metrics.json").is_file() and not (out / "test_predictions.npz").exists()


def test_sequence_gradient_and_eval():
    model = CNNLSTM()
    x = torch.randn(4, 1, 22, 750)
    assert model.features(x[:, 0]).shape == (4, 16, 50)
    logits = model(x)
    assert logits.shape == (4, 4)
    torch.nn.functional.cross_entropy(logits, torch.arange(4)).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    model.eval()
    assert torch.equal(model(x), model(x))


def test_interrupted_training(tmp_path, monkeypatch):
    import json
    import numpy as np
    import pytest
    from src import train_cnn_lstm as trainer

    x = np.random.default_rng(42).normal(size=(4, 22, 750)).astype("float32")
    monkeypatch.setattr(trainer, "load_split_data", lambda *a, **kw: (x, np.arange(4), None))
    monkeypatch.setattr(trainer, "_get_processed_dir", lambda: tmp_path)
    np.savez(tmp_path / trainer.DATASET_ARCHIVES["cross_subject"], subject_ids_test=["A08","A08","A09","A09"])
    cfg = dict(trainer.CONFIG, max_epochs=2)
    trainer.run(tmp_path / "control", False, cfg)
    writer = trainer.write_history
    out = tmp_path / "resumed"
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "write_history", lambda *a: pytest.fail("interrupt"))
        with pytest.raises(pytest.fail.Exception):
            trainer.run(out, False, cfg)
    trainer.run(out, True, cfg)
    assert json.loads((out / "metrics.json").read_text()) == json.loads((tmp_path / "control/metrics.json").read_text())
    assert [json.loads(s)["epoch"] for s in (out / "history.jsonl").read_text().splitlines()] == [1, 2]
