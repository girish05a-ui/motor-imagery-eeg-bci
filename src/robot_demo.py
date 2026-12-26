"""Run from the repository root with python -m src.robot_demo."""
import json
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

from src.replay_trial import REPO, HANDOFF, replay
import numpy as np
import torch

torch.set_num_threads(1)
channels = json.loads((HANDOFF / "contract.json").read_text())["channels"]
records = {}
lock = Lock()
for subject in ("A08", "A09"):
    with np.load(REPO / "data/processed" / f"{subject}T_epochs.npz") as data:
        if data["channel_names"].tolist() != channels or data["X"].shape != (288, 22, 1000):
            raise ValueError(f"Unexpected EEG contract for {subject}")
        records[subject] = data["X"], data["y"]


def decode(subject, index):
    if subject not in records or not 0 <= index < 288:
        raise ValueError("Invalid trial")
    signals, labels = records[subject]
    epoch = signals[index]
    with lock:
        start = time.perf_counter()
        stages = {}
        predictions = replay(epoch, channels, include_cnn_lstm=True, stages=stages)
        duration = time.perf_counter() - start
    indices = [channels.index("EEG-"+name) for name in ("C3", "Cz", "C4")]
    traces = epoch[indices]
    return dict(predictions=predictions, cue=int(labels[index]),
                filtered=(stages["filtered"][indices]*1e6).round(3).tolist(),
                normalized=stages["normalized"][indices].round(4).tolist(),
                microvolts=(traces*1e6).round(3).tolist(), ms=round(duration*1000))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            if self.path == "/dashboard":
                body = (HANDOFF / "presentation/dashboard.html").read_bytes()
                mime = "text/html"
            elif self.path in ("/", "/three.module.min.js", "/scene.js", "/warehouse.js"):
                path = REPO / "phase2" / (self.path[1:] or "index.html")
                body = path.read_bytes()
                mime = "text/html" if self.path == "/" else "text/javascript"
            elif self.path.startswith("/trial/"):
                _, _, subject, index = self.path.split("/")
                body = json.dumps(decode(subject, int(index))).encode()
                mime = "application/json"
            else:
                return self.send_error(404)
        except ValueError:
            return self.send_error(400)
        except Exception:
            traceback.print_exc()
            return self.send_error(500)
        self.send_response(200)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server:
        print("Open http://127.0.0.1:8765", flush=True)
        server.serve_forever()
