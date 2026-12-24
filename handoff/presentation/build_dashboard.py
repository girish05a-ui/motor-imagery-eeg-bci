from pathlib import Path
import json

root = Path(__file__).resolve().parent
scores = json.loads((root / "metrics.json").read_text())
template = (root / "dashboard.template.html").read_text(encoding="utf-8-sig")
(root / "dashboard.html").write_text(
    template.replace("/*METRICS*/", json.dumps(scores)), encoding="utf-8"
)
