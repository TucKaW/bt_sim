"""Хранилище результатов: каталог серии с конфигурацией, статусом и файлами реализаций."""
import json, pickle, time
from datetime import datetime
from pathlib import Path

from .scenario import Scenario
from . import __version__


class ResultStore:
    def __init__(self, root):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)

    def create_series(self, sc):
        sid = datetime.now().strftime("S%Y%m%d-%H%M%S")
        d = self.root / sid; (d / "runs").mkdir(parents=True)
        meta = {"id": sid, "created": datetime.now().isoformat(timespec="seconds"),
                "version": __version__, "scenario": sc.to_dict()}
        (d / "config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return sid

    def path(self, sid):
        return self.root / sid

    def config(self, sid):
        return json.loads((self.path(sid) / "config.json").read_text(encoding="utf-8"))

    def scenario(self, sid):
        return Scenario.from_dict(self.config(sid)["scenario"])

    def _run_file(self, sid, k):
        return self.path(sid) / "runs" / f"run_{k:04d}.pkl"

    def has_run(self, sid, k):
        return self._run_file(sid, k).exists()

    def save_run(self, sid, res):
        f = self._run_file(sid, res["k"]); tmp = f.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(res, fh)
        tmp.replace(f)                     # запись атомарна: файл реализации либо целый, либо его нет

    def load_run(self, sid, k):
        with open(self._run_file(sid, k), "rb") as fh:
            return pickle.load(fh)

    def runs(self, sid):
        for f in sorted((self.path(sid) / "runs").glob("run_*.pkl")):
            with open(f, "rb") as fh:
                yield pickle.load(fh)

    def set_status(self, sid, state, done, total):
        st = {"state": state, "done": done, "total": total, "updated": time.time()}
        (self.path(sid) / "status.json").write_text(json.dumps(st), encoding="utf-8")

    def status(self, sid):
        f = self.path(sid) / "status.json"
        return json.loads(f.read_text()) if f.exists() else {"state": "new", "done": 0, "total": 0}

    def list_series(self):
        out = []
        for d in sorted(self.root.iterdir(), reverse=True):
            if (d / "config.json").exists():
                c = json.loads((d / "config.json").read_text(encoding="utf-8"))
                c["status"] = self.status(d.name)
                out.append(c)
        return out

    def save_summary(self, sid, summary):
        (self.path(sid) / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    def summary(self, sid):
        f = self.path(sid) / "summary.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
