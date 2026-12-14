"""Веб-интерфейс BT-Sim (Flask)."""
import os, sys, threading
from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, jsonify, send_file, abort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bt_core import __version__
from bt_core.scenario import Scenario, FILTER_NAMES
from bt_core.storage import ResultStore
from bt_core.experiment import ExperimentManager
from bt_core.metrics import summarize
from bt_core import plots

BASE = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("BT_RESULTS", BASE / "results"))
SCENARIOS = Path(os.environ.get("BT_SCENARIOS", BASE / "scenarios"))
WORKERS = int(os.environ.get("BT_WORKERS", "2"))

app = Flask(__name__)
store = ResultStore(RESULTS)
manager = ExperimentManager(store, workers=WORKERS)


def finish(sid):
    sc = store.scenario(sid)
    S = summarize(sc, store.runs(sid))
    store.save_summary(sid, S)
    d = store.path(sid)
    plots.rmse_plot(S, d / "rmse_beta.png")
    plots.rmse_plot(S, d / "rmse_v.png", q="v", ylabel="СКО скорости, м/с")
    plots.fail_plot(S, d / "fail_beta.png")


def background(sc, sid):
    manager.run(sc, sid)
    finish(sid)


def scenario_files():
    return sorted(SCENARIOS.glob("*.json"))


@app.context_processor
def inject():
    return {"version": __version__}


@app.route("/")
def index():
    series = store.list_series()
    scen = [(p.stem, Scenario.load(p)) for p in scenario_files()]
    return render_template("index.html", series=series[:6], n_series=len(series), scenarios=scen)


@app.route("/series/new", methods=["GET", "POST"])
def new_series():
    base = request.args.get("scenario")
    sc = Scenario.load(SCENARIOS / f"{base}.json") if base and (SCENARIOS / f"{base}.json").exists() else Scenario()
    errors = []
    if request.method == "POST":
        f = request.form
        try:
            sc = Scenario(name=f["name"], h0=float(f["h0"]) * 1e3, v0=float(f["v0"]), beta0=float(f["beta0"]),
                          sigma_h0=float(f["sigma_h0"]), sigma_v0=float(f["sigma_v0"]), sigma_beta0=float(f["sigma_beta0"]),
                          radar_offset=float(f["radar_offset"]) * 1e3, period=float(f["period"]), sigma_r=float(f["sigma_r"]),
                          sigma_acc=float(f["sigma_acc"]), sigma_dbeta=float(f["sigma_dbeta"]),
                          n_runs=int(f["n_runs"]), seed=int(f["seed"]), filters=f.getlist("filters"))
        except (KeyError, ValueError):
            errors = ["Проверьте поля: все параметры должны быть числами"]
        if not errors:
            errors = sc.validate()
        if not errors:
            sid = store.create_series(sc)
            store.set_status(sid, "queued", 0, sc.n_runs)
            threading.Thread(target=background, args=(sc, sid), daemon=True).start()
            return redirect(url_for("series", sid=sid))
    return render_template("new.html", sc=sc, errors=errors, all_filters=FILTER_NAMES,
                           scenarios=[p.stem for p in scenario_files()])


@app.route("/series/<sid>")
def series(sid):
    if not store.path(sid).exists():
        abort(404)
    cfg = store.config(sid); st = store.status(sid); S = store.summary(sid)
    failed = []
    if S:
        for r in store.runs(sid):
            bad = {n: f["status"] for n, f in r["filters"].items() if f["status"] != "ok"}
            if bad:
                failed.append((r["k"], r["beta_true"], bad))
    return render_template("series.html", cfg=cfg, st=st, S=S, sid=sid, failed=failed[:40], n_failed=len(failed))


@app.route("/api/series/<sid>/status")
def api_status(sid):
    return jsonify(store.status(sid))


@app.route("/series/<sid>/img/<name>")
def series_img(sid, name):
    p = store.path(sid) / name
    if p.suffix != ".png" or not p.exists():
        abort(404)
    return send_file(p)


@app.route("/series/<sid>/config.json")
def series_config(sid):
    return send_file(store.path(sid) / "config.json", as_attachment=True)


@app.route("/series/<sid>/run/<int:k>")
def run_view(sid, k):
    if not store.has_run(sid, k):
        abort(404)
    r = store.load_run(sid, k)
    img = store.path(sid) / f"run_{k:04d}.png"
    if not img.exists():
        plots.run_plot(r, img)
    return render_template("run.html", sid=sid, r=r, k=k, cfg=store.config(sid))


@app.route("/archive")
def archive():
    return render_template("archive.html", series=store.list_series())


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("BT_PORT", "8050")))
