"""Менеджер экспериментов: серия Монте-Карло в единых условиях для всех фильтров."""
import time
import numpy as np
from multiprocessing import Pool

from .models import Models
from .simulator import TargetSimulator, RadarSimulator
from .filters import make_filter
from .scenario import Scenario

CHECK_HEIGHTS = (40e3, 30e3, 20e3, 10e3)


def run_one(sc_dict, k):
    """Одна реализация: траектория и отметки формируются один раз и подаются всем фильтрам."""
    sc = Scenario.from_dict(sc_dict)
    m = Models(sc)
    rng = np.random.default_rng([sc.seed, k])      # зерно зависит только от общего зерна и номера
    target, radar = TargetSimulator(m), RadarSimulator(m)
    x0t = target.draw_initial(rng)
    xs = target.trajectory(x0t)
    zs = radar.measure(xs, rng)
    checks = {}
    for hc in CHECK_HEIGHTS:
        idx = np.nonzero(xs[:, 0] <= hc)[0]
        if len(idx):
            checks[hc] = int(idx[0])
    t_true = {hc: m.time_to_impact(xs[i].copy()) for hc, i in checks.items()}
    x_init = np.array([sc.h0, sc.v0, sc.beta0])
    P_init = np.diag([sc.sigma_h0 ** 2, sc.sigma_v0 ** 2, sc.sigma_beta0 ** 2])
    out = {"k": k, "x_true": xs, "beta_true": float(x0t[2]), "filters": {}}
    for name in sc.filters:
        flt = make_filter(name, m, x_init, P_init)
        est = np.full_like(xs, np.nan); nees = np.full(len(xs), np.nan)
        impact = {}; status = "ok"; t_spent = 0.0
        for i in range(len(xs)):
            t0 = time.perf_counter()
            try:
                flt.step(zs[i])
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                status = "numeric_failure"
            t_spent += time.perf_counter() - t0
            if status != "ok" or not np.all(np.isfinite(flt.x)):
                status = "numeric_failure"
                break
            est[i] = flt.x
            e = xs[i] - flt.x
            try:
                nees[i] = float(e @ np.linalg.solve(flt.P, e))
            except np.linalg.LinAlgError:
                pass
            for hc, ic in checks.items():
                if ic == i:
                    impact[hc] = m.time_to_impact(flt.x.copy()) - t_true[hc]
        if status == "ok" and abs(xs[-1, 0] - est[-1, 0]) > sc.div_threshold:
            status = "diverged"
        out["filters"][name] = {"est": est, "nees": nees, "status": status,
                                "impact": impact, "t_step": t_spent / max(i + 1, 1)}
    return out


class ExperimentManager:
    def __init__(self, store, workers=2):
        self.store = store
        self.workers = workers

    def run(self, sc, series_id=None, progress=None):
        errs = sc.validate()
        if errs:
            raise ValueError("; ".join(errs))
        sid = series_id or self.store.create_series(sc)
        todo = [k for k in range(sc.n_runs) if not self.store.has_run(sid, k)]
        self.store.set_status(sid, "running", sc.n_runs - len(todo), sc.n_runs)
        d = sc.to_dict()
        done = sc.n_runs - len(todo)
        with Pool(self.workers) as pool:
            for res in pool.imap_unordered(_worker, [(d, k) for k in todo]):
                self.store.save_run(sid, res)
                done += 1
                self.store.set_status(sid, "running", done, sc.n_runs)
                if progress:
                    progress(done, sc.n_runs)
        self.store.set_status(sid, "finished", done, sc.n_runs)
        return sid


def _worker(args):
    return run_one(*args)
