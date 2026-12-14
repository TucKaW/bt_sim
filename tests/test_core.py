"""Модульные и интеграционные тесты ядра bt_core."""
import numpy as np
import pytest
from bt_core.scenario import Scenario
from bt_core.models import Models, density, RHO0
from bt_core.filters import EKF, UKF, CDKF
from bt_core.simulator import TargetSimulator
from bt_core.experiment import run_one, ExperimentManager
from bt_core.metrics import summarize
from bt_core.storage import ResultStore


@pytest.fixture
def m():
    return Models(Scenario())


def test_density_at_ground_and_scale_height():
    assert density(0.0) == pytest.approx(RHO0)
    assert density(8400.0) == pytest.approx(RHO0 / np.e)


def test_free_fall_without_drag(m):
    # при очень большом beta торможения практически нет: v(t) = v0 - g t
    x = m.f(np.array([60e3, -3000.0, 1e12]), dt=1.0)
    assert x[1] == pytest.approx(-3000.0 - 9.81, abs=1e-3)


def test_drag_slows_light_target(m):
    light = m.f(np.array([10e3, -3000.0, 1000.0]))
    heavy = m.f(np.array([10e3, -3000.0, 10000.0]))
    assert abs(light[1]) < abs(heavy[1])


def test_range_measurement(m):
    assert m.h(np.array([40e3, 0, 0]))[0] == pytest.approx(50e3)


def test_trajectory_stops_at_h_stop(m):
    xs = TargetSimulator(m).trajectory(np.array([60e3, -3000.0, 4000.0]))
    assert xs[-1, 0] >= m.sc.h_stop and len(xs) > 30


@pytest.mark.parametrize("cls", [EKF, UKF, CDKF])
def test_filter_converges_on_noise_free_data(m, cls):
    xt = np.array([60e3, -3000.0, 4000.0])
    xs = TargetSimulator(m).trajectory(xt)
    f = cls(m, xt + [200.0, 50.0, 0.0], np.diag([300.0**2, 100.0**2, 1500.0**2]))
    for x in xs:
        f.step(m.h(x))
    assert abs(f.x[0] - xs[-1, 0]) < 100.0
    assert np.all(np.linalg.eigvalsh((f.P + f.P.T) / 2) > 0)


def test_same_measurements_for_all_filters():
    sc = Scenario(n_runs=1, seed=5)
    r1 = run_one(sc.to_dict(), 0)
    sc2 = Scenario(n_runs=1, seed=5, filters=["UKF"])
    r2 = run_one(sc2.to_dict(), 0)
    np.testing.assert_array_equal(r1["x_true"], r2["x_true"])
    np.testing.assert_allclose(r1["filters"]["UKF"]["est"], r2["filters"]["UKF"]["est"])


def test_seed_does_not_depend_on_order():
    d = Scenario(seed=7).to_dict()
    a = run_one(d, 3); run_one(d, 1); b = run_one(d, 3)
    np.testing.assert_array_equal(a["x_true"], b["x_true"])


def test_validation_rejects_bad_input():
    errs = Scenario(h0=1000.0, n_runs=0, filters=["KF"]).validate()
    assert len(errs) == 3


def test_series_resume_and_summary(tmp_path):
    store = ResultStore(tmp_path)
    sc = Scenario(n_runs=4, seed=3)
    sid = store.create_series(sc)
    store.save_run(sid, run_one(sc.to_dict(), 0))          # «обрыв» после первой реализации
    ExperimentManager(store, workers=1).run(sc, sid)        # продолжение с первого незаписанного номера
    assert len(list(store.runs(sid))) == 4 and store.status(sid)["state"] == "finished"
    S = summarize(sc, store.runs(sid))
    assert set(S["filters"]) == {"EKF", "UKF", "CDKF"} and S["n_runs"] == 4
