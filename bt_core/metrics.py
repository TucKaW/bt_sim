"""Расчёт показателей качества сопровождения по ансамблю реализаций."""
import numpy as np

BIN = 2500.0
BETA_BINS = [1000, 2000, 3000, 4000, 5000, 6000, 10000]


def summarize(sc, runs):
    runs = list(runs)
    names = sc.filters
    S = {"n_runs": len(runs), "filters": {}, "beta_bins": BETA_BINS}
    ok_all = [r for r in runs if all(r["filters"][n]["status"] == "ok" for n in names)]
    S["n_common_ok"] = len(ok_all)
    hb = np.arange(2500.0, 62500.0, BIN)
    S["h_bins"] = hb.tolist()
    for n in names:
        st = [r["filters"][n]["status"] for r in runs]
        fails = sum(s != "ok" for s in st)
        # СКО по высотным слоям – только реализации, где сошлись все фильтры
        sq = {c: [[], [], []] for c in range(len(hb))}
        nees = []; imp = {40e3: [], 30e3: [], 20e3: [], 10e3: []}; tst = []
        for r in ok_all:
            f = r["filters"][n]; xt = r["x_true"]; e = xt - f["est"]
            idx = np.clip(((xt[:, 0] - 2500.0) // BIN).astype(int), 0, len(hb) - 1)
            for j, c in enumerate(idx):
                for q in range(3):
                    sq[c][q].append(e[j, q] ** 2)
            nees.extend(f["nees"][np.isfinite(f["nees"])].tolist())
            for hc, v in f["impact"].items():
                imp[float(hc)].append(v ** 2)
            tst.append(f["t_step"])
        rmse = {q: [float(np.sqrt(np.mean(sq[c][i]))) if sq[c][i] else None for c in range(len(hb))]
                for i, q in enumerate(("h", "v", "beta"))}
        mid = [c for c in range(len(hb)) if 10e3 <= hb[c] < 20e3]
        v1020 = [sq[c][1] for c in mid]
        v1020 = float(np.sqrt(np.mean(sum(v1020, [])))) if any(v1020) else None
        # доля неудач по интервалам истинного beta
        by_beta = []
        for lo, hi in zip(BETA_BINS[:-1], BETA_BINS[1:]):
            sel = [r for r in runs if lo <= r["beta_true"] < hi]
            by_beta.append([len(sel), sum(r["filters"][n]["status"] != "ok" for r in sel)])
        S["filters"][n] = {
            "fail_share": fails / max(len(runs), 1),
            "n_fail": fails,
            "n_numeric": st.count("numeric_failure"),
            "n_diverged": st.count("diverged"),
            "rmse_v_10_20": v1020,
            "nees_median": float(np.median(nees)) if nees else None,
            "impact_rmse": {str(int(k)): (float(np.sqrt(np.mean(v))) if v else None) for k, v in imp.items()},
            "t_step_ms": 1e3 * float(np.mean(tst)) if tst else None,
            "rmse": rmse,
            "fail_by_beta": by_beta,
        }
    return S
