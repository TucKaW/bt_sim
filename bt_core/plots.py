"""Визуализация: графики сравнения фильтров (PNG)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"EKF": "#c0392b", "UKF": "#2471a3", "CDKF": "#1e8449"}
STY = {"EKF": "-", "UKF": "--", "CDKF": "-."}


def rmse_plot(S, path, q="beta", ylabel="СКО β, кг/м²"):
    hb = np.array(S["h_bins"]) / 1e3 + 1.25
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=130)
    for n, f in S["filters"].items():
        y = np.array([np.nan if v is None else v for v in f["rmse"][q]], float)
        ax.plot(hb, y, STY[n], color=COL[n], lw=1.8, label=n)
    ax.set_xlabel("Высота, км"); ax.set_ylabel(ylabel); ax.invert_xaxis()
    ax.grid(alpha=.3); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fail_plot(S, path):
    bins = S["beta_bins"]; lab = [f"{a//1000}–{b//1000}" for a, b in zip(bins[:-1], bins[1:])]
    x = np.arange(len(lab)); w = 0.26
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=130)
    for j, (n, f) in enumerate(S["filters"].items()):
        y = [100 * b / a if a else 0 for a, b in f["fail_by_beta"]]
        ax.bar(x + (j - 1) * w, y, w, color=COL[n], label=n)
    ax.set_xticks(x); ax.set_xticklabels(lab)
    ax.set_xlabel("Истинный β, тыс. кг/м²"); ax.set_ylabel("Доля неудач, %")
    ax.grid(axis="y", alpha=.3); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def run_plot(run, path):
    xt = run["x_true"]; t = np.arange(1, len(xt) + 1) * 0.5
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.2), dpi=130)
    axs[0].plot(t, xt[:, 0] / 1e3, "k", lw=2.2, label="истина")
    axs[1].plot(t, xt[:, 2], "k", lw=2.2, label="истина")
    for n, f in run["filters"].items():
        axs[0].plot(t, f["est"][:, 0] / 1e3, STY[n], color=COL[n], lw=1.4, label=n)
        axs[1].plot(t, f["est"][:, 2], STY[n], color=COL[n], lw=1.4, label=n)
    axs[0].set_ylabel("Высота, км"); axs[1].set_ylabel("β, кг/м²")
    for a in axs:
        a.set_xlabel("Время, с"); a.grid(alpha=.3)
    axs[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
