"""Библиотека фильтров с общим интерфейсом step(z) = прогноз + коррекция."""
import numpy as np


def safe_chol(P):
    P = (P + P.T) / 2
    try:
        return np.linalg.cholesky(P)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(P)
        return V @ np.diag(np.sqrt(np.maximum(w, 1e-9)))


def num_jacobian(fun, x):
    n = len(x); m = len(fun(x)); J = np.zeros((m, n))
    for i in range(n):
        d = 1e-5 * max(1.0, abs(x[i])); e = np.zeros(n); e[i] = d
        J[:, i] = (fun(x + e) - fun(x - e)) / (2 * d)
    return J


class KalmanFilterBase:
    name = "base"

    def __init__(self, models, x0, P0):
        self.m = models
        self.x = np.array(x0, float)
        self.P = np.array(P0, float)

    def _update(self, z, zp, Pzz, Pxz):
        K = Pxz @ np.linalg.inv(Pzz)
        self.x = self.x + K @ (z - zp)
        self.P = self.P - K @ Pzz @ K.T

    def step(self, z):
        raise NotImplementedError


class EKF(KalmanFilterBase):
    """Расширенный фильтр Калмана, якобианы – центральными разностями."""
    name = "EKF"

    def step(self, z):
        m = self.m
        F = num_jacobian(m.f, self.x)
        self.x = m.f(self.x); self.P = F @ self.P @ F.T + m.Q
        H = num_jacobian(m.h, self.x)
        Pzz = H @ self.P @ H.T + m.R
        self._update(z, m.h(self.x), Pzz, self.P @ H.T)


class UKF(KalmanFilterBase):
    """Сигма-точечный фильтр, масштабированный вариант (alpha=1, beta=2, kappa=0)."""
    name = "UKF"

    def __init__(self, models, x0, P0, alpha=1.0, beta=2.0, kappa=0.0):
        super().__init__(models, x0, P0)
        n = len(self.x); self.n = n
        self.lam = alpha * alpha * (n + kappa) - n
        self.Wm = np.full(2 * n + 1, 1 / (2 * (n + self.lam))); self.Wc = self.Wm.copy()
        self.Wm[0] = self.lam / (n + self.lam)
        self.Wc[0] = self.lam / (n + self.lam) + (1 - alpha * alpha + beta)

    def _sigmas(self):
        S = safe_chol(self.P) * np.sqrt(self.n + self.lam)
        return np.vstack([self.x, self.x + S.T, self.x - S.T])

    def step(self, z):
        m, Wm, Wc = self.m, self.Wm, self.Wc
        Y = np.array([m.f(s) for s in self._sigmas()])
        self.x = Wm @ Y; D = Y - self.x
        self.P = (Wc[:, None] * D).T @ D + m.Q
        X = self._sigmas(); Z = np.array([m.h(s) for s in X])
        zp = Wm @ Z; DZ = Z - zp; DX = X - self.x
        Pzz = (Wc[:, None] * DZ).T @ DZ + m.R
        self._update(z, zp, Pzz, (Wc[:, None] * DX).T @ DZ)


class CDKF(KalmanFilterBase):
    """Фильтр на центральных разностях (интерполяция Стирлинга, h = sqrt(3))."""
    name = "CDKF"
    hh = np.sqrt(3.0)

    def _transform(self, fun):
        x, hh = self.x, self.hh; n = len(x)
        S = safe_chol(self.P); y0 = fun(x)
        Yp = np.array([fun(x + hh * S[:, i]) for i in range(n)])
        Ym = np.array([fun(x - hh * S[:, i]) for i in range(n)])
        ym = (hh * hh - n) / (hh * hh) * y0 + (Yp + Ym).sum(0) / (2 * hh * hh)
        A = (Yp - Ym) / (2 * hh)
        B = (Yp + Ym - 2 * y0) * np.sqrt(hh * hh - 1) / (2 * hh * hh)
        return ym, A.T @ A + B.T @ B, S @ A

    def step(self, z):
        m = self.m
        self.x, P, _ = self._transform(m.f); self.P = P + m.Q
        zp, Pzz, Pxz = self._transform(m.h)
        self._update(z, zp, Pzz + m.R, Pxz)


REGISTRY = {"EKF": EKF, "UKF": UKF, "CDKF": CDKF}


def make_filter(name, models, x0, P0):
    return REGISTRY[name](models, x0, P0)
