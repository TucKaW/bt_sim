"""Модели движения цели, атмосферы и измерений РЛС (общие для имитаторов и фильтров)."""
import numpy as np

G = 9.81
RHO0 = 1.225      # плотность у земли, кг/м^3
H_SCALE = 8400.0  # высота однородной атмосферы, м


def density(h):
    """Экспоненциальная модель атмосферы."""
    return RHO0 * np.exp(-h / H_SCALE)


class Models:
    """f(x), h(x), Q, R для вектора состояния x = (h, v, beta)."""

    def __init__(self, sc):
        self.sc = sc
        T = sc.period
        self.Q = np.diag([(sc.sigma_acc * T * T / 2) ** 2, (sc.sigma_acc * T) ** 2, sc.sigma_dbeta ** 2])
        self.R = np.array([[sc.sigma_r ** 2]])

    @staticmethod
    def deriv(x):
        h, v, b = x
        return np.array([v, -G + density(h) * v * v / (2.0 * b), 0.0])

    def f(self, x, dt=None, n=None):
        """Прогноз состояния на dt методом Рунге – Кутты 4-го порядка."""
        dt = self.sc.period if dt is None else dt
        n = self.sc.substeps if n is None else n
        s = dt / n
        d = self.deriv
        for _ in range(n):
            k1 = d(x); k2 = d(x + s / 2 * k1); k3 = d(x + s / 2 * k2); k4 = d(x + s * k3)
            x = x + s / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    def h(self, x):
        """Наклонная дальность от РЛС до цели."""
        return np.array([np.sqrt(self.sc.radar_offset ** 2 + x[0] ** 2)])

    def time_to_impact(self, x, tmax=200.0, step=0.05):
        """Прогноз времени до падения (h = 0) по модели без шумов."""
        t = 0.0
        while x[0] > 0 and t < tmax:
            xn = self.f(x, step, 1)
            if xn[0] <= 0:
                return t + step * x[0] / (x[0] - xn[0])
            x = xn; t += step
        return t
