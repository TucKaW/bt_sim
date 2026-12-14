"""Имитаторы полёта цели и РЛС."""
import numpy as np


class TargetSimulator:
    def __init__(self, models):
        self.m = models

    def draw_initial(self, rng):
        sc = self.m.sc
        mean = np.array([sc.h0, sc.v0, sc.beta0])
        cov = np.diag([sc.sigma_h0 ** 2, sc.sigma_v0 ** 2, sc.sigma_beta0 ** 2])
        x0 = mean + rng.multivariate_normal(np.zeros(3), cov)
        x0[2] = max(x0[2], sc.beta_min)
        return x0

    def trajectory(self, x0):
        """Истинные состояния в моменты обзоров до высоты окончания сопровождения."""
        xs, x = [], x0.copy()
        while True:
            x = self.m.f(x)
            if x[0] < self.m.sc.h_stop:
                break
            xs.append(x)
        return np.array(xs)


class RadarSimulator:
    def __init__(self, models):
        self.m = models

    def measure(self, xs, rng):
        s = self.m.sc.sigma_r
        return np.array([self.m.h(x) + rng.normal(0.0, s, 1) for x in xs])
