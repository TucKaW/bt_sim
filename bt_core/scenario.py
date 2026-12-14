"""Сценарий моделирования: параметры цели, РЛС, фильтров и серии."""
from dataclasses import dataclass, field, asdict
import json
from pathlib import Path

FILTER_NAMES = ("EKF", "UKF", "CDKF")


@dataclass
class Scenario:
    name: str = "Атмосферный участок, вертикальное падение"
    # цель: средние начальные значения и их СКО
    h0: float = 60e3            # высота, м
    v0: float = -3000.0         # вертикальная скорость, м/с
    beta0: float = 4000.0       # баллистический коэффициент, кг/м^2
    sigma_h0: float = 300.0
    sigma_v0: float = 100.0
    sigma_beta0: float = 1500.0
    beta_min: float = 1000.0    # нижняя граница beta при розыгрыше
    h_stop: float = 2000.0      # высота окончания сопровождения, м
    # РЛС
    radar_offset: float = 30e3  # горизонтальное удаление РЛС, м
    period: float = 0.5         # период обзора, с
    sigma_r: float = 30.0       # СКО дальности, м
    # модель фильтров
    sigma_acc: float = 1.0      # СКО шума ускорения, м/с^2
    sigma_dbeta: float = 2.0    # СКО приращения beta за обзор, кг/м^2
    substeps: int = 10          # шагов РК4 на период обзора
    # серия
    n_runs: int = 300
    seed: int = 12345
    filters: list = field(default_factory=lambda: list(FILTER_NAMES))
    div_threshold: float = 500.0  # порог ошибки высоты в конце, м

    def validate(self):
        errs = []
        if self.h0 <= self.h_stop:
            errs.append("Начальная высота должна быть больше высоты окончания сопровождения")
        if self.v0 >= 0:
            errs.append("Цель должна снижаться: v0 < 0")
        if self.period <= 0 or self.substeps < 1:
            errs.append("Период обзора и число шагов интегрирования должны быть положительными")
        if self.sigma_r <= 0:
            errs.append("СКО дальности должно быть положительным")
        if not 1 <= self.n_runs <= 5000:
            errs.append("Число реализаций должно быть от 1 до 5000")
        bad = [f for f in self.filters if f not in FILTER_NAMES]
        if bad or not self.filters:
            errs.append("Неизвестный или пустой список фильтров: %s" % ", ".join(bad))
        return errs

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
