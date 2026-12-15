from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

def _phi(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

def _Phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

class AmountDistribution:
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        raise NotImplementedError

    def expected_value(self) -> float:
        raise NotImplementedError

    def second_moment(self) -> float:
        raise NotImplementedError

    def to_dict(self) -> dict:
        raise NotImplementedError

@dataclass(frozen=True)
class NormalAmount(AmountDistribution):
    mu: float = 500.0
    sigma: float = 250.0
    min_amount: float = 1.0

    def __post_init__(self) -> None:
        if self.sigma <= 0:
            raise ValueError("sigma має бути > 0")

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        a = self._alpha()
        if a <= 0.5:
            out = rng.normal(self.mu, self.sigma, size)
            bad = out < self.min_amount
            while bad.any():
                out[bad] = rng.normal(self.mu, self.sigma, int(bad.sum()))
                bad = out < self.min_amount
            return out
        lam = (a + math.sqrt(a * a + 4.0)) / 2.0
        z = np.empty(size)
        todo = np.arange(size)
        while todo.size:
            cand = a + rng.exponential(1.0 / lam, todo.size)
            ok = rng.random(todo.size) <= np.exp(-0.5 * (cand - lam) ** 2)
            z[todo[ok]] = cand[ok]
            todo = todo[~ok]
        return self.mu + self.sigma * z

    def _alpha(self) -> float:
        return (self.min_amount - self.mu) / self.sigma

    def expected_value(self) -> float:
        a = self._alpha()
        z = 1.0 - _Phi(a)
        return self.mu + self.sigma * _phi(a) / z

    def second_moment(self) -> float:
        a = self._alpha()
        z = 1.0 - _Phi(a)
        lam = _phi(a) / z
        var = self.sigma ** 2 * (1.0 + a * lam - lam ** 2)
        return var + self.expected_value() ** 2

    def to_dict(self) -> dict:
        return {"type": "normal", "mu": self.mu, "sigma": self.sigma, "min_amount": self.min_amount}

@dataclass(frozen=True)
class DiscreteAmount(AmountDistribution):
    values: Sequence[float] = (100.0, 200.0, 500.0)
    probs: Sequence[float] | None = None

    def __post_init__(self) -> None:
        if len(self.values) == 0:
            raise ValueError("values не може бути порожнім")
        if self.probs is not None:
            if len(self.probs) != len(self.values):
                raise ValueError("probs і values мають бути однакової довжини")
            if abs(sum(self.probs) - 1.0) > 1e-9 or min(self.probs) < 0:
                raise ValueError("probs мають бути невід'ємними й давати в сумі 1")

    def _p(self) -> np.ndarray:
        if self.probs is None:
            return np.full(len(self.values), 1.0 / len(self.values))
        return np.asarray(self.probs, dtype=float)

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.choice(np.asarray(self.values, dtype=float), size=size, p=self._p())

    def expected_value(self) -> float:
        return float(np.dot(self._p(), np.asarray(self.values, dtype=float)))

    def second_moment(self) -> float:
        v = np.asarray(self.values, dtype=float)
        return float(np.dot(self._p(), v * v))

    def to_dict(self) -> dict:
        return {"type": "discrete", "values": list(self.values),
                "probs": None if self.probs is None else list(self.probs)}

@dataclass(frozen=True)
class LogNormalAmount(AmountDistribution):
    median: float = 200.0
    sigma: float = 1.0

    def __post_init__(self) -> None:
        if self.median <= 0 or self.sigma <= 0:
            raise ValueError("median і sigma мають бути > 0")

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.lognormal(math.log(self.median), self.sigma, size)

    def expected_value(self) -> float:
        return self.median * math.exp(self.sigma ** 2 / 2.0)

    def second_moment(self) -> float:
        return self.median ** 2 * math.exp(2.0 * self.sigma ** 2)

    def to_dict(self) -> dict:
        return {"type": "lognormal", "median": self.median, "sigma": self.sigma}

def distribution_from_dict(d: dict) -> AmountDistribution:
    kind = d.get("type")
    if kind == "normal":
        return NormalAmount(mu=d.get("mu", 500.0), sigma=d.get("sigma", 250.0),
                            min_amount=d.get("min_amount", 1.0))
    if kind == "discrete":
        return DiscreteAmount(values=tuple(d["values"]),
                              probs=None if d.get("probs") is None else tuple(d["probs"]))
    if kind == "lognormal":
        return LogNormalAmount(median=d["median"], sigma=d["sigma"])
    raise ValueError(f"Невідомий тип розподілу: {kind!r}")
