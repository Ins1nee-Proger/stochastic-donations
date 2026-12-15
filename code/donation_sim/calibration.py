from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .metrics import DEFAULT_KEYS, ks_distance, series_stats, stats_distance
from .model import ModelConfig, simulate

@dataclass(frozen=True)
class Parameter:
    name: str
    low: float
    high: float
    log_scale: bool = False

    def __post_init__(self) -> None:
        if not self.low < self.high:
            raise ValueError(f"{self.name}: low має бути < high")
        if self.log_scale and self.low <= 0:
            raise ValueError(f"{self.name}: для log_scale межі мають бути > 0")

    def from_unit(self, u: float) -> float:
        if self.log_scale:
            lo, hi = math.log(self.low), math.log(self.high)
            return math.exp(lo + u * (hi - lo))
        return self.low + u * (self.high - self.low)

    def to_unit(self, v: float) -> float:
        if self.log_scale:
            lo, hi = math.log(self.low), math.log(self.high)
            return (math.log(v) - lo) / (hi - lo)
        return (v - self.low) / (self.high - self.low)

@dataclass
class CalibrationResult:
    best_params: dict[str, float]
    best_value: float
    history: list[dict] = field(default_factory=list)   # по ітераціях: best, mean elite, параметри
    n_evaluations: int = 0

def make_objective(build_config: Callable[[Mapping[str, float]], ModelConfig],
                   target: np.ndarray,
                   n_reps: int = 3,
                   seed: int = 12345,
                   keys: Iterable[str] = DEFAULT_KEYS,
                   weights: Mapping[str, float] | None = None,
                   ks_weight: float = 0.0,
                   fast_threshold: int | None = None) -> Callable[[Mapping[str, float]], float]:
    target = np.asarray(target, dtype=float)
    target_stats = series_stats(target)
    keys = tuple(keys)
    n_days = len(target)

    def objective(params: Mapping[str, float]) -> float:
        cfg = build_config(params)
        total = 0.0
        for r in range(n_reps):
            sim = simulate(cfg, n_days, seed=seed + r, fast_threshold=fast_threshold).daily_total
            d = stats_distance(series_stats(sim), target_stats, keys, weights)
            if ks_weight:
                d += ks_weight * ks_distance(sim, target)
            total += d
        return total / n_reps

    return objective

def cross_entropy_optimize(objective: Callable[[Mapping[str, float]], float],
                           params: Sequence[Parameter],
                           n_iter: int = 25,
                           pop_size: int = 30,
                           elite_frac: float = 0.2,
                           smoothing: float = 0.7,
                           init: Mapping[str, float] | None = None,
                           seed: int = 0,
                           tol: float = 1e-3,
                           verbose: bool = True) -> CalibrationResult:
    rng = np.random.default_rng(seed)
    dim = len(params)
    mu = np.array([p.to_unit(init[p.name]) if init and p.name in init else 0.5 for p in params])
    sigma = np.full(dim, 0.3)
    n_elite = max(2, int(round(pop_size * elite_frac)))
    best_u, best_val = None, math.inf
    result = CalibrationResult(best_params={}, best_value=math.inf)

    def decode(u: np.ndarray) -> dict[str, float]:
        return {p.name: p.from_unit(float(v)) for p, v in zip(params, u)}

    for it in range(n_iter):
        pop = np.clip(rng.normal(mu, sigma, size=(pop_size, dim)), 0.0, 1.0)
        if it == 0:
            pop[0] = mu          # обов'язково перевіряємо стартову точку
        vals = np.array([objective(decode(u)) for u in pop])
        result.n_evaluations += pop_size
        order = np.argsort(vals)
        elite = pop[order[:n_elite]]
        if vals[order[0]] < best_val:
            best_val, best_u = float(vals[order[0]]), pop[order[0]].copy()
        mu = smoothing * elite.mean(axis=0) + (1 - smoothing) * mu
        sigma = smoothing * elite.std(axis=0) + (1 - smoothing) * sigma
        result.history.append({"iter": it, "best": best_val,
                               "elite_mean": float(vals[order[:n_elite]].mean()),
                               **{f"param_{k}": v for k, v in decode(best_u).items()}})
        if verbose:
            shown = ", ".join(f"{k}={v:.5g}" for k, v in decode(best_u).items())
            print(f"[CEM] ітерація {it + 1:>3}/{n_iter}: найкраще = {best_val:.4f}  ({shown})")
        if sigma.max() < tol:
            break

    result.best_params = decode(best_u)
    result.best_value = best_val
    return result

def random_search(objective: Callable[[Mapping[str, float]], float],
                  params: Sequence[Parameter], n_samples: int = 200,
                  seed: int = 0) -> CalibrationResult:
    rng = np.random.default_rng(seed)
    result = CalibrationResult(best_params={}, best_value=math.inf)
    for i in range(n_samples):
        cand = {p.name: p.from_unit(float(rng.random())) for p in params}
        v = objective(cand)
        result.n_evaluations += 1
        if v < result.best_value:
            result.best_value, result.best_params = v, cand
        result.history.append({"iter": i, "best": result.best_value})
    return result
