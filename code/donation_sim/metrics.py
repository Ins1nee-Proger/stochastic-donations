from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np

SCALE_KEYS = ("mean", "std", "median", "q10", "q90")
SHAPE_KEYS = ("cv", "skew", "kurtosis", "acf1", "acf7", "zero_share")
DEFAULT_KEYS = ("mean", "std", "q10", "median", "q90", "acf1", "acf7")

def acf(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, dtype=float)
    if lag <= 0 or lag >= len(x):
        return float("nan")
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom == 0.0:
        return 0.0
    return float(np.dot(xc[:-lag], xc[lag:]) / denom)

def series_stats(x: Iterable[float]) -> dict[str, float]:
    x = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float)
    if x.size == 0:
        raise ValueError("порожній ряд")
    mean = float(x.mean())
    std = float(x.std(ddof=1)) if x.size > 1 else 0.0
    if std > 0:
        z = (x - mean) / std
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4) - 3.0)
    else:
        skew = kurt = 0.0
    q10, median, q90 = (float(v) for v in np.quantile(x, [0.1, 0.5, 0.9]))
    return {
        "mean": mean,
        "std": std,
        "cv": std / mean if mean else float("nan"),
        "median": median,
        "q10": q10,
        "q90": q90,
        "skew": skew,
        "kurtosis": kurt,
        "acf1": acf(x, 1),
        "acf7": acf(x, 7),
        "zero_share": float(np.mean(x == 0)),
    }

def stats_distance(sim: Mapping[str, float], target: Mapping[str, float],
                   keys: Iterable[str] = DEFAULT_KEYS,
                   weights: Mapping[str, float] | None = None) -> float:
    keys = list(keys)
    weights = weights or {}
    num = den = 0.0
    for k in keys:
        w = float(weights.get(k, 1.0))
        s, t = sim[k], target[k]
        if np.isnan(s) or np.isnan(t):
            continue
        if k in SCALE_KEYS:
            e = (s - t) / (abs(t) + 1e-9)
        else:
            e = s - t
        num += w * e * e
        den += w
    return float(np.sqrt(num / den)) if den else float("nan")

def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, side="right") / len(a)
    fb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))

def wasserstein_1d(a: np.ndarray, b: np.ndarray, n_quantiles: int = 200) -> float:
    q = (np.arange(n_quantiles) + 0.5) / n_quantiles
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))

def compare_table(sim: Mapping[str, float], target: Mapping[str, float],
                  keys: Iterable[str] = ("mean", "std", "cv", "q10", "median", "q90",
                                         "skew", "kurtosis", "acf1", "acf7")) -> str:
    lines = [f"{'статистика':<12}{'ціль':>14}{'модель':>14}"]
    for k in keys:
        lines.append(f"{k:<12}{target[k]:>14.3f}{sim[k]:>14.3f}")
    return "\n".join(lines)
