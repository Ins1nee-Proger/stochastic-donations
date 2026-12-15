from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

class ActivityProfile:
    def multipliers(self, n_days: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def to_dict(self) -> dict:
        raise NotImplementedError

@dataclass(frozen=True)
class ConstantActivity(ActivityProfile):
    level: float = 1.0

    def multipliers(self, n_days: int, rng: np.random.Generator) -> np.ndarray:
        return np.full(n_days, float(self.level))

    def to_dict(self) -> dict:
        return {"type": "constant", "level": self.level}

@dataclass(frozen=True)
class WeeklyActivity(ActivityProfile):
    weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    start_weekday: int = 0

    def __post_init__(self) -> None:
        if len(self.weights) != 7:
            raise ValueError("weights має містити рівно 7 значень")
        if min(self.weights) < 0:
            raise ValueError("weights мають бути невід'ємними")

    def multipliers(self, n_days: int, rng: np.random.Generator) -> np.ndarray:
        w = np.asarray(self.weights, dtype=float)
        idx = (np.arange(n_days) + self.start_weekday) % 7
        return w[idx]

    def to_dict(self) -> dict:
        return {"type": "weekly", "weights": list(self.weights), "start_weekday": self.start_weekday}

@dataclass(frozen=True)
class CampaignShocks(ActivityProfile):
    rate_per_day: float = 0.02
    boost: float = 4.0
    duration_days: int = 5

    def multipliers(self, n_days: int, rng: np.random.Generator) -> np.ndarray:
        m = np.ones(n_days)
        starts = np.flatnonzero(rng.random(n_days) < self.rate_per_day)
        decay = np.linspace(self.boost, 1.0, self.duration_days, endpoint=False) if self.duration_days > 0 else np.array([])
        for s in starts:
            end = min(n_days, s + self.duration_days)
            m[s:end] *= decay[: end - s]
        return m

    def to_dict(self) -> dict:
        return {"type": "campaigns", "rate_per_day": self.rate_per_day, "boost": self.boost,
                "duration_days": self.duration_days}

@dataclass(frozen=True)
class CombinedActivity(ActivityProfile):
    parts: Sequence[ActivityProfile] = field(default_factory=tuple)

    def multipliers(self, n_days: int, rng: np.random.Generator) -> np.ndarray:
        m = np.ones(n_days)
        for p in self.parts:
            m *= p.multipliers(n_days, rng)
        return m

    def to_dict(self) -> dict:
        return {"type": "combined", "parts": [p.to_dict() for p in self.parts]}

def activity_from_dict(d: dict | None) -> ActivityProfile:
    if d is None:
        return ConstantActivity()
    kind = d.get("type")
    if kind == "constant":
        return ConstantActivity(level=d.get("level", 1.0))
    if kind == "weekly":
        return WeeklyActivity(weights=tuple(d["weights"]), start_weekday=d.get("start_weekday", 0))
    if kind == "campaigns":
        return CampaignShocks(rate_per_day=d["rate_per_day"], boost=d["boost"],
                              duration_days=d["duration_days"])
    if kind == "combined":
        return CombinedActivity(parts=tuple(activity_from_dict(p) for p in d["parts"]))
    raise ValueError(f"Невідомий тип профілю активності: {kind!r}")
