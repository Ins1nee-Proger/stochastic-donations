from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .activity import ActivityProfile, ConstantActivity, activity_from_dict
from .distributions import AmountDistribution, distribution_from_dict

@dataclass(frozen=True)
class ActorGroup:
    name: str
    share: float
    p_donate: float
    amount: AmountDistribution

    def __post_init__(self) -> None:
        if not 0.0 <= self.share <= 1.0:
            raise ValueError(f"share групи {self.name!r} має бути в [0, 1]")
        if not 0.0 <= self.p_donate <= 1.0:
            raise ValueError(f"p_donate групи {self.name!r} має бути в [0, 1]")

@dataclass(frozen=True)
class ModelConfig:
    n_actors: int
    groups: Sequence[ActorGroup]
    steps_per_day: int = 1
    activity: ActivityProfile = field(default_factory=ConstantActivity)

    def __post_init__(self) -> None:
        if self.n_actors < 0:
            raise ValueError("n_actors має бути >= 0")
        if self.steps_per_day < 1:
            raise ValueError("steps_per_day має бути >= 1")
        if not self.groups:
            raise ValueError("потрібна хоча б одна група акторів")
        total = sum(g.share for g in self.groups)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"частки груп мають давати в сумі 1, зараз {total:.4f}")

    def group_sizes(self) -> list[int]:
        raw = [g.share * self.n_actors for g in self.groups]
        sizes = [int(np.floor(r)) for r in raw]
        rest = self.n_actors - sum(sizes)
        order = sorted(range(len(raw)), key=lambda i: raw[i] - sizes[i], reverse=True)
        for i in order[:rest]:
            sizes[i] += 1
        return sizes

    def to_dict(self) -> dict:
        return {
            "n_actors": self.n_actors,
            "steps_per_day": self.steps_per_day,
            "activity": self.activity.to_dict(),
            "groups": [
                {"name": g.name, "share": g.share, "p_donate": g.p_donate, "amount": g.amount.to_dict()}
                for g in self.groups
            ],
        }

    @staticmethod
    def from_dict(d: dict) -> "ModelConfig":
        groups = [
            ActorGroup(name=g["name"], share=g["share"], p_donate=g["p_donate"],
                       amount=distribution_from_dict(g["amount"]))
            for g in d["groups"]
        ]
        return ModelConfig(n_actors=d["n_actors"], groups=groups,
                           steps_per_day=d.get("steps_per_day", 1),
                           activity=activity_from_dict(d.get("activity")))

@dataclass
class SimulationResult:
    config: ModelConfig
    daily_total: np.ndarray
    daily_count: np.ndarray
    group_daily_total: dict[str, np.ndarray]
    activity: np.ndarray
    events: np.ndarray | None = None

    @property
    def n_days(self) -> int:
        return len(self.daily_total)

    def to_frame(self, start_date: str = "2024-01-01"):
        import pandas as pd

        idx = pd.date_range(start_date, periods=self.n_days, freq="D")
        df = pd.DataFrame({"total": self.daily_total, "count": self.daily_count,
                           "activity": self.activity}, index=idx)
        for name, series in self.group_daily_total.items():
            df[f"total_{name}"] = series
        df.index.name = "date"
        return df

    def events_frame(self):
        import pandas as pd

        if self.events is None:
            raise ValueError("Журнал подій не записувався: запустіть з record_events=True")
        df = pd.DataFrame(self.events, columns=["day", "step", "actor_id", "group", "amount"])
        df[["day", "step", "actor_id", "group"]] = df[["day", "step", "actor_id", "group"]].astype(int)
        names = [g.name for g in self.config.groups]
        df["group"] = df["group"].map(lambda i: names[i])
        return df

def simulate(config: ModelConfig, n_days: int, seed: int | None = None,
             record_events: bool = False, fast_threshold: int | None = None) -> SimulationResult:
    if n_days < 0:
        raise ValueError("n_days має бути >= 0")
    if record_events and fast_threshold is not None:
        raise ValueError("record_events несумісне з fast_threshold: окремі донати не генеруються")
    rng, id_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    sizes = config.group_sizes()
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    k = config.steps_per_day

    m = np.asarray(config.activity.multipliers(n_days, rng), dtype=float)
    total = np.zeros(n_days)
    count = np.zeros(n_days, dtype=np.int64)
    per_group = {g.name: np.zeros(n_days) for g in config.groups}
    events: list[np.ndarray] = []

    for gi, (g, n_g) in enumerate(zip(config.groups, sizes)):
        if n_g == 0 or g.p_donate == 0.0:
            continue
        p_eff = np.clip(g.p_donate * m, 0.0, 1.0)          # ймовірність на кожен день
        counts = rng.binomial(n_g, np.repeat(p_eff, k)).reshape(n_days, k)
        day_counts = counts.sum(axis=1)
        if fast_threshold is not None:
            big = day_counts > fast_threshold
            exact_counts = np.where(big, 0, day_counts)
        else:
            big, exact_counts = None, day_counts
        n_total = int(exact_counts.sum())
        amounts = g.amount.sample(rng, n_total)
        day_index = np.repeat(np.arange(n_days), exact_counts)
        group_total = np.bincount(day_index, weights=amounts, minlength=n_days)
        if big is not None and big.any():
            ey = g.amount.expected_value()
            vy = max(0.0, g.amount.second_moment() - ey * ey)
            c = day_counts[big].astype(float)
            group_total[big] = np.maximum(0.0, rng.normal(c * ey, np.sqrt(c * vy)))
        per_group[g.name] += group_total
        total += group_total
        count += day_counts

        if record_events and n_total:
            step_index = np.repeat(np.tile(np.arange(k), n_days), counts.ravel())
            actor_ids = np.empty(n_total, dtype=np.int64)
            pos = 0
            for c in counts.ravel():
                if c:
                    actor_ids[pos:pos + c] = id_rng.choice(n_g, size=c, replace=False) + offsets[gi]
                    pos += c
            events.append(np.column_stack([day_index, step_index, actor_ids,
                                           np.full(n_total, gi), amounts]))

    ev = None
    if record_events:
        ev = np.vstack(events) if events else np.empty((0, 5))
        ev = ev[np.lexsort((ev[:, 1], ev[:, 0]))] if len(ev) else ev
    return SimulationResult(config=config, daily_total=total, daily_count=count,
                            group_daily_total=per_group, activity=m, events=ev)

def theoretical_daily_moments(config: ModelConfig) -> tuple[float, float]:
    if not isinstance(config.activity, ConstantActivity):
        raise ValueError("формули справедливі лише для сталої активності")
    level = config.activity.level
    mean = var = 0.0
    for g, n_g in zip(config.groups, config.group_sizes()):
        p = min(1.0, g.p_donate * level)
        n = n_g * config.steps_per_day
        ey, ey2 = g.amount.expected_value(), g.amount.second_moment()
        mean += n * p * ey
        var += n * p * ey2 - n * p * p * ey * ey
    return mean, var

class DonationModel:
    def __init__(self, config: ModelConfig):
        self.config = config

    def run(self, n_days: int, seed: int | None = None, record_events: bool = False) -> SimulationResult:
        return simulate(self.config, n_days, seed=seed, record_events=record_events)

    def run_many(self, n_days: int, n_runs: int, seed: int = 0) -> np.ndarray:
        return np.vstack([simulate(self.config, n_days, seed=seed + r).daily_total for r in range(n_runs)])

    def theoretical_moments(self) -> tuple[float, float]:
        return theoretical_daily_moments(self.config)
