from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator

class NormalAmountIn(BaseModel):
    type: Literal["normal"]
    mu: float = Field(500.0, ge=0, description="середнє, грн")
    sigma: float = Field(250.0, gt=0, description="середньоквадратичне відхилення, грн")
    min_amount: float = Field(1.0, ge=0, description="нижня межа суми, грн")

class DiscreteAmountIn(BaseModel):
    type: Literal["discrete"]
    values: list[float] = Field(..., min_length=1, max_length=1000, description="можливі суми, грн")
    probs: Optional[list[float]] = Field(None, description="ймовірності сум (null = однакові)")

    @model_validator(mode="after")
    def _check(self):
        if any(v < 0 for v in self.values):
            raise ValueError("суми не можуть бути від'ємними")
        if self.probs is not None:
            if len(self.probs) != len(self.values):
                raise ValueError("probs і values мають бути однакової довжини")
            if min(self.probs) < 0 or abs(sum(self.probs) - 1.0) > 1e-6:
                raise ValueError("probs мають бути невід'ємними й давати в сумі 1")
        return self

class LogNormalAmountIn(BaseModel):
    type: Literal["lognormal"]
    median: float = Field(..., gt=0, description="медіана, грн")
    sigma: float = Field(..., gt=0, description="СКВ логарифма суми")

AmountIn = Annotated[Union[NormalAmountIn, DiscreteAmountIn, LogNormalAmountIn], Field(discriminator="type")]

class ConstantActivityIn(BaseModel):
    type: Literal["constant"]
    level: float = Field(1.0, ge=0)

class WeeklyActivityIn(BaseModel):
    type: Literal["weekly"]
    weights: list[float] = Field(..., min_length=7, max_length=7, description="множники Пн..Нд")
    start_weekday: int = Field(0, ge=0, le=6, description="день тижня першого дня (0 = Пн)")

    @model_validator(mode="after")
    def _check(self):
        if min(self.weights) < 0:
            raise ValueError("множники днів тижня мають бути невід'ємними")
        return self

class CampaignActivityIn(BaseModel):
    type: Literal["campaigns"]
    rate_per_day: float = Field(..., ge=0, le=1)
    boost: float = Field(..., ge=0)
    duration_days: int = Field(..., ge=1, le=365)

class CombinedActivityIn(BaseModel):
    type: Literal["combined"]
    parts: list["ActivityIn"] = Field(..., min_length=1, max_length=10)

ActivityIn = Annotated[
    Union[ConstantActivityIn, WeeklyActivityIn, CampaignActivityIn, CombinedActivityIn],
    Field(discriminator="type"),
]
CombinedActivityIn.model_rebuild()

class GroupIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    share: float = Field(..., ge=0, le=1, description="частка акторів (0..1)")
    p_donate: float = Field(..., ge=0, le=1, description="ймовірність донату за один крок")
    amount: AmountIn

class ModelConfigIn(BaseModel):
    n_actors: int = Field(..., ge=0, le=50_000_000)
    steps_per_day: int = Field(1, ge=1, le=1440)
    activity: ActivityIn = Field(default_factory=lambda: ConstantActivityIn(type="constant", level=1.0))
    groups: list[GroupIn] = Field(..., min_length=1, max_length=50)

    @model_validator(mode="after")
    def _check(self):
        names = [g.name for g in self.groups]
        if len(set(names)) != len(names):
            raise ValueError("назви груп мають бути різними")
        total = sum(g.share for g in self.groups)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"частки груп мають давати в сумі 1, зараз {total:.4f}")
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
                "n_actors": 10000, "steps_per_day": 1,
                "activity": {"type": "constant", "level": 1.0},
                "groups": [
                    {"name": "Група 1", "share": 0.6, "p_donate": 0.01,
                     "amount": {"type": "normal", "mu": 500, "sigma": 250, "min_amount": 1}},
                    {"name": "Група 2", "share": 0.4, "p_donate": 0.02,
                     "amount": {"type": "discrete", "values": [100, 200, 500], "probs": None}},
                ],
            }
        }
    }

class GroupSummary(BaseModel):
    name: str
    size: int = Field(description="кількість акторів у групі")
    donations_per_day: float = Field(description="очікувана кількість донатів за день (базова активність)")
    mean_amount: float = Field(description="E[суми одного донату], грн")
    expected_daily_sum: float = Field(description="очікувана сума групи за день, грн")

class Moments(BaseModel):
    mean: float
    std: float

class ConfigCheckOut(BaseModel):
    valid: bool = True
    groups: list[GroupSummary]
    theory: Optional[Moments] = Field(None, description="теоретичні моменти денної суми (лише стала активність)")

class SimulationIn(BaseModel):
    config: ModelConfigIn
    n_days: int = Field(365, ge=1, le=20_000)
    start_date: dt.date = Field(dt.date(2024, 1, 1), description="дата першого дня; задає дні тижня")
    seed: Optional[int] = Field(None, ge=0, description="зерно генератора; null = випадкове")
    fast: bool = Field(False, description="наближення ЦГТ для днів з понад 2000 донатів у групі")

class SimulationOut(BaseModel):
    seed: int
    dates: list[dt.date]
    total: list[float]
    count: list[int]
    activity: list[float]
    groups: dict[str, list[float]]
    stats: dict[str, Optional[float]]
    theory: Optional[Moments] = None

class SeriesOut(BaseModel):
    filename: str
    dates: list[dt.date]
    values: list[float]
    stats: dict[str, Optional[float]]

class ComparisonIn(BaseModel):
    target: list[float] = Field(..., min_length=2, description="цільовий (реальний) ряд")
    model: list[float] = Field(..., min_length=2, description="модельний ряд")

class ComparisonOut(BaseModel):
    n_days: int = Field(description="скільки перших днів порівнювалося")
    target_stats: dict[str, Optional[float]]
    model_stats: dict[str, Optional[float]]
    stats_distance: Optional[float]
    ks_distance: float
    wasserstein: float

class CandidateOut(BaseModel):
    id: str = Field(description="ідентифікатор параметра, наприклад g0_p")
    label: str
    value: float = Field(description="поточне значення в конфігурації")
    low: float
    high: float
    log_scale: bool
    default_selected: bool

class ParameterIn(BaseModel):
    id: str
    low: float
    high: float
    log_scale: bool = False

    @model_validator(mode="after")
    def _check(self):
        if not self.low < self.high:
            raise ValueError(f"{self.id}: low має бути меншим за high")
        if self.log_scale and self.low <= 0:
            raise ValueError(f"{self.id}: для логарифмічної шкали low має бути > 0")
        return self

class CalibrationIn(BaseModel):
    config: ModelConfigIn
    target: list[float] = Field(..., min_length=14, description="цільовий денний ряд")
    start_date: dt.date = dt.date(2024, 1, 1)
    parameters: list[ParameterIn] = Field(..., min_length=1, max_length=20)
    keys: list[str] = Field(["mean", "std", "q10", "median", "q90", "acf1", "acf7"], min_length=1)
    ks_weight: float = Field(0.0, ge=0)
    n_iter: int = Field(20, ge=1, le=200)
    pop_size: int = Field(30, ge=4, le=200)
    n_reps: int = Field(3, ge=1, le=20)
    seed: int = Field(1, ge=0)
    fast: bool = False

class CalibrationParamOut(BaseModel):
    id: str
    label: str
    initial: float
    found: float

class CalibrationResultOut(BaseModel):
    best_value: float
    params: list[CalibrationParamOut]
    history: list[float]
    config: dict
    fitted: list[float]
    target_stats: dict[str, Optional[float]]
    model_stats: dict[str, Optional[float]]

class JobOut(BaseModel):
    id: str
    status: Literal["queued", "running", "done", "failed", "cancelled"]
    progress: float = Field(ge=0, le=1)
    evaluations: int
    total_evaluations: int
    created_at: dt.datetime
    finished_at: Optional[dt.datetime] = None
    error: Optional[str] = None
    result: Optional[CalibrationResultOut] = None

class ScenarioInfo(BaseModel):
    name: str
    modified: dt.datetime
    n_groups: int
    n_actors: int
