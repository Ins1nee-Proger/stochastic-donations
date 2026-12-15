from __future__ import annotations

import copy
import datetime as dt
import math
from typing import Callable

import numpy as np

from donation_sim import (ConstantActivity, ModelConfig, Parameter, cross_entropy_optimize,
                          ks_distance, make_objective, series_stats, simulate, stats_distance,
                          theoretical_daily_moments, wasserstein_1d)

FAST_THRESHOLD = 2000                 # донатів групи за день, після яких діє наближення ЦГТ
MAX_EXACT_DONATIONS = 30_000_000      # захист сервера від надто важких запитів

class ServiceError(ValueError):
    pass

def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return None if math.isnan(x) or math.isinf(x) else x
    return x

def find_part(activity: dict | None, kind: str) -> dict | None:
    if not activity:
        return None
    if activity.get("type") == kind:
        return activity
    if activity.get("type") == "combined":
        for part in activity["parts"]:
            found = find_part(part, kind)
            if found is not None:
                return found
    return None

def align_weekdays(cfg: dict, start_date: dt.date) -> dict:
    cfg = copy.deepcopy(cfg)
    weekly = find_part(cfg.get("activity"), "weekly")
    if weekly is not None:
        weekly["start_weekday"] = start_date.weekday()
    return cfg

def build_model(cfg: dict) -> ModelConfig:
    try:
        return ModelConfig.from_dict(cfg)
    except (ValueError, KeyError) as e:
        raise ServiceError(str(e)) from e

def theory(model: ModelConfig) -> dict | None:
    if not isinstance(model.activity, ConstantActivity):
        return None
    mean, var = theoretical_daily_moments(model)
    return {"mean": mean, "std": math.sqrt(max(var, 0.0))}

def check_config(cfg: dict) -> dict:
    model = build_model(cfg)
    level = model.activity.level if isinstance(model.activity, ConstantActivity) else 1.0
    groups = []
    for g, size in zip(model.groups, model.group_sizes()):
        per_day = size * model.steps_per_day * min(1.0, g.p_donate * level)
        ey = g.amount.expected_value()
        groups.append({"name": g.name, "size": size, "donations_per_day": per_day,
                       "mean_amount": ey, "expected_daily_sum": per_day * ey})
    return clean({"valid": True, "groups": groups, "theory": theory(model)})

def expected_donations(model: ModelConfig, n_days: int) -> float:
    peak = 1.0
    act = model.activity.to_dict()
    const = find_part(act, "constant")
    weekly = find_part(act, "weekly")
    if const:
        peak *= max(1.0, const["level"])
    if weekly:
        peak *= max(weekly["weights"])
    return sum(n * model.steps_per_day * min(1.0, g.p_donate * peak)
               for g, n in zip(model.groups, model.group_sizes())) * n_days

def run_simulation(cfg: dict, n_days: int, start_date: dt.date, seed: int | None, fast: bool) -> dict:
    model = build_model(align_weekdays(cfg, start_date))
    if not fast and expected_donations(model, n_days) > MAX_EXACT_DONATIONS:
        raise ServiceError("забагато окремих донатів для точного режиму: увімкніть fast=true "
                           "або зменшіть N, p чи кількість днів")
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % 1_000_000)
    res = simulate(model, n_days, seed=seed, fast_threshold=FAST_THRESHOLD if fast else None)
    dates = [start_date + dt.timedelta(days=i) for i in range(n_days)]
    return clean({
        "seed": seed,
        "dates": dates,
        "total": np.round(res.daily_total, 2).tolist(),
        "count": res.daily_count.astype(int).tolist(),
        "activity": np.round(res.activity, 6).tolist(),
        "groups": {name: np.round(v, 2).tolist() for name, v in res.group_daily_total.items()},
        "stats": series_stats(res.daily_total),
        "theory": theory(model),
    })

def compare(target: list[float], model: list[float]) -> dict:
    n = min(len(target), len(model))
    t, m = np.asarray(target[:n], dtype=float), np.asarray(model[:n], dtype=float)
    ts, ms = series_stats(t), series_stats(m)
    return clean({
        "n_days": n, "target_stats": ts, "model_stats": ms,
        "stats_distance": stats_distance(ms, ts),
        "ks_distance": ks_distance(m, t),
        "wasserstein": wasserstein_1d(m, t),
    })

Setter = Callable[[dict, float], None]

def calibration_candidates(cfg: dict) -> list[dict]:
    cands: list[dict] = []

    def add(pid: str, label: str, value: float, low: float, high: float, log: bool,
            setter: Setter, selected: bool = False) -> None:
        cands.append({"id": pid, "label": label, "value": float(value), "low": float(low),
                      "high": float(high), "log_scale": log, "default_selected": selected,
                      "setter": setter})

    def around(v: float, cap: float | None = None) -> tuple[float, float]:
        lo, hi = (v / 10, v * 10) if v > 0 else (1e-6, 1.0)
        if cap is not None:
            hi = min(hi, cap)
            lo = min(lo, hi / 10)
        return lo, hi

    for i, g in enumerate(cfg["groups"]):
        nm, a = g["name"], g["amount"]

        def set_p(d, v, i=i):
            d["groups"][i]["p_donate"] = min(1.0, v)
        add(f"g{i}_p", f"{nm}: ймовірність p", g["p_donate"], *around(g["p_donate"], 1.0), True, set_p, True)

        if a["type"] == "normal":
            def set_mu(d, v, i=i):
                d["groups"][i]["amount"]["mu"] = v

            def set_sigma(d, v, i=i):
                d["groups"][i]["amount"]["sigma"] = v
            add(f"g{i}_mu", f"{nm}: середня сума μ", a["mu"], *around(a["mu"]), True, set_mu)
            add(f"g{i}_sigma", f"{nm}: СКВ суми σ", a["sigma"], *around(a["sigma"]), True, set_sigma)
        elif a["type"] == "lognormal":
            def set_med(d, v, i=i):
                d["groups"][i]["amount"]["median"] = v

            def set_ls(d, v, i=i):
                d["groups"][i]["amount"]["sigma"] = v
            add(f"g{i}_median", f"{nm}: медіана суми", a["median"], *around(a["median"]), True, set_med)
            add(f"g{i}_lsigma", f"{nm}: σ логнормального", a["sigma"], 0.1, max(3.0, a["sigma"]), False, set_ls)

    weekly = find_part(cfg.get("activity"), "weekly")
    if weekly is not None:
        w = weekly["weights"]

        def set_weekend(d, v):
            part = find_part(d["activity"], "weekly")
            part["weights"] = list(part["weights"])
            part["weights"][5] = part["weights"][6] = v
        wv = (w[5] + w[6]) / 2
        add("weekend", "Множник вихідних (Сб і Нд)", wv, min(0.3, wv), max(3.0, wv), False, set_weekend)

    camp = find_part(cfg.get("activity"), "campaigns")
    if camp is not None:
        def set_rate(d, v):
            find_part(d["activity"], "campaigns")["rate_per_day"] = min(1.0, v)

        def set_boost(d, v):
            find_part(d["activity"], "campaigns")["boost"] = v

        def set_dur(d, v):
            find_part(d["activity"], "campaigns")["duration_days"] = max(1, int(round(v)))
        r = camp["rate_per_day"]
        add("camp_rate", "Сплески: ймовірність старту за день", r, min(0.001, r) or 1e-4, max(0.3, r),
            True, set_rate)
        add("camp_boost", "Сплески: множник", camp["boost"], 1.0, max(20.0, camp["boost"]), False, set_boost)
        add("camp_dur", "Сплески: тривалість, днів", camp["duration_days"], 1, max(30, camp["duration_days"]),
            False, set_dur)
    return cands

def public_candidates(cfg: dict) -> list[dict]:
    build_model(cfg)
    return [{k: v for k, v in c.items() if k != "setter"} for c in calibration_candidates(cfg)]

class Cancelled(Exception):
    pass

def run_calibration(req: dict, progress: Callable[[int, int], None] | None = None,
                    should_stop: Callable[[], bool] | None = None) -> dict:
    from donation_sim.metrics import SHAPE_KEYS, SCALE_KEYS

    unknown = [k for k in req["keys"] if k not in SCALE_KEYS + SHAPE_KEYS]
    if unknown:
        raise ServiceError(f"невідомі статистики: {unknown}")
    base = align_weekdays(req["config"], req["start_date"])
    build_model(base)
    cands = {c["id"]: c for c in calibration_candidates(base)}
    chosen = []
    for p in req["parameters"]:
        if p["id"] not in cands:
            raise ServiceError(f"параметра {p['id']!r} немає в цій конфігурації")
        if p["id"].endswith("_p") and p["high"] > 1:
            raise ServiceError(f"{p['id']}: ймовірність не може перевищувати 1")
        chosen.append((cands[p["id"]], Parameter(p["id"], p["low"], p["high"], p["log_scale"])))

    def build_dict(params: dict) -> dict:
        d = copy.deepcopy(base)
        for pid, v in params.items():
            cands[pid]["setter"](d, v)
        return d

    target = np.asarray(req["target"], dtype=float)
    fast = FAST_THRESHOLD if req["fast"] else None
    base_obj = make_objective(lambda prm: ModelConfig.from_dict(build_dict(prm)), target,
                              n_reps=req["n_reps"], seed=12345 + req["seed"], keys=req["keys"],
                              ks_weight=req["ks_weight"], fast_threshold=fast)
    total = req["n_iter"] * req["pop_size"]
    done = 0

    def objective(params: dict) -> float:
        nonlocal done
        if should_stop and should_stop():
            raise Cancelled()
        try:
            value = base_obj(params)
        except ValueError:
            value = 1e9                # недопустима комбінація параметрів
        done += 1
        if progress:
            progress(done, total)
        return value

    init = {prm.name: c["value"] for c, prm in chosen
            if prm.low <= c["value"] <= prm.high and (c["value"] > 0 or not prm.log_scale)}
    result = cross_entropy_optimize(objective, [prm for _, prm in chosen], n_iter=req["n_iter"],
                                    pop_size=req["pop_size"], init=init, seed=req["seed"], verbose=False)
    best_cfg = build_dict(result.best_params)
    fitted = simulate(ModelConfig.from_dict(best_cfg), len(target), seed=2025, fast_threshold=fast).daily_total
    return clean({
        "best_value": result.best_value,
        "params": [{"id": prm.name, "label": c["label"], "initial": c["value"],
                    "found": result.best_params[prm.name]} for c, prm in chosen],
        "history": [h["best"] for h in result.history],
        "config": best_cfg,
        "fitted": np.round(fitted, 2).tolist(),
        "target_stats": series_stats(target),
        "model_stats": series_stats(fitted),
    })
