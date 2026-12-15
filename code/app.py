from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import time
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("DONATION_API_URL", "http://127.0.0.1:8000").rstrip("/")

WEEKDAYS = ("Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Нд")
DIST_LABELS = {
    "normal": "Нормальний (обрізаний знизу)",
    "discrete": "Дискретний (набір сум)",
    "lognormal": "Логнормальний (важкий хвіст)",
}
STAT_LABELS = {
    "mean": "Середнє, грн",
    "std": "СКВ, грн",
    "cv": "Коефіцієнт варіації",
    "median": "Медіана, грн",
    "q10": "10-й перцентиль, грн",
    "q90": "90-й перцентиль, грн",
    "skew": "Асиметрія",
    "kurtosis": "Ексцес",
    "acf1": "Автокореляція, лаг 1",
    "acf7": "Автокореляція, лаг 7",
    "zero_share": "Частка днів без донатів",
}
SCALE_KEYS = ("mean", "std", "median", "q10", "q90")
DEFAULT_KEYS = ("mean", "std", "q10", "median", "q90", "acf1", "acf7")
DEFAULT_SCENARIO = "Приклад за замовчуванням"

DEFAULT_CONFIG = {
    "n_actors": 10000,
    "steps_per_day": 1,
    "activity": {"type": "constant", "level": 1.0},
    "groups": [
        {"name": "Група 1", "share": 0.5, "p_donate": 0.01,
         "amount": {"type": "normal", "mu": 500.0, "sigma": 250.0, "min_amount": 1.0}},
        {"name": "Група 2", "share": 0.3, "p_donate": 0.02,
         "amount": {"type": "discrete", "values": [100, 200, 500], "probs": None}},
        {"name": "Група 3", "share": 0.2, "p_donate": 0.005,
         "amount": {"type": "lognormal", "median": 1000.0, "sigma": 1.0}},
    ],
}

GROUP_DEFAULTS = {
    "name": "Нова група", "share": 0.0, "p": 0.01, "dist": "normal",
    "mu": 500.0, "sigma": 250.0, "min": 1.0,
    "values": "100, 200, 500", "probs": "",
    "median": 300.0, "lsigma": 1.0,
}
ACTIVITY_DEFAULTS = {
    "act_level": 1.0, "act_weekly": False, "act_camp": False,
    "camp_rate": 0.02, "camp_boost": 4.0, "camp_dur": 5,
    **{f"act_w{i}": 1.0 for i in range(7)},
}
SIM_DEFAULTS = {
    "n_days": 365, "start_date": dt.date(2024, 1, 1), "seed": 1, "seed_random": False,
    "fast": False, "use_real_dates": True, "date_col": "", "amount_col": "",
    "save_name": "мій_сценарій", "preset": DEFAULT_SCENARIO,
}

ss = st.session_state

class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status

@st.cache_resource
def http_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"Accept": "application/json", "User-Agent": "donation-ui/1.0"})
    return s

def error_text(r: requests.Response) -> str:
    try:
        detail = r.json().get("detail")
    except ValueError:
        return r.text or r.reason
    if isinstance(detail, list):                       # помилки валідації FastAPI/Pydantic
        parts = []
        for e in detail:
            loc = ".".join(str(x) for x in e.get("loc", [])[1:])
            msg = str(e.get("msg", "")).removeprefix("Value error, ")
            parts.append(f"{loc}: {msg}" if loc else msg)
        return "; ".join(parts)
    return str(detail)

def api(method: str, path: str, timeout: float = 120, **kwargs):
    try:
        r = http_session().request(method, API_URL + path, timeout=timeout, **kwargs)
    except requests.RequestException as e:
        raise ApiError(0, f"сервер API недоступний за адресою {API_URL}") from e
    if r.status_code >= 400:
        raise ApiError(r.status_code, error_text(r))
    return r.json() if r.content else None

@st.cache_data(show_spinner=False, max_entries=20)
def upload_series(data: bytes, filename: str, date_col: str, amount_col: str) -> dict:
    return api("POST", "/api/series", files={"file": (filename, data)},
               data={"date_col": date_col, "amount_col": amount_col})

@st.cache_data(show_spinner=False, max_entries=50)
def calibration_parameters(cfg_json: str) -> list[dict]:
    return api("POST", "/api/calibrations/parameters", data=cfg_json,
               headers={"Content-Type": "application/json"})

def fmt(x, digits: int = 0) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:,.{digits}f}".replace(",", " ")

def fmt_stat(key: str, x) -> str:
    return fmt(x, 0) if key in SCALE_KEYS else fmt(x, 3)

def parse_numbers(text: str) -> list[float]:
    return [float(t) for t in re.split(r"[,;\s]+", text.strip()) if t]

def ensure(key: str, default) -> None:
    if key not in ss:
        ss[key] = default

def histogram_frame(series: dict[str, np.ndarray], bins: int = 40) -> pd.DataFrame:
    allv = np.concatenate([np.asarray(v, dtype=float) for v in series.values()])
    edges = np.histogram_bin_edges(allv, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    data = {name: np.histogram(v, bins=edges)[0] / len(v) for name, v in series.items()}
    df = pd.DataFrame(data, index=np.round(centers))
    df.index.name = "сума за день, грн"
    return df

def stats_table(stats: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for k, label in STAT_LABELS.items():
        row = {"Показник": label}
        for name, s in stats.items():
            row[name] = fmt_stat(k, s.get(k))
        if len(stats) == 2:
            (_, a), (_, b) = stats.items()          # перший — ціль, другий — модель
            if a.get(k) is None or b.get(k) is None:
                row["Розбіжність"] = "—"
            elif k in SCALE_KEYS:
                row["Розбіжність"] = "—" if a[k] == 0 else f"{(b[k] - a[k]) / abs(a[k]):+.1%}"
            else:
                row["Розбіжність"] = f"{b[k] - a[k]:+.3f}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("Показник")

def activity_to_state(activity: dict | None) -> dict:
    state = dict(ACTIVITY_DEFAULTS)

    def walk(a: dict | None) -> None:
        if not a:
            return
        kind = a.get("type")
        if kind == "constant":
            state["act_level"] *= float(a.get("level", 1.0))
        elif kind == "weekly":
            state["act_weekly"] = True
            for i, w in enumerate(a["weights"]):
                state[f"act_w{i}"] = float(w)
        elif kind == "campaigns":
            state["act_camp"] = True
            state["camp_rate"] = float(a["rate_per_day"])
            state["camp_boost"] = float(a["boost"])
            state["camp_dur"] = int(a["duration_days"])
        elif kind == "combined":
            for part in a["parts"]:
                walk(part)
        else:
            raise ValueError(f"невідомий тип активності: {kind!r}")

    walk(activity)
    return state

def group_to_state(gid: int, g: dict) -> dict:
    p = f"grp{gid}_"
    a = g["amount"]
    s = {p + k: v for k, v in GROUP_DEFAULTS.items()}
    s[p + "name"] = str(g["name"])
    s[p + "share"] = float(g["share"]) * 100.0
    s[p + "p"] = float(g["p_donate"])
    s[p + "dist"] = a["type"]
    if a["type"] == "normal":
        s[p + "mu"] = float(a.get("mu", 500.0))
        s[p + "sigma"] = float(a.get("sigma", 250.0))
        s[p + "min"] = float(a.get("min_amount", 1.0))
    elif a["type"] == "discrete":
        s[p + "values"] = ", ".join(f"{v:g}" for v in a["values"])
        s[p + "probs"] = "" if a.get("probs") is None else ", ".join(f"{v:g}" for v in a["probs"])
    elif a["type"] == "lognormal":
        s[p + "median"] = float(a["median"])
        s[p + "lsigma"] = float(a["sigma"])
    else:
        raise ValueError(f"невідомий тип розподілу: {a['type']!r}")
    return s

def load_config(cfg: dict) -> None:
    new_state = {"n_actors": int(cfg["n_actors"]), "steps_per_day": int(cfg.get("steps_per_day", 1))}
    new_state.update(activity_to_state(cfg.get("activity")))
    gids = list(range(len(cfg["groups"])))
    for gid, g in zip(gids, cfg["groups"]):
        new_state.update(group_to_state(gid, g))
    for k in [k for k in ss.keys() if str(k).startswith("grp")]:
        del ss[k]
    ss.gids = gids
    ss.next_gid = len(gids)
    for k, v in new_state.items():
        ss[k] = v

def cb_load_preset() -> None:
    name = ss.preset
    try:
        cfg = DEFAULT_CONFIG if name == DEFAULT_SCENARIO else api("GET", f"/api/scenarios/{quote(name)}")
        load_config(cfg)
        ss.msg = ("success", f"Завантажено сценарій «{name}».")
    except (ApiError, ValueError, KeyError) as e:
        ss.msg = ("error", f"Не вдалося завантажити «{name}»: {e}")

def cb_load_upload() -> None:
    f = ss.get("cfg_upload")
    if f is None:
        return
    try:
        cfg = json.loads(f.getvalue().decode("utf-8-sig"))
        api("POST", "/api/configs/check", json=cfg)          # сервер перевіряє файл
        load_config(cfg)
        ss.msg = ("success", f"Завантажено сценарій з файлу «{f.name}».")
    except (ApiError, ValueError, KeyError) as e:
        ss.msg = ("error", f"Не вдалося прочитати «{f.name}»: {e}")

def cb_add_group() -> None:
    gid = ss.next_gid
    ss.next_gid += 1
    ss.gids.append(gid)
    for k, v in GROUP_DEFAULTS.items():
        ss[f"grp{gid}_{k}"] = v
    ss[f"grp{gid}_name"] = f"Група {len(ss.gids)}"

def cb_remove_group(gid: int) -> None:
    if len(ss.gids) > 1 and gid in ss.gids:
        ss.gids.remove(gid)

def cb_normalize_shares() -> None:
    total = sum(float(ss[f"grp{g}_share"]) for g in ss.gids)
    if total > 0:
        for g in ss.gids:
            ss[f"grp{g}_share"] = round(float(ss[f"grp{g}_share"]) / total * 100.0, 4)

def cb_save_config(cfg: dict | None) -> None:
    name = re.sub(r"[^\w \-]+", "_", ss.save_name.strip()).strip() or "сценарій"
    if cfg is None:
        ss.msg = ("error", "Сценарій містить помилки, тому не збережений.")
        return
    try:
        res = api("PUT", f"/api/scenarios/{quote(name)}", json=cfg)
        ss.msg = ("success", f"Сценарій «{name}» " + ("створено." if res["created"] else "перезаписано."))
    except ApiError as e:
        ss.msg = ("error", f"Не вдалося зберегти: {e}")

def cb_cancel_calibration() -> None:
    if ss.get("calib_job"):
        try:
            api("DELETE", f"/api/calibrations/{ss.calib_job}")
        except ApiError as e:
            ss.msg = ("error", f"Не вдалося скасувати: {e}")

def cb_apply_calibration() -> None:
    cal = ss.get("calib")
    if cal:
        load_config(cal["result"]["config"])
        ss.msg = ("success", "Знайдені параметри перенесено у форму. Натисніть «Запустити симуляцію».")

st.set_page_config(page_title="Модель благодійних внесків", page_icon="📈", layout="wide")

try:
    health = api("GET", "/api/health", timeout=3)
except ApiError as e:
    st.error(f"**{e}.** Запустіть сервер (з папки code): `python -m uvicorn api.main:app --port 8000` "
             "або скористайтеся «запуск_інтерфейсу.bat», а потім оновіть сторінку.")
    st.stop()

if "gids" not in ss:
    load_config(DEFAULT_CONFIG)
for k, v in SIM_DEFAULTS.items():
    ensure(k, v)

real: pd.Series | None = None
real_stats: dict | None = None
with st.sidebar:
    st.caption(f"API: {API_URL} · версія {health['api_version']}")
    st.header("Сценарій")
    try:
        scenarios = [s["name"] for s in api("GET", "/api/scenarios")]
    except ApiError as e:
        scenarios = []
        st.error(f"Список сценаріїв недоступний: {e}")
    presets = [DEFAULT_SCENARIO] + scenarios
    if ss.preset not in presets:
        ss.preset = presets[0]
    st.selectbox("Збережений сценарій (на сервері)", presets, key="preset")
    st.button("Завантажити сценарій у форму", on_click=cb_load_preset, width="stretch")
    st.file_uploader("…або власний JSON-файл", type=["json"], key="cfg_upload", on_change=cb_load_upload)

    st.header("Симуляція")
    st.number_input("Кількість днів", min_value=1, max_value=20000, step=30, key="n_days")
    st.date_input("Дата першого дня", key="start_date", format="DD.MM.YYYY")
    c1, c2 = st.columns([1, 1.3], vertical_alignment="bottom")
    c1.number_input("Зерно (seed)", min_value=0, step=1, key="seed",
                    help="Однакове зерно й однакові параметри дають однаковий ряд.")
    c2.checkbox("Нове зерно щоразу", key="seed_random")
    st.toggle("Швидкий режим (великі масштаби)", key="fast",
              help="Якщо в групі за день понад 2000 донатів, їхня сума береться з нормального "
                   "наближення (центральна гранична теорема). Потрібно, коли донатів десятки тисяч на день.")

    st.header("Реальні дані")
    real_file = st.file_uploader("Ряд донатів (CSV або Excel)", type=["csv", "xlsx", "xls", "txt"],
                                 key="real_file",
                                 help="Журнал транзакцій (дата + сума) або денний ряд. Формат: data/README.md.")
    with st.expander("Назви колонок (якщо не знайдуться автоматично)"):
        st.text_input("Колонка з датою", key="date_col")
        st.text_input("Колонка з сумою", key="amount_col")
    if real_file is not None:
        try:
            up = upload_series(real_file.getvalue(), real_file.name, ss.date_col.strip(), ss.amount_col.strip())
            real = pd.Series(up["values"], index=pd.to_datetime(up["dates"]), name="Реальний ряд")
            real_stats = up["stats"]
            st.success(f"{len(real)} днів: {real.index[0]:%d.%m.%Y} – {real.index[-1]:%d.%m.%Y}")
            st.toggle("Довжина ряду й дати як у реальних даних", key="use_real_dates")
        except ApiError as e:
            st.error(f"Не вдалося прочитати файл: {e}")

use_real_dates = real is not None and ss.use_real_dates
n_days = len(real) if use_real_dates else int(ss.n_days)
start_date = real.index[0].date() if use_real_dates else ss.start_date

st.title("Стохастичне моделювання благодійних внесків")
with st.expander("Як працює модель"):
    st.markdown(
        "* Є **N акторів**, поділених на **групи** у відсотковому співвідношенні.\n"
        "* Доба ділиться на **кроки** (1 крок = доба, 24 = щогодини). На кожному кроці кожен актор групи "
        "незалежно **донатить з ймовірністю p** своєї групи.\n"
        "* Якщо донат відбувся, **сума береться з розподілу** групи: нормального, дискретного (набір сум) "
        "або логнормального.\n"
        "* **Активність** (необов'язково) множить ймовірність: тижнева сезонність і випадкові сплески.\n"
        "* Результат — **ряд суми донатів за день**, його статистики, порівняння з реальним рядом і "
        "калібрування параметрів під нього.\n\n"
        f"Обчислення виконує сервер REST API ({API_URL}, документація: {API_URL}/docs).")

if "msg" in ss:
    kind, text = ss.pop("msg")
    getattr(st, kind)(text)

run_clicked = st.button("▶ Запустити симуляцію", type="primary")
tab_params, tab_results, tab_compare, tab_calib = st.tabs(
    ["1. Параметри моделі", "2. Результати", "3. Порівняння з реальними даними", "4. Калібрування"])

errors: list[str] = []
summaries: dict[int, st.delta_generator.DeltaGenerator] = {}
with tab_params:
    c1, c2, _ = st.columns([1, 1, 2])
    n_actors = c1.number_input("Кількість акторів N", min_value=0, step=1000, key="n_actors")
    steps = c2.number_input("Кроків часу за добу", min_value=1, max_value=1440, step=1, key="steps_per_day",
                            help="1 — один крок на добу, 24 — щогодини. Ймовірність p задається на ОДИН крок.")

    st.subheader("Групи акторів")
    groups: list[dict] = []
    for idx, gid in enumerate(list(ss.gids)):
        p = f"grp{gid}_"
        for k, v in GROUP_DEFAULTS.items():
            ensure(p + k, v)
        with st.container(border=True):
            c = st.columns([2.4, 1.1, 1.6, 2.4, 0.45], vertical_alignment="bottom")
            name = c[0].text_input("Назва групи", key=p + "name")
            share = c[1].number_input("Частка, %", min_value=0.0, max_value=100.0, step=5.0, key=p + "share")
            prob = c[2].number_input("Ймовірність донату за крок", min_value=0.0, max_value=1.0, step=0.001,
                                     format="%.6f", key=p + "p",
                                     help="Наприклад, 0.01 при кроці «доба» — актор донатить у середньому "
                                          "раз на 100 днів.")
            dist = c[3].selectbox("Розподіл суми донату", list(DIST_LABELS), format_func=DIST_LABELS.get,
                                  key=p + "dist")
            c[4].button("✕", key=p + "del", help="Видалити групу", on_click=cb_remove_group, args=(gid,),
                        disabled=len(ss.gids) == 1)

            d = st.columns(3)
            amount = None
            if dist == "normal":
                mu = d[0].number_input("Середнє μ, грн", min_value=0.0, step=50.0, key=p + "mu")
                sigma = d[1].number_input("СКВ σ, грн", min_value=0.01, step=25.0, key=p + "sigma")
                mn = d[2].number_input("Мінімальна сума, грн", min_value=0.0, step=1.0, key=p + "min",
                                       help="Значення, менші за цю межу, генеруються наново "
                                            "(донат не може бути від'ємним).")
                amount = {"type": "normal", "mu": mu, "sigma": sigma, "min_amount": mn}
            elif dist == "discrete":
                vt = d[0].text_input("Можливі суми, грн", key=p + "values",
                                     help="Через кому або пробіл, наприклад: 100, 200, 500")
                pt = d[1].text_input("Ймовірності сум (необов'язково)", key=p + "probs",
                                     help="Порожньо — усі суми рівноймовірні. Інакше стільки ж чисел, скільки "
                                          "сум (можна відсотки: 50, 30, 20 — їх буде нормовано). "
                                          "Десятковий роздільник — крапка.")
                try:
                    values = parse_numbers(vt)
                    if not values:
                        raise ValueError("вкажіть хоча б одну суму")
                    probs = None
                    if pt.strip():
                        raw = parse_numbers(pt)
                        if len(raw) != len(values):
                            raise ValueError(f"сум {len(values)}, а ймовірностей {len(raw)}")
                        if min(raw) < 0 or sum(raw) <= 0:
                            raise ValueError("ймовірності мають бути невід'ємними, не всі нулі")
                        probs = [r / sum(raw) for r in raw]
                        d[2].caption("Ймовірності: " + ", ".join(f"{v:g} грн — {q:.1%}"
                                                                for v, q in zip(values, probs)))
                    amount = {"type": "discrete", "values": values, "probs": probs}
                except ValueError as e:
                    errors.append(f"«{name}»: суми або ймовірності — {e}")
            else:
                med = d[0].number_input("Медіана, грн", min_value=0.01, step=50.0, key=p + "median")
                ls = d[1].number_input("σ (розкид логарифма суми)", min_value=0.01, step=0.1, key=p + "lsigma",
                                       help="0.5 — помірний розкид; 1.5 — дуже важкий хвіст (рідкісні великі донати).")
                amount = {"type": "lognormal", "median": med, "sigma": ls}

            summaries[idx] = st.empty()
            if amount is not None:
                groups.append({"name": name.strip(), "share": share, "p_donate": float(prob), "amount": amount})

    total_share = sum(float(ss[f"grp{g}_share"]) for g in ss.gids)
    c1, c2, c3 = st.columns([1, 1.3, 2.5], vertical_alignment="center")
    c1.button("＋ Додати групу", on_click=cb_add_group)
    c2.button("Нормувати частки до 100 %", on_click=cb_normalize_shares,
              disabled=abs(total_share - 100) < 0.01 or total_share == 0)
    if abs(total_share - 100) < 0.01:
        c3.success(f"Сума часток: {total_share:g} %")
    else:
        c3.warning(f"Сума часток: {total_share:g} % (має бути 100 %)")
        errors.append(f"сума часток груп {total_share:g} %, а має бути 100 %")

    st.subheader("Активність у часі")
    st.caption("Множник m(d) до ймовірності донату: p у день d дорівнює min(1, p·m(d)). "
               "Якщо все вимкнено, а рівень 1 — це базова модель зі сталою ймовірністю.")
    for k, v in ACTIVITY_DEFAULTS.items():
        ensure(k, v)
    level = st.number_input("Загальний рівень активності", min_value=0.0, step=0.1, key="act_level")
    parts: list[dict] = []
    if level != 1.0:
        parts.append({"type": "constant", "level": level})
    if st.toggle("Тижнева сезонність", key="act_weekly"):
        cols = st.columns(7)
        weights = [cols[i].number_input(WEEKDAYS[i], min_value=0.0, step=0.05, key=f"act_w{i}")
                   for i in range(7)]
        parts.append({"type": "weekly", "weights": weights, "start_weekday": start_date.weekday()})
    if st.toggle("Випадкові сплески (збори, резонансні події)", key="act_camp"):
        cols = st.columns(3)
        rate = cols[0].number_input("Ймовірність старту сплеску за день", min_value=0.0, max_value=1.0,
                                    step=0.005, format="%.4f", key="camp_rate",
                                    help="0.02 — у середньому один сплеск на 50 днів.")
        boost = cols[1].number_input("Множник активності на початку", min_value=0.0, step=0.5, key="camp_boost")
        dur = cols[2].number_input("Тривалість, днів", min_value=1, max_value=365, step=1, key="camp_dur",
                                   help="Ефект згасає лінійно від множника до 1.")
        parts.append({"type": "campaigns", "rate_per_day": rate, "boost": boost, "duration_days": int(dur)})
    if not parts:
        activity = {"type": "constant", "level": 1.0}
    elif len(parts) == 1:
        activity = parts[0]
    else:
        activity = {"type": "combined", "parts": parts}

cfg: dict | None = None
if not errors:
    total = sum(g["share"] for g in groups)
    candidate = {"n_actors": int(n_actors), "steps_per_day": int(steps), "activity": activity,
                 "groups": [{**g, "share": g["share"] / total} for g in groups]}
    try:
        check = api("POST", "/api/configs/check", json=candidate)
        cfg = candidate
        for idx, gs in enumerate(check["groups"]):
            summaries[idx].caption(
                f"≈ {fmt(gs['size'])} акторів · ≈ {fmt(gs['donations_per_day'], 1)} донатів за день · "
                f"середній донат {fmt(gs['mean_amount'])} грн · очікувано ≈ {fmt(gs['expected_daily_sum'])} грн "
                "за день (без урахування сезонності й сплесків)")
    except ApiError as e:
        errors.append(str(e))

with tab_params:
    if errors:
        st.error("Виправте параметри:\n\n" + "\n".join(f"* {e}" for e in errors))

with st.sidebar:
    st.header("Зберегти сценарій")
    st.download_button("Завантажити поточний сценарій (JSON)",
                       data=json.dumps(cfg or {}, ensure_ascii=False, indent=2),
                       file_name="сценарій.json", mime="application/json",
                       disabled=cfg is None, width="stretch")
    st.text_input("Назва сценарію", key="save_name")
    st.button("Зберегти на сервері", on_click=cb_save_config, args=(cfg,),
              disabled=cfg is None, width="stretch")

run_key = json.dumps({"cfg": cfg, "n_days": n_days, "start": str(start_date), "fast": ss.fast,
                      "seed": None if ss.seed_random else int(ss.seed)}, sort_keys=True, ensure_ascii=False)
if run_clicked:
    if cfg is None:
        st.error("Симуляцію не запущено: у параметрах є помилки (вкладка 1).")
    else:
        body = {"config": cfg, "n_days": n_days, "start_date": str(start_date),
                "seed": None if ss.seed_random else int(ss.seed), "fast": bool(ss.fast)}
        try:
            with st.spinner("Моделювання на сервері…"):
                resp = api("POST", "/api/simulations", json=body)
            df = pd.DataFrame({"total": resp["total"], "count": resp["count"], "activity": resp["activity"]},
                              index=pd.to_datetime(resp["dates"]))
            for name, values in resp["groups"].items():
                df[f"total_{name}"] = values
            df.index.name = "date"
            ss.sim = {"key": run_key, "df": df, "seed": resp["seed"], "stats": resp["stats"],
                      "theory": resp["theory"], "constant": resp["theory"] is not None,
                      "start_date": start_date}
        except ApiError as e:
            st.error(f"Сервер відхилив запит: {e}")

sim = ss.get("sim")

with tab_results:
    if sim is None:
        st.info("Задайте параметри на вкладці 1 і натисніть «▶ Запустити симуляцію».")
    else:
        if sim["key"] != run_key and not ss.seed_random:
            st.warning("Параметри змінилися після останнього запуску. Натисніть «▶ Запустити симуляцію», "
                       "щоб оновити результати.")
        df = sim["df"]
        total, count = df["total"].to_numpy(), df["count"].to_numpy()
        c = st.columns(4)
        c[0].metric("Середня сума за день", f"{fmt(sim['stats']['mean'])} грн")
        c[1].metric("СКВ денної суми", f"{fmt(sim['stats']['std'])} грн")
        c[2].metric("Донатів за день (сер.)", fmt(count.mean(), 1))
        c[3].metric("Середній донат", f"{fmt(total.sum() / count.sum()) if count.sum() else '—'} грн")
        if sim["theory"]:
            st.caption(f"Теоретично (формули складеного біноміального процесу): середнє "
                       f"{fmt(sim['theory']['mean'])} грн, СКВ {fmt(sim['theory']['std'])} грн. "
                       f"Зерно: {sim['seed']}, днів: {len(df)}.")
        else:
            st.caption(f"Зерно: {sim['seed']}, днів: {len(df)}.")

        st.subheader("Сума донатів за день, грн")
        st.line_chart(df["total"], y_label="грн", x_label="дата")

        group_cols = [col for col in df.columns if col.startswith("total_")]
        if len(group_cols) > 1:
            st.subheader("Внесок груп, грн")
            st.area_chart(df[group_cols].rename(columns=lambda s: s[len("total_"):]), y_label="грн", stack=True)
        if not sim["constant"]:
            st.subheader("Множник активності m(d)")
            st.line_chart(df["activity"], x_label="дата")

        c1, c2 = st.columns([1.4, 1])
        with c1:
            st.subheader("Розподіл денних сум")
            st.bar_chart(histogram_frame({"Модель": total}), y_label="частка днів")
        with c2:
            st.subheader("Інтегральні характеристики")
            st.dataframe(stats_table({"Модель": sim["stats"]}), width="stretch")

        st.download_button("Завантажити ряд (CSV)", df.to_csv(encoding="utf-8-sig").encode("utf-8-sig"),
                           file_name="модельний_ряд.csv", mime="text/csv")

with tab_compare:
    if real is None:
        st.info("Завантажте файл з реальним рядом у бічній панелі (розділ «Реальні дані»). "
                "Підходить журнал транзакцій або денний ряд у CSV/Excel — див. data/README.md.")
    else:
        st.caption(f"Реальний ряд: {len(real)} днів, {real.index[0]:%d.%m.%Y} – {real.index[-1]:%d.%m.%Y}, "
                   f"середнє {fmt(real_stats['mean'])} грн за день.")
        if sim is None:
            st.line_chart(real, y_label="грн")
            st.dataframe(stats_table({"Реальний ряд": real_stats}), width="stretch")
            st.info("Запустіть симуляцію, щоб порівняти з моделлю.")
        else:
            model = sim["df"]["total"].to_numpy()
            try:
                cmp_ = api("POST", "/api/comparisons", json={"target": real.tolist(), "model": model.tolist()})
            except ApiError as e:
                st.error(f"Порівняння не вдалося: {e}")
                cmp_ = None
            if cmp_ is not None:
                n = cmp_["n_days"]
                if len(real) != len(model):
                    st.warning(f"Довжини рядів різні (реальний {len(real)}, модель {len(model)} днів): "
                               f"порівнюються перші {n} днів. Увімкніть «Довжина ряду й дати як у реальних "
                               "даних» у бічній панелі.")
                r, m = real.to_numpy()[:n], model[:n]
                st.line_chart(pd.DataFrame({"Реальний ряд": r, "Модель": m}, index=real.index[:n]), y_label="грн")
                c = st.columns(3)
                c[0].metric("Відстань за статистиками", fmt(cmp_["stats_distance"], 3),
                            help="Зважена середньоквадратична розбіжність: " + ", ".join(DEFAULT_KEYS) +
                                 ". Відносна для грошових величин. Менше — краще.")
                c[1].metric("Колмогоров–Смирнов", fmt(cmp_["ks_distance"], 3),
                            help="Максимальна різниця функцій розподілу денних сум (0…1).")
                c[2].metric("Вассерштейн W₁", f"{fmt(cmp_['wasserstein'])} грн",
                            help="Середній зсув квантилів денних сум.")
                c1, c2 = st.columns([1, 1.3])
                with c1:
                    st.dataframe(stats_table({"Реальний ряд": cmp_["target_stats"], "Модель": cmp_["model_stats"]}),
                                 width="stretch")
                with c2:
                    st.bar_chart(histogram_frame({"Реальний ряд": r, "Модель": m}), stack=False,
                                 y_label="частка днів")

with tab_calib:
    st.markdown("Підбір параметрів моделі так, щоб статистики модельного ряду збіглися зі статистиками "
                "цільового ряду (метод крос-ентропії). Кількість акторів N і форма розподілів беруться "
                "з вкладки 1, тут обираєте, **які параметри шукати** і в яких межах. Калібрування виконується "
                "на сервері у фоні; сторінка опитує його стан.")
    st.info("Середня денна сума залежить лише від добутку N·p·(середній донат). Якщо шукати і p, і суму "
            "донату водночас, їх розділяє тільки дисперсія ряду, тому результат може бути нестійким.",
            icon="ℹ️")
    if cfg is None:
        st.error("Спершу виправте параметри на вкладці 1.")
    else:
        targets = []
        if real is not None:
            targets.append("Реальний ряд")
        if sim is not None:
            targets.append("Ряд останньої симуляції (перевірка методу)")
        if not targets:
            st.info("Потрібна ціль: завантажте реальний ряд або запустіть симуляцію (її ряд можна взяти "
                    "за синтетичну ціль, щоб перевірити, чи метод відновлює параметри).")
        else:
            target_name = st.radio("Цільовий ряд", targets, horizontal=True, key="calib_target")
            if target_name == "Реальний ряд":
                target, target_index = real.to_numpy(), real.index
            else:
                target, target_index = sim["df"]["total"].to_numpy(), sim["df"].index

            cfg_json = json.dumps(cfg, ensure_ascii=False, sort_keys=True)
            try:
                cands = calibration_parameters(cfg_json)
            except ApiError as e:
                cands = []
                st.error(f"Не вдалося отримати параметри: {e}")
            table = pd.DataFrame({
                "Шукати": [c["default_selected"] for c in cands],
                "Параметр": [c["label"] for c in cands],
                "Зараз": [c["value"] for c in cands],
                "Мін": [c["low"] for c in cands],
                "Макс": [c["high"] for c in cands],
                "Лог. шкала": [c["log_scale"] for c in cands],
            })
            ed_key = "calib_ed_" + hashlib.md5(cfg_json.encode()).hexdigest()[:10]
            edited = st.data_editor(
                table, key=ed_key, hide_index=True, width="stretch", disabled=["Параметр", "Зараз"],
                column_config={
                    "Зараз": st.column_config.NumberColumn(format="%.6g"),
                    "Мін": st.column_config.NumberColumn(format="%.6g"),
                    "Макс": st.column_config.NumberColumn(format="%.6g"),
                    "Лог. шкала": st.column_config.CheckboxColumn(
                        help="Пошук у логарифмічній шкалі — для величин, що можуть відрізнятися на порядки."),
                })

            c = st.columns([2.5, 1])
            keys = c[0].multiselect("Статистики, які мають збігтися", list(STAT_LABELS),
                                    default=list(DEFAULT_KEYS), format_func=STAT_LABELS.get, key="calib_keys")
            ks_w = c[1].number_input("Вага відстані К–С", min_value=0.0, step=0.5, value=0.0, key="calib_ks",
                                     help="Додатково штрафує різницю розподілів денних сум.")
            c = st.columns(4)
            n_iter = c[0].number_input("Ітерацій", min_value=1, max_value=200, value=20, key="calib_iter")
            pop = c[1].number_input("Кандидатів за ітерацію", min_value=4, max_value=200, value=30, key="calib_pop")
            reps = c[2].number_input("Прогонів на кандидата", min_value=1, max_value=20, value=3, key="calib_reps",
                                     help="Модель випадкова, тому значення метрики усереднюється.")
            cseed = c[3].number_input("Зерно", min_value=0, value=1, key="calib_seed")

            chosen = [{"id": cand["id"], "low": float(row["Мін"]), "high": float(row["Макс"]),
                       "log_scale": bool(row["Лог. шкала"])}
                      for cand, (_, row) in zip(cands, edited.iterrows()) if row["Шукати"]]
            problems = []
            if not chosen:
                problems.append("позначте хоча б один параметр у стовпці «Шукати»")
            if not keys:
                problems.append("оберіть хоча б одну статистику")
            for msg in problems:
                st.warning(msg)

            active = bool(ss.get("calib_job"))
            if st.button("Запустити калібрування", type="primary", disabled=bool(problems) or active):
                body = {"config": cfg, "target": target.tolist(), "start_date": str(target_index[0].date()),
                        "parameters": chosen, "keys": keys, "ks_weight": ks_w, "n_iter": int(n_iter),
                        "pop_size": int(pop), "n_reps": int(reps), "seed": int(cseed), "fast": bool(ss.fast)}
                try:
                    job = api("POST", "/api/calibrations", json=body)
                    ss.calib_job = job["id"]
                    ss.calib_meta = {"target": target, "index": target_index, "target_name": target_name}
                except ApiError as e:
                    st.error(f"Сервер відхилив запит: {e}")

            if ss.get("calib_job"):
                st.button("Скасувати калібрування", on_click=cb_cancel_calibration)
                bar = st.progress(0.0, text="Калібрування в черзі…")
                try:
                    while True:
                        job = api("GET", f"/api/calibrations/{ss.calib_job}")
                        bar.progress(job["progress"], text=f"Сервер: {job['status']}, обчислено кандидатів "
                                                           f"{job['evaluations']} з ≤ {job['total_evaluations']}")
                        if job["status"] not in ("queued", "running"):
                            break
                        time.sleep(0.5)
                    ss.calib_job = None
                    if job["status"] == "done":
                        ss.calib = {"result": job["result"], **ss.calib_meta}
                        st.rerun()
                    elif job["status"] == "failed":
                        st.error(f"Калібрування завершилося з помилкою: {job['error']}")
                    else:
                        st.warning("Калібрування скасовано.")
                except ApiError as e:
                    ss.calib_job = None
                    st.error(f"Втрачено зв'язок із задачею: {e}")

            cal = ss.get("calib")
            if cal is not None:
                res = cal["result"]
                st.divider()
                st.subheader("Результат калібрування")
                c1, c2 = st.columns([1.3, 1])
                with c1:
                    st.dataframe(pd.DataFrame(
                        [{"Параметр": p["label"], "Було": f"{p['initial']:.6g}", "Знайдено": f"{p['found']:.6g}"}
                         for p in res["params"]]).set_index("Параметр"), width="stretch")
                    st.caption(f"Значення цільової функції: {res['best_value']:.4f} (менше — краще). "
                               f"Ціль: {cal['target_name'].lower()}.")
                    st.button("Перенести знайдені параметри у форму", on_click=cb_apply_calibration,
                              type="primary")
                with c2:
                    st.line_chart(pd.Series(res["history"], name="найкраще значення",
                                            index=pd.RangeIndex(1, len(res["history"]) + 1, name="ітерація")),
                                  y_label="цільова функція")
                st.line_chart(pd.DataFrame({"Ціль": cal["target"], "Відкалібрована модель": res["fitted"]},
                                           index=cal["index"]), y_label="грн")
                st.dataframe(stats_table({"Ціль": res["target_stats"], "Модель": res["model_stats"]}),
                             width="stretch")
