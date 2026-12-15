from __future__ import annotations

from pathlib import Path

import numpy as np

DATE_CANDIDATES = ("date", "datetime", "time", "дата", "Дата", "created_at", "timestamp")
AMOUNT_CANDIDATES = ("amount", "sum", "value", "сума", "Сума", "total", "uah")

def _pick(columns, candidates, kind):
    lower = {c.lower(): c for c in columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    raise ValueError(f"Не вдалося знайти колонку з {kind}. Є колонки: {list(columns)}. "
                     f"Передайте назву явно (date_col=... / amount_col=...).")

def _parse_dates(col, dayfirst: bool):
    import pandas as pd

    if pd.api.types.is_datetime64_any_dtype(col):
        out = col
    else:
        raw = col.astype(str).str.strip()
        iso = raw.str.match(r"^\d{4}-\d{1,2}-\d{1,2}")
        out = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
        if iso.any():
            parsed = pd.to_datetime(raw[iso], errors="coerce", utc=True).dt.tz_localize(None)
            out[iso] = parsed
        if (~iso).any():
            out[~iso] = pd.to_datetime(raw[~iso], dayfirst=dayfirst, errors="coerce")
    if getattr(out.dt, "tz", None) is not None:
        out = out.dt.tz_localize(None)
    return out

def load_daily_series(path: str | Path, date_col: str | None = None, amount_col: str | None = None,
                      sep: str | None = None, dayfirst: bool = True):
    import pandas as pd

    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=sep, engine="python")
    date_col = date_col or _pick(df.columns, DATE_CANDIDATES, "датою")
    amount_col = amount_col or _pick(df.columns, AMOUNT_CANDIDATES, "сумою")

    dates = _parse_dates(df[date_col], dayfirst)
    amounts = pd.to_numeric(df[amount_col].astype(str).str.replace(" ", "").str.replace(",", "."),
                            errors="coerce")
    clean = pd.DataFrame({"date": dates.dt.normalize(), "amount": amounts}).dropna()
    if clean.empty:
        raise ValueError("Після очищення не залишилося жодного рядка з датою й сумою")
    daily = clean.groupby("date")["amount"].sum()
    full_index = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    return daily.reindex(full_index, fill_value=0.0).rename("total")

def save_daily_series(series, path: str | Path) -> None:
    import pandas as pd

    s = pd.Series(np.asarray(series), name="total") if not hasattr(series, "index") else series
    s.to_frame("total").rename_axis("date").to_csv(path)
