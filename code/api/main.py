from __future__ import annotations

import logging
import time
from pathlib import Path
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from donation_sim import __version__ as model_version
from donation_sim.data import load_daily_series
from donation_sim.metrics import series_stats

from . import schemas as S
from . import service
from .jobs import JobManager
from .storage import InvalidName, ScenarioStore

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
log = logging.getLogger("donation_api")

app = FastAPI(
    title="Donation Model API",
    version="1.0.0",
    description="REST API агентної (стохастичної) моделі благодійних внесків: симуляція денного ряду "
                "донатів, порівняння з реальними даними, калібрування параметрів, збереження сценаріїв.",
)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
                   allow_methods=["*"], allow_headers=["*"])

jobs = JobManager()

def store() -> ScenarioStore:
    return ScenarioStore.from_env()

@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Process-Time"] = f"{ms:.1f}"
    log.info("%s %s -> %s (%.1f ms)", request.method, request.url.path, response.status_code, ms)
    return response

@app.exception_handler(service.ServiceError)
async def service_error(_: Request, exc: service.ServiceError):
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content={"detail": str(exc)})

@app.exception_handler(InvalidName)
async def invalid_name(_: Request, exc: InvalidName):
    return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")

@app.get("/api/health", tags=["service"])
def health():
    return {"status": "ok", "api_version": app.version, "model_version": model_version}

@app.post("/api/configs/check", response_model=S.ConfigCheckOut, tags=["model"])
def check_config(cfg: S.ModelConfigIn):
    return service.check_config(cfg.model_dump())

@app.post("/api/simulations", response_model=S.SimulationOut, tags=["model"])
def create_simulation(req: S.SimulationIn):
    return service.run_simulation(req.config.model_dump(), req.n_days, req.start_date, req.seed, req.fast)

@app.post("/api/series", response_model=S.SeriesOut, tags=["data"])
async def upload_series(file: UploadFile = File(..., description="CSV, XLSX або XLS"),
                        date_col: str = Form(""), amount_col: str = Form("")):
    suffix = Path(file.filename or "data.csv").suffix.lower()
    if suffix not in (".csv", ".txt", ".xlsx", ".xls"):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "підтримуються файли CSV, TXT, XLSX, XLS")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "файл більший за 20 МБ")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        path = f.name
    try:
        series = load_daily_series(path, date_col=date_col or None, amount_col=amount_col or None)
    except Exception as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"не вдалося прочитати файл: {e}") from e
    finally:
        Path(path).unlink(missing_ok=True)
    return service.clean({"filename": file.filename, "dates": [d.date() for d in series.index],
                          "values": series.round(2).tolist(), "stats": series_stats(series.to_numpy())})

@app.post("/api/comparisons", response_model=S.ComparisonOut, tags=["data"])
def create_comparison(req: S.ComparisonIn):
    return service.compare(req.target, req.model)

@app.post("/api/calibrations/parameters", response_model=list[S.CandidateOut], tags=["calibration"])
def calibration_parameters(cfg: S.ModelConfigIn):
    return service.public_candidates(cfg.model_dump())

@app.post("/api/calibrations", response_model=S.JobOut, status_code=status.HTTP_202_ACCEPTED,
          tags=["calibration"])
def create_calibration(req: S.CalibrationIn, response: Response):
    body = req.model_dump()
    service.build_model(body["config"])           # некоректна конфігурація -> 422 одразу
    known = {c["id"] for c in service.calibration_candidates(body["config"])}
    missing = [p["id"] for p in body["parameters"] if p["id"] not in known]
    if missing:
        raise service.ServiceError(f"невідомі параметри: {missing}")
    job = jobs.submit(body)
    response.headers["Location"] = f"/api/calibrations/{job.id}"
    return job.as_dict()

@app.get("/api/calibrations/{job_id}", response_model=S.JobOut, tags=["calibration"])
def get_calibration(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "задачу не знайдено")
    return job.as_dict()

@app.delete("/api/calibrations/{job_id}", response_model=S.JobOut, tags=["calibration"])
def cancel_calibration(job_id: str):
    job = jobs.cancel(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "задачу не знайдено")
    return job.as_dict()

@app.get("/api/scenarios", response_model=list[S.ScenarioInfo], tags=["scenarios"])
def list_scenarios():
    return store().list()

@app.get("/api/scenarios/{name}", tags=["scenarios"])
def get_scenario(name: str):
    cfg = store().get(name)
    if cfg is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"сценарій «{name}» не знайдено")
    return cfg

@app.put("/api/scenarios/{name}", tags=["scenarios"])
def put_scenario(name: str, cfg: S.ModelConfigIn, response: Response):
    data = cfg.model_dump()
    service.build_model(data)
    created = store().put(name, data)
    response.status_code = status.HTTP_201_CREATED if created else status.HTTP_200_OK
    return {"name": name, "created": created}

@app.delete("/api/scenarios/{name}", status_code=status.HTTP_204_NO_CONTENT, tags=["scenarios"])
def delete_scenario(name: str):
    if not store().delete(name):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"сценарій «{name}» не знайдено")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
