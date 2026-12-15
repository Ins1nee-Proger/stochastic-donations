from __future__ import annotations

import datetime as dt
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .service import Cancelled, ServiceError, run_calibration

MAX_JOBS_KEPT = 50

@dataclass
class Job:
    id: str
    total_evaluations: int
    status: str = "queued"
    evaluations: int = 0
    created_at: dt.datetime = field(default_factory=dt.datetime.now)
    finished_at: dt.datetime | None = None
    error: str | None = None
    result: dict | None = None
    cancel_requested: bool = False

    def as_dict(self) -> dict:
        progress = 1.0 if self.status == "done" else min(1.0, self.evaluations / max(1, self.total_evaluations))
        return {"id": self.id, "status": self.status, "progress": progress,
                "evaluations": self.evaluations, "total_evaluations": self.total_evaluations,
                "created_at": self.created_at, "finished_at": self.finished_at,
                "error": self.error, "result": self.result}

class JobManager:
    def __init__(self, workers: int = 2):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="calib")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, request: dict) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], total_evaluations=request["n_iter"] * request["pop_size"])
        with self._lock:
            self._jobs[job.id] = job
            self._forget_old()
        self._pool.submit(self._run, job, request)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Job | None:
        job = self.get(job_id)
        if job is not None and job.status in ("queued", "running"):
            job.cancel_requested = True
        return job

    def _run(self, job: Job, request: dict) -> None:
        if job.cancel_requested:
            job.status, job.finished_at = "cancelled", dt.datetime.now()
            return
        job.status = "running"

        def progress(done: int, total: int) -> None:
            job.evaluations = done

        try:
            job.result = run_calibration(request, progress=progress, should_stop=lambda: job.cancel_requested)
            job.status = "done"
        except Cancelled:
            job.status = "cancelled"
        except ServiceError as e:
            job.status, job.error = "failed", str(e)
        except Exception as e:
            job.status, job.error = "failed", f"{type(e).__name__}: {e}"
        job.finished_at = dt.datetime.now()

    def _forget_old(self) -> None:
        finished = [j for j in self._jobs.values() if j.status in ("done", "failed", "cancelled")]
        for j in sorted(finished, key=lambda j: j.created_at)[: max(0, len(self._jobs) - MAX_JOBS_KEPT)]:
            del self._jobs[j.id]
