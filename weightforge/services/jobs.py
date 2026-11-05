"""Background job manager with SQLite crash-safe persistence, progress tracking, and cooperative cancellation (Slices 7.3 & 10.5)."""

import asyncio
import datetime
import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from weightforge.activations.intervention_schemas import SweepRequest
from weightforge.config import get_settings
from weightforge.core.errors import DomainError, Invalid, NotFound
from weightforge.core.singletons import singleton
from weightforge.evaluation.schemas import EvaluationRequest

JobKind = Literal["sweep_interventions", "evaluate"]
JobStatus = Literal["queued", "running", "completed", "cancelled", "failed"]


class BackgroundJobSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    kind: JobKind
    model_id: str | None = None
    sweep_request: SweepRequest | None = None
    evaluation_request: EvaluationRequest | None = None


class BackgroundJobStatusResponse(BaseModel):
    job_id: str
    kind: JobKind
    status: JobStatus
    progress: float = Field(..., ge=0.0, le=1.0)
    completed_steps: int = 0
    total_steps: int = 1
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: str
    updated_at: str


class BackgroundJobManager:
    """Tracks background jobs with crash-safe SQLite persistence, progress, and cooperative cancellation."""

    def __init__(self):
        self._lock = threading.RLock()
        self._jobs: dict[str, BackgroundJobStatusResponse] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._db_initialized = False

    def _sqlite_path(self) -> Path:
        settings = get_settings()
        settings.ensure_dirs()
        url = settings.resolved_database_url()
        for prefix in ("sqlite+aiosqlite:///", "sqlite:///"):
            if url.startswith(prefix):
                return Path(url.removeprefix(prefix))
        return settings.data_dir / "weightforge.db"

    def _ensure_table(self) -> None:
        if self._db_initialized:
            return
        db_path = self._sqlite_path()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS background_jobs (
                    job_id VARCHAR(64) PRIMARY KEY,
                    kind VARCHAR(64) NOT NULL,
                    status VARCHAR(32) NOT NULL,
                    progress FLOAT NOT NULL,
                    completed_steps INTEGER NOT NULL,
                    total_steps INTEGER NOT NULL,
                    result_json TEXT,
                    error TEXT,
                    created_at VARCHAR(64) NOT NULL,
                    updated_at VARCHAR(64) NOT NULL
                )
                """
            )
            # Crash recovery: any job left in queued/running from a prior crashed process is marked failed
            now = datetime.datetime.now(datetime.UTC).isoformat()
            conn.execute(
                """
                UPDATE background_jobs
                SET status = 'failed', error = 'Interrupted by server restart (crash recovery)', updated_at = ?
                WHERE status IN ('queued', 'running')
                """,
                (now,),
            )
            conn.commit()
            for row in conn.execute(
                "SELECT job_id, kind, status, progress, completed_steps, total_steps, result_json, error, created_at, updated_at FROM background_jobs"
            ):
                (jid, kind, st, prog, comp, tot, res_j, err, c_at, u_at) = row
                if jid not in self._jobs:
                    self._jobs[jid] = BackgroundJobStatusResponse(
                        job_id=jid,
                        kind=kind,
                        status=st,
                        progress=float(prog),
                        completed_steps=int(comp),
                        total_steps=int(tot),
                        result=json.loads(res_j) if res_j else None,
                        error=err,
                        created_at=c_at,
                        updated_at=u_at,
                    )
            self._db_initialized = True
        finally:
            conn.close()

    def _persist_job(self, job: BackgroundJobStatusResponse) -> None:
        self._ensure_table()
        db_path = self._sqlite_path()
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        try:
            conn.execute(
                """
                INSERT INTO background_jobs (
                    job_id, kind, status, progress, completed_steps, total_steps,
                    result_json, error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status = excluded.status,
                    progress = excluded.progress,
                    completed_steps = excluded.completed_steps,
                    total_steps = excluded.total_steps,
                    result_json = excluded.result_json,
                    error = excluded.error,
                    updated_at = excluded.updated_at
                """,
                (
                    job.job_id,
                    job.kind,
                    job.status,
                    job.progress,
                    job.completed_steps,
                    job.total_steps,
                    json.dumps(job.result) if job.result is not None else None,
                    job.error,
                    job.created_at,
                    job.updated_at,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def submit(self, req: BackgroundJobSubmitRequest) -> BackgroundJobStatusResponse:
        if req.kind == "sweep_interventions" and req.sweep_request is None:
            raise Invalid("sweep_interventions job requires sweep_request")
        if req.kind == "evaluate" and req.evaluation_request is None:
            raise Invalid("evaluate job requires evaluation_request")

        job_id = f"job-{uuid.uuid4().hex[:10]}"
        now = datetime.datetime.now(datetime.UTC).isoformat()
        total_steps = 1
        if req.kind == "sweep_interventions" and req.sweep_request is not None:
            total_steps = max(1, len(req.sweep_request.hook_points))
        elif req.kind == "evaluate" and req.evaluation_request is not None:
            total_steps = max(1, len(req.evaluation_request.protocol.panels))

        status = BackgroundJobStatusResponse(
            job_id=job_id,
            kind=req.kind,
            status="queued",
            progress=0.0,
            completed_steps=0,
            total_steps=total_steps,
            created_at=now,
            updated_at=now,
        )
        cancel_ev = threading.Event()
        with self._lock:
            self._ensure_table()
            self._jobs[job_id] = status
            self._cancel_flags[job_id] = cancel_ev
            self._persist_job(status)

        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(self._execute_job(job_id, req, cancel_ev))
            with self._lock:
                self._tasks[job_id] = task
        except RuntimeError:
            pass
        return status

    async def _execute_job(
        self,
        job_id: str,
        req: BackgroundJobSubmitRequest,
        cancel_ev: threading.Event,
    ) -> None:
        from weightforge.services import get_experiment_service

        self._update(job_id, status="running", progress=0.1)
        await asyncio.sleep(0.01)
        if cancel_ev.is_set():
            self._update(job_id, status="cancelled", progress=0.0)
            return

        svc = get_experiment_service()
        try:
            if req.kind == "sweep_interventions":
                assert req.sweep_request is not None
                if not req.model_id:
                    raise Invalid("sweep_interventions job requires model_id")
                res, _ = await svc.sweep_interventions(req.model_id, req.sweep_request)
                if cancel_ev.is_set():
                    self._update(job_id, status="cancelled")
                    return
                self._update(
                    job_id,
                    status="completed",
                    progress=1.0,
                    completed_steps=len(req.sweep_request.hook_points),
                    result={"experiment_id": res.experiment_id, "counts": res.counts.model_dump(mode="json")},
                )
            elif req.kind == "evaluate":
                assert req.evaluation_request is not None
                res_eval, _ = await svc.evaluate(req.evaluation_request)
                if cancel_ev.is_set():
                    self._update(job_id, status="cancelled")
                    return
                self._update(
                    job_id,
                    status="completed",
                    progress=1.0,
                    completed_steps=len(req.evaluation_request.protocol.panels),
                    result={"evaluation_id": res_eval.evaluation_id, "status": res_eval.status},
                )
        except (DomainError, RuntimeError, ValueError, TypeError, OSError) as exc:
            if cancel_ev.is_set():
                self._update(job_id, status="cancelled")
            else:
                self._update(job_id, status="failed", error=str(exc))

    def _update(
        self,
        job_id: str,
        *,
        status: JobStatus | None = None,
        progress: float | None = None,
        completed_steps: int | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> BackgroundJobStatusResponse:
        with self._lock:
            cur = self._jobs.get(job_id)
            if cur is None:
                raise NotFound(f"Job '{job_id}' not found")
            updated = cur.model_copy(
                update={
                    "status": status if status is not None else cur.status,
                    "progress": progress if progress is not None else cur.progress,
                    "completed_steps": completed_steps if completed_steps is not None else cur.completed_steps,
                    "result": result if result is not None else cur.result,
                    "error": error if error is not None else cur.error,
                    "updated_at": datetime.datetime.now(datetime.UTC).isoformat(),
                }
            )
            self._jobs[job_id] = updated
            self._persist_job(updated)
            return updated

    def get(self, job_id: str) -> BackgroundJobStatusResponse:
        with self._lock:
            self._ensure_table()
            cur = self._jobs.get(job_id)
            if cur is None:
                raise NotFound(f"Job '{job_id}' not found")
            return cur

    def list_jobs(self) -> list[BackgroundJobStatusResponse]:
        with self._lock:
            self._ensure_table()
            return list(self._jobs.values())

    def cancel(self, job_id: str) -> BackgroundJobStatusResponse:
        with self._lock:
            cur = self._jobs.get(job_id)
            if cur is None:
                raise NotFound(f"Job '{job_id}' not found")
            flag = self._cancel_flags.get(job_id)
            if flag is not None:
                flag.set()
            if cur.status in {"queued", "running"}:
                return self._update(job_id, status="cancelled")
            return cur


@singleton
def get_job_manager() -> BackgroundJobManager:
    return BackgroundJobManager()
