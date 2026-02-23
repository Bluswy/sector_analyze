from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timezone
from threading import Lock
from typing import Any
from uuid import uuid4

from app.models import Market
from app.service import MonitorService


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RefreshJob:
    job_id: str
    query_date: str
    markets: list[str]
    status: str
    created_at: str
    updated_at: str
    result: dict[str, Any] | None = None
    error: str | None = None
    future: Future | None = None


class RefreshTaskManager:
    def __init__(self, service: MonitorService, max_workers: int = 2):
        self.service = service
        self.pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="refresh-task")
        self.lock = Lock()
        self.jobs: dict[str, RefreshJob] = {}

    def submit(self, as_of: date | None, market: Market | None, force: bool = False) -> RefreshJob:
        markets = [market.value] if market else list(self.service.config.refresh.enabled_markets)
        query_date = (as_of or date.today()).isoformat()
        now = _utc_now()
        job = RefreshJob(
            job_id=uuid4().hex[:16],
            query_date=query_date,
            markets=markets,
            status="running",
            created_at=now,
            updated_at=now,
        )

        def run() -> dict[str, Any]:
            return self.service.refresh_daily(as_of=as_of, market=market, force=force)

        future = self.pool.submit(run)
        job.future = future
        with self.lock:
            self.jobs[job.job_id] = job
        future.add_done_callback(lambda fut: self._finalize(job.job_id, fut))
        return job

    def _finalize(self, job_id: str, future: Future) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            return
        job.updated_at = _utc_now()
        try:
            result = future.result()
            job.result = result
            status = str((result or {}).get("status") or "")
            job.status = "success" if status == "success" else "failed"
            if status != "success":
                job.error = str((result or {}).get("error") or "refresh failed")
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)

    def get(self, job_id: str) -> RefreshJob | None:
        with self.lock:
            return self.jobs.get(job_id)
