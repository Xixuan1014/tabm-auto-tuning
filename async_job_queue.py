"""In-process async task queue wrapping blocking functions."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4


JobStatus = Literal["queued", "running", "succeeded", "failed"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class Job:
    id: str
    status: JobStatus = "queued"
    result: Any = None
    error: str | None = None
    created_at: str = field(default_factory=utc_now)
    started_at: str | None = None
    finished_at: str | None = None

    def public_dict(self) -> dict[str, Any]:
        return asdict(self)


class AsyncJobQueue:
    """Take tasks from asyncio.Queue and run blocking functions in a thread."""

    def __init__(
        self,
        executor: Callable[[Any], Any],
        *,
        maxsize: int = 20,
        worker_count: int = 1,
    ) -> None:
        self.executor = executor
        self.queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=maxsize)
        self.worker_count = worker_count
        self.jobs: dict[str, Job] = {}
        self._workers: list[asyncio.Task[None]] = []

    async def start(self) -> None:
        if self._workers:
            return
        self._workers = [
            asyncio.create_task(self._worker(), name=f"job-worker-{index}")
            for index in range(self.worker_count)
        ]

    async def stop(self) -> None:
        for worker in self._workers:
            worker.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    def submit(self, payload: Any) -> tuple[Job, int]:
        job = Job(id=str(uuid4()))
        try:
            self.queue.put_nowait((job.id, payload))
        except asyncio.QueueFull:
            raise
        self.jobs[job.id] = job
        return job, self.queue.qsize()

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    async def _worker(self) -> None:
        while True:
            job_id, payload = await self.queue.get()
            job = self.jobs[job_id]
            job.status = "running"
            job.started_at = utc_now()
            try:
                job.result = await asyncio.to_thread(self.executor, payload)
            except Exception as exc:
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
            else:
                job.status = "succeeded"
            finally:
                job.finished_at = utc_now()
                self.queue.task_done()
