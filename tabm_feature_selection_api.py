"""FastAPI async queue API for tabm_feature_selection."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

if __package__:
    from .async_job_queue import AsyncJobQueue
    from .tabm_feature_selection import select_features
else:
    from async_job_queue import AsyncJobQueue
    from tabm_feature_selection import select_features


class FeatureSelectionRequest(BaseModel):
    """JSON records representation of a DataFrame."""

    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] = Field(min_length=1)


class JobAccepted(BaseModel):
    job_id: str
    status: str
    queue_position: int


def run_feature_selection(records: list[dict[str, Any]]) -> list[str]:
    """Build a DataFrame in a worker thread and call the original selector."""
    df = pd.DataFrame.from_records(records)
    return select_features(df)


def create_app(
    *,
    selector: Callable[[list[dict[str, Any]]], list[str]] = run_feature_selection,
    queue_maxsize: int = 20,
    worker_count: int = 1,
) -> FastAPI:
    job_queue = AsyncJobQueue(
        selector,
        maxsize=queue_maxsize,
        worker_count=worker_count,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.feature_selection_queue = job_queue
        await job_queue.start()
        try:
            yield
        finally:
            await job_queue.stop()

    api = FastAPI(
        title="TabM Feature Selection API",
        version="1.0.0",
        lifespan=lifespan,
    )

    @api.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        queue: AsyncJobQueue = request.app.state.feature_selection_queue
        return {
            "status": "ok",
            "queue_size": queue.queue.qsize(),
            "queue_capacity": queue.queue.maxsize,
            "workers": queue.worker_count,
        }

    @api.post(
        "/feature-selection/jobs",
        response_model=JobAccepted,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def submit_feature_selection(
        body: FeatureSelectionRequest,
        request: Request,
    ) -> JobAccepted:
        columns = set().union(*(record.keys() for record in body.records))
        missing = {"role", "flagy"} - columns
        if missing:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Missing required columns: {', '.join(sorted(missing))}",
            )

        queue: AsyncJobQueue = request.app.state.feature_selection_queue
        try:
            job, position = queue.submit(body.records)
        except asyncio.QueueFull as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Feature-selection queue is full, please retry later",
            ) from exc
        return JobAccepted(
            job_id=job.id,
            status=job.status,
            queue_position=position,
        )

    @api.get("/feature-selection/jobs/{job_id}")
    async def get_feature_selection_job(
        job_id: str,
        request: Request,
    ) -> dict[str, Any]:
        queue: AsyncJobQueue = request.app.state.feature_selection_queue
        job = queue.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job.public_dict()

    return api


app = create_app()
