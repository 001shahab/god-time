"""A tiny in-process job runner for simulations that take more than a moment.

A job is a function that receives its parameters and a progress callback. Jobs run
in a small thread pool. Finished jobs stay in memory for ten minutes, then expire.
Results are also cached by their parameters, so asking for the same simulation
twice returns at once.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

ProgressFn = Callable[[float], None]
JobFn = Callable[[dict[str, Any], ProgressFn], Any]

JOB_TTL_SECONDS = 600
MAX_ACTIVE_JOBS = 8
MAX_CACHED_RESULTS = 24


class JobQueueFull(Exception):
    """Raised when too many jobs are waiting or running."""


class JobRunner:
    """Run jobs in background threads and keep their state in a dictionary."""

    def __init__(self, max_workers: int = 2, ttl: float = JOB_TTL_SECONDS) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers,
                                        thread_name_prefix="job")
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()
        self._ttl = ttl

    def _expire(self) -> None:
        """Drop finished jobs older than the time to live. Call with the lock held."""
        now = time.monotonic()
        old = [job_id for job_id, job in self._jobs.items()
               if job["finished_at"] is not None and now - job["finished_at"] > self._ttl]
        for job_id in old:
            del self._jobs[job_id]

    def submit(self, module: str, params: dict[str, Any], fn: JobFn) -> str:
        """Queue a job and return its identifier."""
        key = module + ":" + json.dumps(params, sort_keys=True)
        job_id = uuid.uuid4().hex
        job: dict[str, Any] = {"module": module, "status": "queued", "progress": 0.0,
                               "result": None, "error": None, "finished_at": None}
        with self._lock:
            self._expire()
            if key in self._cache:
                self._cache.move_to_end(key)
                job.update(status="done", progress=1.0, result=self._cache[key],
                           finished_at=time.monotonic())
                self._jobs[job_id] = job
                return job_id
            active = sum(1 for j in self._jobs.values()
                         if j["status"] in ("queued", "running"))
            if active >= MAX_ACTIVE_JOBS:
                raise JobQueueFull("Too many simulations are running. Try again shortly.")
            self._jobs[job_id] = job

        def set_progress(fraction: float) -> None:
            job["progress"] = max(0.0, min(1.0, float(fraction)))

        def work() -> None:
            job["status"] = "running"
            try:
                result = fn(params, set_progress)
                with self._lock:
                    self._cache[key] = result
                    while len(self._cache) > MAX_CACHED_RESULTS:
                        self._cache.popitem(last=False)
                job.update(result=result, progress=1.0, status="done")
            except Exception as error:  # report any failure to the client
                job.update(error=str(error) or error.__class__.__name__, status="error")
            finally:
                job["finished_at"] = time.monotonic()

        self._pool.submit(work)
        return job_id

    def get(self, job_id: str) -> dict[str, Any] | None:
        """Return the public state of a job, or None if it is unknown or expired."""
        with self._lock:
            self._expire()
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return {"status": job["status"], "progress": round(job["progress"], 4),
                    "result": job["result"], "error": job["error"]}


runner = JobRunner()
