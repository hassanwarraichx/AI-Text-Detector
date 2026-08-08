"""In-memory job store for the async ``/detect`` flow.

IMPORTANT LIMITATION (explicit, accepted): this store lives in process memory.
It does NOT survive a server restart and does NOT work across multiple
processes or worker replicas. That is a deliberate choice for now — the target
deployment is a single uvicorn worker — and is not an oversight. A production
deployment would back this with Redis/DB storage; the ``JobStore`` interface
(create/update/fetch) is intentionally small so that swap stays isolated to
this module.
"""

import threading
import uuid
from typing import Any

# Valid job statuses, in order of progression.
JOB_STATUS_PENDING = "pending"
JOB_STATUS_RUNNING = "running"
JOB_STATUS_COMPLETED = "completed"
JOB_STATUS_FAILED = "failed"
VALID_JOB_STATUSES = frozenset(
    {JOB_STATUS_PENDING, JOB_STATUS_RUNNING, JOB_STATUS_COMPLETED, JOB_STATUS_FAILED}
)


class JobStore:
    """Thread-safe in-memory job store keyed by UUID string.

    A job entry is a plain dict with keys ``status``, ``result`` (the
    ``DetectResponse`` model once done, else None) and ``error`` (message on
    failure, else None).
    """

    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create(self) -> str:
        """Create a job in ``pending`` state and return its UUID."""
        job_id = str(uuid.uuid4())
        with self._lock:
            self._jobs[job_id] = {
                "status": JOB_STATUS_PENDING,
                "result": None,
                "error": None,
            }
        return job_id

    def update(
        self,
        job_id: str,
        *,
        status: str | None = None,
        result: Any = None,
        error: str | None = None,
    ) -> None:
        """Transition a job; only the provided fields are overwritten."""
        if status is not None and status not in VALID_JOB_STATUSES:
            raise ValueError(f"invalid job status: {status!r}")
        with self._lock:
            job = self._jobs[job_id]
            if status is not None:
                job["status"] = status
            if result is not None:
                job["result"] = result
            if error is not None:
                job["error"] = error

    def fetch(self, job_id: str) -> dict[str, Any] | None:
        """Return a copy of the job entry, or None if the job doesn't exist."""
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None


job_store = JobStore()
