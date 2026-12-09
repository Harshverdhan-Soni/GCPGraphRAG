"""
research/jobs.py — minimal in-memory background job manager for the
long-running research endpoints (dataset prep, experiment runs, ablations).

Mirrors the style already used by corpus/worker.py (daemon threads + a
shared dict) rather than introducing a new task-queue dependency. Jobs are
process-local: if the server restarts, in-flight job records are lost, but
their JSON/CSV/Markdown artefacts already written to disk (see
research/runner.py) are not.
"""
import threading
import time
import uuid
import logging

logger = logging.getLogger(__name__)

_JOBS: dict = {}
_LOCK = threading.Lock()


def create_job(kind: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    with _LOCK:
        _JOBS[job_id] = {
            "id": job_id, "kind": kind, "status": "queued",
            "progress": 0, "total": 0, "message": "Queued",
            "result": None, "error": None,
            "created_at": time.time(), "updated_at": time.time(),
        }
    return job_id


def _update(job_id, **kwargs):
    with _LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update(kwargs)
            _JOBS[job_id]["updated_at"] = time.time()


def get_job(job_id: str):
    with _LOCK:
        return dict(_JOBS[job_id]) if job_id in _JOBS else None


def list_jobs():
    with _LOCK:
        return sorted(({**v} for v in _JOBS.values()), key=lambda j: j["created_at"], reverse=True)


def run_in_background(job_id: str, fn, *args, **kwargs) -> threading.Thread:
    def _target():
        _update(job_id, status="running", message="Started")
        try:
            def progress_cb(done, total, message=""):
                pct = int(done / max(total, 1) * 100) if total and total > 0 else 0
                _update(job_id, progress=pct, total=total or 0, message=message or f"{done}/{total}")

            result = fn(*args, progress_cb=progress_cb, **kwargs)
            _update(job_id, status="done", progress=100, message="Complete", result=result)
        except Exception as e:
            logger.exception(f"Job {job_id} failed")
            _update(job_id, status="error", error=str(e), message=f"Error: {e}")

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    return t
