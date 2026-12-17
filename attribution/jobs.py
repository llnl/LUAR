"""One active background job per API instance, with a shared status endpoint."""
import io
import logging
import subprocess
import sys
import uuid
from functools import partial
from threading import Lock, Thread
from time import perf_counter

import numpy as np

from .core import Conflict, Ranker


def remaining(deadline):
    seconds = deadline - perf_counter()
    if seconds <= 0:
        raise TimeoutError
    return seconds


class Jobs:
    def __init__(self, library, timeout=3600):
        self.library = library
        self.timeout = min(3600, timeout)
        self.lock = Lock()
        self.statuses = {}
        self.active = None

    def get(self, job_id):
        with self.lock:
            return self.statuses[job_id].copy()

    def progress(self, job_id, **fields):
        with self.lock:
            self.statuses[job_id].update(fields)

    def submit(self, kind, operation, **fields):
        with self.lock:
            if self.active:
                raise Conflict("Another job is already running")
            job_id = uuid.uuid4().hex
            self.active = job_id
            self.statuses[job_id] = dict(id=job_id, kind=kind, status="running", **fields)
            Thread(target=self._run, args=(job_id, operation, perf_counter()), daemon=True).start()
            return self.statuses[job_id].copy()

    def _run(self, job_id, operation, start):
        try:
            result = operation(job_id, start + self.timeout)
            outcome = dict(status="completed", **result)
        except (TimeoutError, subprocess.TimeoutExpired):
            outcome = dict(status="timed_out")
        except Conflict as exc:
            state = "stale" if self.statuses[job_id]["kind"] == "train" else "failed"
            outcome = dict(status=state, error=str(exc))
        except Exception as exc:
            logging.exception("Job failed: %s", getattr(exc, "stderr", ""))
            outcome = dict(status="failed", error=str(exc))
        with self.lock:
            self.statuses[job_id].update(outcome, total_s=perf_counter()-start)
            self.active = None

    def start(self):
        # A bulk import may be holding the collection lock while encoding.
        with self.lock:
            if self.active:
                raise Conflict("Another job is already running")
        with self.library.lock:
            if len(self.library.profiles) < 2:
                raise Conflict("Training requires at least two authors")
            # Library.add replaces the dictionary, leaving this snapshot unchanged.
            works = self.library.works
            train = partial(self._train, self.library.revision, works)
            return self.submit("train", train, works=len(works), extraction_s=0.0)

    def _train(self, revision, works, job_id, deadline):
        authors, vectors = zip(*works.values())
        snapshot = io.BytesIO()
        np.savez(snapshot, authors=authors, vectors=vectors)
        # subprocess.run kills and waits for the child on TimeoutExpired.
        result = subprocess.run(
            [sys.executable, "-m", "attribution.train"], input=snapshot.getvalue(),
            capture_output=True, check=True, timeout=remaining(deadline)
        )
        with np.load(io.BytesIO(result.stdout), allow_pickle=False) as data:
            names = data["names"]
            model = Ranker(names, data["weights"], data["bias"])
            balanced = Ranker(names, data["balanced_weights"], data["balanced_bias"])
            durations = dict(logistic=data["logistic_s"].item(),
                             logistic_balanced=data["logistic_balanced_s"].item())
        if not self.library.lock.acquire(timeout=remaining(deadline)):
            raise TimeoutError
        try:
            self.library.publish(revision, model, balanced)
        finally:
            self.library.lock.release()
        return dict(fit_s=sum(durations.values()), fit_by_method_s=durations)
