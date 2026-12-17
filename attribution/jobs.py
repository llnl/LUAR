"""One cancellable training process per local API instance."""
import io
import logging
import subprocess
import sys
import uuid
from threading import Lock, Thread
from time import perf_counter

import numpy as np

from .core import Conflict, Ranker


class Jobs:
    def __init__(self, library, timeout=3600):
        self.library = library
        self.timeout = min(3600, timeout)
        self.lock = Lock()
        self.statuses = {}

    def get(self, job_id):
        with self.lock:
            return self.statuses[job_id].copy()

    def start(self):
        with self.library.lock, self.lock:
            if len(self.library.profiles) < 2:
                raise Conflict("Training requires at least two authors")
            if any(job["status"] == "running" for job in self.statuses.values()):
                raise Conflict("A training job is already running")
            job_id = uuid.uuid4().hex
            # Library.add replaces the dictionary, leaving this snapshot unchanged.
            works = self.library.works
            self.statuses[job_id] = dict(id=job_id, status="running", works=len(works),
                                         extraction_s=0.0)
            Thread(target=self._run, args=(job_id, self.library.revision, works, perf_counter()),
                   daemon=True).start()
            return self.statuses[job_id].copy()

    def _run(self, job_id, revision, works, start):
        try:
            authors, vectors = zip(*works.values())
            snapshot = io.BytesIO()
            np.savez(snapshot, authors=authors, vectors=vectors)
            # subprocess.run kills and waits for the child on TimeoutExpired.
            result = subprocess.run(
                [sys.executable, "-m", "attribution.train"], input=snapshot.getvalue(),
                capture_output=True, check=True, timeout=self.timeout - (perf_counter()-start)
            )
            with np.load(io.BytesIO(result.stdout), allow_pickle=False) as data:
                names = data["names"]
                model = Ranker(names, data["weights"], data["bias"])
                balanced = Ranker(names, data["balanced_weights"], data["balanced_bias"])
                durations = dict(logistic=data["logistic_s"].item(),
                                 logistic_balanced=data["logistic_balanced_s"].item())
            remaining = self.timeout - (perf_counter() - start)
            if remaining <= 0 or not self.library.lock.acquire(timeout=remaining):
                outcome = dict(status="timed_out")
            else:
                try:
                    self.library.publish(revision, model, balanced)
                    outcome = dict(status="completed", fit_s=sum(durations.values()),
                                   fit_by_method_s=durations)
                finally:
                    self.library.lock.release()
        except subprocess.TimeoutExpired:
            outcome = dict(status="timed_out")
        except Conflict as exc:
            outcome = dict(status="stale", error=str(exc))
        except Exception as exc:
            logging.exception("Training failed: %s", getattr(exc, "stderr", ""))
            outcome = dict(status="failed", error=str(exc))
        with self.lock:
            self.statuses[job_id].update(outcome, total_s=perf_counter()-start)
