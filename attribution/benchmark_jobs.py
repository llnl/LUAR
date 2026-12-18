"""Isolated API benchmarks share the live encoder and publish timestamped CSV reports."""
from datetime import datetime, timezone
from io import BytesIO
from os import link
from pathlib import Path
from tempfile import TemporaryDirectory

from .benchmark import TimedCache, run_scenarios, summarize
from .download import PAN18_HASH
from .jobs import remaining
from .pan18 import load_problems
from .pan20 import build_index, select_authors
from .report import write_summary
from .scalability import PAN20_PROTOCOLS, encode_excerpts, run_scales, write_csv


class SharedEncoder:
    """Serialize access to the API's GPU without locking it for the entire benchmark."""
    def __init__(self, library, deadline, *, high_precision=False):
        self.high_precision = high_precision
        self.library = library
        self.version = library.encoder.version
        self.deadline = deadline

    def encode(self, text):
        if not self.library.lock.acquire(timeout=remaining(self.deadline)):
            raise TimeoutError
        try:
            if not self.high_precision:
                return self.library.encoder.encode(text)
            # Match the PAN20 and Gutenberg CLI caches while preserving live prediction settings.
            import torch
            previous = torch.get_float32_matmul_precision()
            try:
                torch.set_float32_matmul_precision("high")
                return self.library.encoder.encode(text)
            finally:
                torch.set_float32_matmul_precision(previous)
        finally:
            self.library.lock.release()


def publish_report(temporary, report_dir, dataset, protocol):
    """Publish a complete CSV using the server's local time and current UTC offset."""
    generated_at = datetime.now(timezone.utc).astimezone()
    path = report_dir / f"{generated_at:%Y-%m-%d_%H-%M-%S%z}-{dataset}-{protocol}.csv"
    try:
        # A hard link publishes the file atomically without replacing an earlier report.
        link(temporary, path)
    except FileExistsError:
        path = report_dir / f"{generated_at:%Y-%m-%d_%H-%M-%S.%f%z}-{dataset}-{protocol}.csv"
        link(temporary, path)
    return generated_at, path


def benchmark_pan18(jobs, archive, protocol, seeds, report_dir, job_id, deadline):
    encoder = SharedEncoder(jobs.library, deadline)
    encoder.encode("Warm up CUDA before measuring the cost of adding an author.")
    reports = []
    completed = 0

    def progress(problem, scenario):
        nonlocal completed
        completed += 1
        jobs.progress(job_id, completed_scenarios=completed, last_problem=problem,
                      last_scenario=scenario)

    for seed in seeds:
        remaining(deadline)
        jobs.progress(job_id, stage="evaluating", current_seed=seed)
        problems = load_problems(BytesIO(archive), seed)
        results = run_scenarios(problems, protocol, TimedCache(encoder), progress, deadline)
        reports.append(dict(seed=seed, protocol=protocol, encoder=encoder.version,
                            archive_sha256=PAN18_HASH, summary=summarize(results)))

    return save_report(write_summary, reports, report_dir, "pan18", protocol, job_id, deadline)


def benchmark_pan20(jobs, folder, cache_path, protocol, sizes, seeds, report_dir, job_id, deadline):
    encoder = SharedEncoder(jobs.library, deadline, high_precision=True)
    scenarios = PAN20_PROTOCOLS[protocol]
    sizes = sorted(sizes)
    jobs.progress(job_id, stage="indexing")
    index = build_index(folder, deadline)
    completed = 0
    rows = []

    def extraction(done, total):
        remaining(deadline)
        jobs.progress(job_id, stage="encoding", processed=done, pending_at_start=total)

    def evaluated(size, scenario):
        nonlocal completed
        completed += 1
        jobs.progress(job_id, completed_scenarios=completed, last_size=size, last_scenario=scenario)

    for seed in seeds:
        remaining(deadline)
        jobs.progress(job_id, stage="selecting", current_seed=seed)
        authors = select_authors(folder, sizes[-1], seed, index=index, deadline=deadline)
        if len(authors) < sizes[-1]:
            raise ValueError(f"Only {len(authors)} eligible PAN20 authors for size {sizes[-1]}")
        vectors, seconds = encode_excerpts(authors, cache_path, scenarios, encoder=encoder,
                                           progress=extraction)
        jobs.progress(job_id, stage="evaluating")
        summary, _ = run_scales(authors, vectors, seconds, sizes, scenarios, seed, evaluated, deadline)
        rows.extend(summary)
    return save_report(write_csv, rows, report_dir, "pan20", protocol, job_id, deadline)


def save_report(writer, results, report_dir, dataset, protocol, job_id, deadline):
    report_dir.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=report_dir) as folder:
        temporary = Path(folder) / "summary.csv"
        writer(results, temporary)
        remaining(deadline)
        generated_at, path = publish_report(temporary, report_dir, dataset, protocol)
    return dict(stage="completed", generated_at=generated_at.isoformat(), report_path=path.as_posix(),
                report_url=f"/jobs/{job_id}/report")
