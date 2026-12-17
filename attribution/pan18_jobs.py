"""PAN18 background operations for the local API."""
from collections import defaultdict
from datetime import datetime, timezone
from io import BytesIO
from os import link
from pathlib import Path
from tempfile import TemporaryDirectory

from .benchmark import TimedCache, run_scenarios, summarize
from .core import Conflict, fingerprint
from .download import PAN18_HASH
from .jobs import remaining
from .pan18 import load_catalog, load_problems
from .report import write_summary


def resolve_names(catalog, works):
    """Reuse manual labels only when all their texts identify one archive author."""
    existing = defaultdict(set)
    for digest, (author, _) in works.items():
        existing[author].add(digest)

    names = {}
    for key, texts in catalog.references.items():
        hashes = {fingerprint(text) for text in texts + catalog.unknowns[key]}
        matches = {works[h][0] for h in hashes if h in works}
        if len(matches) > 1:
            raise Conflict(f"Works for {key} are registered under multiple names")
        name = next(iter(matches), key)
        if (existing[name] - hashes or (name != key and key in existing)
                or name in names.values()):
            raise Conflict(f"Ambiguous PAN18 author mapping for {key}")
        names[key] = str(name)
    return names


def import_pan18(jobs, archive, language, split, include_unknown, job_id, deadline):
    catalog = load_catalog(BytesIO(archive), language, split)
    library = jobs.library

    def progress(done, total):
        remaining(deadline)
        jobs.progress(job_id, processed=done, pending_at_start=total)

    with library.lock:
        names = resolve_names(catalog, library.works)
        groups = {names[key]: texts + (catalog.unknowns[key] if include_unknown else [])
                  for key, texts in catalog.references.items()}
        before = len(library.profiles)
        result = library.add_many(groups, progress=progress)
        return dict(**result, authors_in_archive=len(groups),
                    authors_added=len(library.profiles) - before,
                    total_authors=len(library.profiles), total_works=len(library.works),
                    references=sum(map(len, catalog.references.values())),
                    unknowns=sum(map(len, catalog.unknowns.values())),
                    aliases={alias: names[key] for alias, key in catalog.aliases.items()})


class SharedEncoder:
    """Serialize access to the API's GPU without locking it for the entire benchmark."""
    def __init__(self, library, deadline):
        self.library = library
        self.version = library.encoder.version
        self.deadline = deadline

    def encode(self, text):
        if not self.library.lock.acquire(timeout=remaining(self.deadline)):
            raise TimeoutError
        try:
            return self.library.encoder.encode(text)
        finally:
            self.library.lock.release()


def publish_report(temporary, report_dir, protocol):
    """Publish a complete CSV using the server's local time and current UTC offset."""
    generated_at = datetime.now(timezone.utc).astimezone()
    path = report_dir / f"{generated_at:%Y-%m-%d_%H-%M-%S%z}-pan18-{protocol}.csv"
    try:
        # A hard link publishes the file atomically without replacing an earlier report.
        link(temporary, path)
    except FileExistsError:
        path = report_dir / f"{generated_at:%Y-%m-%d_%H-%M-%S.%f%z}-pan18-{protocol}.csv"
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
        jobs.progress(job_id, current_seed=seed)
        problems = load_problems(BytesIO(archive), seed)
        results = run_scenarios(problems, protocol, TimedCache(encoder), progress, deadline)
        reports.append(dict(seed=seed, protocol=protocol, encoder=encoder.version,
                            archive_sha256=PAN18_HASH, summary=summarize(results)))

    report_dir.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=report_dir) as folder:
        temporary = Path(folder) / "summary.csv"
        write_summary(reports, temporary)
        remaining(deadline)
        generated_at, path = publish_report(temporary, report_dir, protocol)
    return dict(generated_at=generated_at.isoformat(), report_path=path.as_posix(),
                report_url=f"/jobs/{job_id}/report")
