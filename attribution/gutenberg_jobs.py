"""Gutenberg jobs share the CLI cache and the API's existing LUAR instance."""
from contextlib import contextmanager
from functools import partial

from . import gutenberg
from .benchmark_jobs import SharedEncoder, save_report
from .core import Conflict
from .jobs import remaining
from .report import write_summary


def _progress(jobs, job_id, deadline, **fields):
    remaining(deadline)
    jobs.progress(job_id, **fields)


@contextmanager
def _collection_lock(library, deadline):
    if not library.lock.acquire(timeout=remaining(deadline)):
        raise TimeoutError
    try:
        yield
    finally:
        library.lock.release()


def benchmark_gutenberg(jobs, folder, cache_path, protocol, seeds, report_dir, job_id, deadline):
    progress = partial(_progress, jobs, job_id, deadline)
    progress(stage="validating")
    report = gutenberg.run_experiment(
        folder, cache_path, protocol, seeds, deadline=deadline, progress=progress,
        encoder=SharedEncoder(jobs.library, deadline, high_precision=True))
    return save_report(write_summary, report["runs"], report_dir, "gutenberg", protocol,
                       job_id, deadline)


def import_gutenberg(jobs, folder, cache_path, seed, include_test, job_id, deadline):
    """Prepare vectors outside the collection lock, then publish all new works together."""
    library = jobs.library
    progress = partial(_progress, jobs, job_id, deadline)
    progress(stage="validating")
    books = gutenberg.load_books(folder)
    problem = gutenberg.split_books(books, seed)
    tests = problem.manifest["tests"]
    groups = problem.references
    if include_test:
        for author, text in problem.tests:
            groups[author].append(text)
    # Fail before a potentially long extraction. add_many rechecks concurrent uploads.
    pending = {}
    with _collection_lock(library, deadline):
        for key, book in books.items():
            if not include_test and key in tests:
                continue
            existing = library.works.get(book.work_key)
            if existing is None:
                pending[key] = book
            elif existing[0] != book.author:
                raise Conflict(f"Gutenberg #{key} belongs to another author in this collection")

    encoder = SharedEncoder(library, deadline, high_precision=True)
    cache, stats = gutenberg.encode_books(pending, cache_path, encoder=encoder, progress=progress)
    progress(stage="enrolling", cache=stats)
    with _collection_lock(library, deadline):
        before = len(library.profiles)
        result = library.add_many(groups, encode=cache.encode,
                                  progress=lambda done, total: remaining(deadline))
        result["extraction_s"] = stats["extraction_s"]
        available = {k: a for k, a in tests.items() if books[k].work_key not in library.works}
        return dict(**result, stage="completed", authors_added=len(library.profiles) - before,
                    total_authors=len(library.profiles), total_works=len(library.works),
                    references=len(books) - len(tests), available_tests=available)
