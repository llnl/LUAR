"""Benchmark the selected English Project Gutenberg works with the PAN18 protocols."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from .benchmark import PROTOCOLS, print_summary, run_scenarios, summarize
from .core import clean, fingerprint, save_arrays
from .pan18 import Problem
from .report import write_summary

SELECTION = Path(__file__).resolve().parents[1] / "datasets" / "gutenberg.csv"
DATA = Path("data/gutenberg")
OUTPUT = Path("output/gutenberg")


@dataclass(frozen=True)
class Book:
    author: str
    title: str
    sha256: str
    text: str

    @cached_property
    def work_key(self):
        """Use the live library's whitespace-insensitive identity for enrollment."""
        return fingerprint(self.text)


def load_books(folder=DATA, selection=SELECTION):
    """Match the prepared corpus to the selected IDs before any GPU work."""
    with selection.open(encoding="utf-8-sig", newline="") as stream:
        selected = {r["gutenberg_id"]: (r["author"], r["title"]) for r in csv.DictReader(stream)}
    books = {}
    seen = set()
    with (folder / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key, author, title = row["gutenberg_id"], row["author"], row["title"]
            if (key in books or selected.get(key) != (author, title) or row["language"] != "en"
                    or row["path"] != f"clean/{author}/{key}.txt"):
                raise ValueError(f"Invalid Gutenberg manifest entry for #{key}")
            data = (folder / row["path"]).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest != row["sha256"]:
                raise ValueError(f"Checksum mismatch for Gutenberg #{key}")
            book = Book(author, title, digest, clean(data.decode("utf-8")))
            if book.work_key in seen:
                raise ValueError(f"Duplicate text for Gutenberg #{key}")
            seen.add(book.work_key)
            books[key] = book
    if len(books) != 140 or books.keys() != selected.keys():
        raise ValueError("Expected the complete selection of 140 Gutenberg works")
    return books


def split_books(books, seed):
    """Choose whole works first. Share one ordered reference pool across all scenarios."""
    grouped = defaultdict(list)
    for key, book in books.items():
        grouped[book.author].append(key)
    authors = sorted(grouped)
    if len(authors) != 20 or any(len(group) != 7 for group in grouped.values()):
        raise ValueError("Expected seven works for each of 20 authors")
    # Seven rotations put each work in each position once. Five cohorts let
    # every author join as a newcomer once, independently of the book order.
    pool = authors.copy()
    if seed is None:
        rng = Random()
        rng.shuffle(pool)
        rotation = turn = 0
    else:
        block, rotation = divmod(seed - 42, 7)
        cohort, turn = divmod(seed - 42, 5)
        rng = Random(f"gutenberg/books/{block}")
        Random(f"gutenberg/new/{cohort}").shuffle(pool)
    newcomers = sorted(pool[4 * turn:4 * turn + 4])
    start = 2 * rotation % 7
    references = {}
    tests = {}
    for author in authors:
        ids = sorted(grouped[author])
        rng.shuffle(ids)
        ids = ids[start:] + ids[:start]
        references[author] = ids[:5]
        tests.update({key: author for key in ids[5:]})
    manifest = dict(seed=seed, newcomers=newcomers, references=references, tests=tests)
    if seed is None:
        manifest["rotation_offset"] = rng.randrange(5)
    return Problem("gutenberg",
                   {a: [books[k].text for k in keys] for a, keys in references.items()},
                   [(tests[k], books[k].text) for k in sorted(tests)], newcomers, manifest)


class BookCache:
    """Expose the same text-to-vector and timing interface as PAN18's TimedCache."""
    def __init__(self, books, version, vectors, times):
        self.version = version
        self.vectors = {b.text: vectors[b.sha256] for b in books.values()}
        self.seconds = {b.text: times[b.sha256] for b in books.values()}

    def encode(self, text):
        return self.vectors[text]


def check_vectors(values):
    if (values.ndim != 2 or values.shape[1] != 512 or not np.isfinite(values).all()
            or np.any(np.linalg.norm(values, axis=1) == 0)):
        raise ValueError("Expected finite nonzero 512-dimensional LUAR embeddings")


def encode_books(books, path, *, encoder=None, progress=None):
    """Cache by exact file content. Checkpoint each full novel so interrupted runs resume."""
    if encoder is None:
        from .encoder import Encoder
    version = (Encoder.version if encoder is None else encoder.version) + ":matmul-high"

    vectors, times = {}, {}
    if path.exists():
        with np.load(path, allow_pickle=False) as stored:
            if stored["version"].item() != version:
                raise ValueError(f"Incompatible encoder cache: {path}")
            keys = stored["keys"].tolist()
            values, elapsed = stored["vectors"], stored["seconds"]
            check_vectors(values)
            if (len(set(keys)) != len(keys) or len(values) != len(keys)
                    or elapsed.shape != (len(keys),) or not np.isfinite(elapsed).all()
                    or (elapsed < 0).any()):
                raise ValueError(f"Invalid cache entries: {path}")
            vectors = dict(zip(keys, values))
            times = dict(zip(keys, elapsed.tolist()))

    pending = [b for b in books.values() if b.sha256 not in vectors]
    if progress:
        progress(stage="encoding", processed=0, pending_at_start=len(pending))
    else:
        print(f"Cached {len(books)-len(pending)}/{len(books)} works. Encoding {len(pending)}.", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as context:
        if pending and encoder is None:
            import torch
            context.callback(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
            torch.set_float32_matmul_precision("high")
            encoder = Encoder()
            print("Encoding on", torch.cuda.get_device_name(), flush=True)
        if pending:
            encoder.encode("Warm up CUDA before measuring complete works.")
        for i, book in enumerate(pending, 1):
            start = perf_counter()
            vector = np.asarray(encoder.encode(book.text), dtype=np.float32)
            duration = perf_counter() - start
            check_vectors(vector[None])
            vectors[book.sha256] = vector
            times[book.sha256] = duration
            save_arrays(path, version=version, keys=list(vectors),
                        vectors=np.stack(list(vectors.values())), seconds=list(times.values()))
            if progress:
                progress(stage="encoding", processed=i, pending_at_start=len(pending))
            else:
                print(f"{i}/{len(pending)} {book.author} ({duration:.2f}s)", flush=True)
    cache = BookCache(books, version, vectors, times)
    stats = dict(encoded=len(pending), reused=len(books)-len(pending),
                 extraction_s=sum(times[b.sha256] for b in pending),
                 original_extraction_s=sum(cache.seconds.values()))
    return cache, stats


def run_experiment(folder, cache_path, protocol, seeds, *, encoder=None, progress=None, deadline=None):
    """Share book selection, cache, scenarios and per-seed results across CLI and API."""
    books = load_books(folder)
    problems = [split_books(books, seed) for seed in seeds]
    catalogue = {key: dict(author=b.author, title=b.title, sha256=b.sha256)
                 for key, b in books.items()}
    digest = hashlib.sha256(json.dumps(catalogue, sort_keys=True).encode()).hexdigest()
    cache, stats = encode_books(books, cache_path, encoder=encoder, progress=progress)
    runs = []
    completed = 0

    def evaluated(name, scenario):
        nonlocal completed
        completed += 1
        if progress:
            progress(completed_scenarios=completed, last_problem=name, last_scenario=scenario)
        else:
            print(f"{name} seed={seed} scenario={scenario}", flush=True)

    for problem in problems:
        seed = problem.manifest["seed"]
        if progress:
            progress(stage="evaluating", current_seed=seed, cache=stats)
        results = run_scenarios([problem], protocol, cache, evaluated, deadline)
        runs.append(dict(seed=seed, protocol=protocol, encoder=cache.version,
                         dataset_sha256=digest, manifest=problem.manifest,
                         results=results, summary=summarize(results)))

    return dict(dataset="gutenberg", dataset_sha256=digest, protocol=protocol, encoder=cache.version,
                cache=stats, books=catalogue, runs=runs)


def benchmark(folder, output, protocol, seeds):
    """Write the detailed CLI report and the same summary CSV as the API."""
    import sklearn
    import torch

    start = perf_counter()
    report = run_experiment(folder, output / "embeddings.npz", protocol, seeds)
    now = datetime.now().astimezone()
    stem = f"{now:%Y-%m-%d_%H-%M-%S.%f%z}-gutenberg-{protocol}"
    details = output / f"{stem}.json"
    summary = output / f"{stem}.csv"
    report.update(generated_at=now.isoformat(), elapsed_s=perf_counter()-start,
                  gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                  torch=torch.__version__, sklearn=sklearn.__version__, numpy=np.__version__)
    with details.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    averages = write_summary(report["runs"], summary)
    print_summary(averages)
    print(f"Elapsed: {report['elapsed_s']:.2f}s. New extractions: {report['cache']['extraction_s']:.2f}s.")
    print(summary, details, sep="\n")
    return summary, details


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--seeds", "--seed", type=int, nargs="+",
                        help="Use 42 43 44 45 46 47 48 for full coverage. Omit for one random split.")
    args = parser.parse_args(argv)
    if args.seeds and len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide distinct seeds.")
    if not (args.data / "manifest.csv").is_file():
        parser.error(f"Missing manifest in {args.data}. Run scripts/setup_gutenberg.py first.")
    return benchmark(args.data, args.output_dir, args.protocol, args.seeds or [None])


if __name__ == "__main__":
    main()
