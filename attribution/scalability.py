"""Compare PAN20 attribution accuracy and CPU retraining cost as the collection grows."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np
from threadpoolctl import threadpool_limits

from .benchmark import metrics
from .core import Library, Ranker, fingerprint, save_arrays, unit
from .jobs import Jobs, remaining
from .pan20 import select_authors

PAN20_PROTOCOLS = {"uniform": ("uniform",), "unequal": ("mixed_1_5",),
                   "both": ("uniform", "mixed_1_5")}
SCENARIOS = PAN20_PROTOCOLS["both"]


def reference_count(index, scenario):
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    return 3 if scenario == "uniform" else index % 5 + 1


def required_excerpts(authors, scenarios=SCENARIOS):
    for i, author in enumerate(authors):
        yield from author.references[:max(reference_count(i, s) for s in scenarios)]
        yield from author.tests


def encode_excerpts(authors, cache_path, scenarios=SCENARIOS, *, encoder=None, progress=None):
    """Cache one normalized vector and the first extraction duration per excerpt."""
    import torch
    from .encoder import Encoder

    version = (Encoder.version if encoder is None else encoder.version) + ":matmul-high"
    vectors = {}
    seconds = {}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            if cache["version"].item() != version:
                raise ValueError(f"Incompatible encoder cache: {cache_path}")
            keys = cache["keys"].tolist()
            vectors = dict(zip(keys, cache["vectors"]))
            seconds = dict(zip(keys, cache["seconds"].tolist()))
    pending = {fingerprint(x.text): x.text for x in required_excerpts(authors, scenarios)}
    pending = {k: v for k, v in pending.items() if k not in vectors}
    if progress:
        progress(0, len(pending))
    else:
        print(f"Encoding {len(pending)} new excerpts", flush=True)
    if pending:
        if encoder is None:
            torch.set_float32_matmul_precision("high")
            encoder = Encoder()
        encoder.encode("Warm up CUDA before measuring the cost of extracting embeddings.")
        for i, (key, text) in enumerate(pending.items(), 1):
            start = perf_counter()
            vectors[key] = unit(encoder.encode(text))
            seconds[key] = perf_counter() - start
            if progress:
                progress(i, len(pending))
            if i % 250 == 0 or i == len(pending):
                save_arrays(cache_path, version=version, keys=list(vectors),
                            vectors=np.stack(list(vectors.values())), seconds=list(seconds.values()))
                if not progress:
                    print(f"Encoded {i}/{len(pending)} on {torch.cuda.get_device_name()}", flush=True)
    return vectors, seconds


class CachedEncoder:
    """Use the same enrollment path as the service without touching its collection."""
    version = "pan20-benchmark"

    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, text):
        return self.vectors[fingerprint(text)]


def retrain(jobs):
    job = jobs.start()
    while job["status"] == "running":
        sleep(.01)
        job = jobs.get(job["id"])
    if job["status"] == "timed_out":
        raise TimeoutError
    if job["status"] != "completed":
        raise RuntimeError(f"PAN20 retraining failed: {job}")
    return dict(job_s=job["total_s"], **job["fit_by_method_s"])


def evaluate_scale(authors, vectors, seconds, scenario, fixed_authors, deadline=None):
    """Keep the first cohort's queries fixed while expanding the candidate pool."""
    groups = {a.name: [x.text for x in a.references[:reference_count(i, scenario)]]
              for i, a in enumerate(authors)}
    queries = [(a.name, fingerprint(x.text)) for a in authors for x in a.tests]
    with TemporaryDirectory() as folder:
        library = Library(CachedEncoder(vectors), folder)
        enrollment = library.add_many(groups)
        timings = retrain(Jobs(library, timeout=remaining(deadline) if deadline is not None else 3600))
        models = {"cosine": Ranker.cosine(library.profiles),
                  "logistic": library.classifier,
                  "logistic_balanced": library.balanced_classifier}

    common = dict(authors=len(authors), scenario=scenario, references=enrollment["added"],
                  tests=len(queries), extraction_s=sum(seconds[h] for h in library.works),
                  test_extraction_s=sum(seconds[h] for _, h in queries),
                  update_s=enrollment["update_s"])
    rows = []
    rankings = {}
    truth = [name for name, _ in queries]
    fixed_names = [a.name for a in authors[:fixed_authors]]
    with threadpool_limits(limits=1):
        for method, model in models.items():
            if deadline is not None:
                remaining(deadline)
            ranked = [[p["author"] for p in model.predict(vectors[h])] for _, h in queries]
            rankings[method] = ranked
            scores = metrics(truth, ranked, list(groups))
            fixed = metrics(truth, ranked, fixed_names)
            fit_s = 0. if method == "cosine" else timings[method]
            job_s = 0. if method == "cosine" else timings["job_s"]
            rows.append(dict(**common, method=method, fit_s=fit_s, job_s=job_s,
                             all_macro_f1=scores["macro_f1"], all_top1=scores["top1"],
                             all_top3=scores["top3"], fixed_authors=len(fixed_names),
                             fixed_top1=fixed["top1"]))
    return rows, dict(authors=len(authors), scenario=scenario, timings=timings, rankings=rankings)


def manifest(authors):
    def source(excerpt):
        return dict(line=excerpt.line, pair_id=excerpt.pair_id, side=excerpt.side,
                    fandom=excerpt.fandom, sha256=fingerprint(excerpt.text))

    return [dict(author=a.name, references=[source(x) for x in a.references],
                 tests=[source(x) for x in a.tests]) for a in authors]


def run_scales(authors, vectors, seconds, sizes, scenarios, seed, progress, deadline=None):
    rows, runs = [], []
    for size in sizes:
        for scenario in scenarios:
            if deadline is not None:
                remaining(deadline)
            summary, details = evaluate_scale(authors[:size], vectors, seconds, scenario,
                                              sizes[0], deadline)
            rows.extend(dict(seed=seed, **row) for row in summary)
            runs.append(details)
            progress(size, scenario)
    return rows, runs


def write_csv(rows, path):
    """Average comparable rows only when the request contains multiple seeds."""
    averages = []
    if len({r["seed"] for r in rows}) > 1:
        keys = ("authors", "scenario", "references", "tests", "method", "fixed_authors")
        groups = {}
        for row in rows:
            groups.setdefault(tuple(row[k] for k in keys), []).append(row)
        for group in groups.values():
            average = dict(group[0], seed="mean")
            for key in average:
                if key != "seed" and key not in keys:
                    average[key] = mean(row[key] for row in group)
            averages.append(average)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows + averages:
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/pan_paragraph"))
    parser.add_argument("--output", type=Path, default=Path("output/pan20"))
    parser.add_argument("--sizes", nargs="+", type=int, required=True)
    parser.add_argument("--protocol", choices=PAN20_PROTOCOLS, required=True)
    parser.add_argument("--seed", type=int, help="Omit for one random sample")
    args = parser.parse_args()
    if any(n < 5 or n % 5 for n in args.sizes) or len(set(args.sizes)) != len(args.sizes):
        parser.error("Use distinct positive multiples of five for sizes")
    print("Indexing local PAN20 pairs and selecting disjoint excerpts...", flush=True)
    authors = select_authors(args.data, max(args.sizes), args.seed)
    sizes = [n for n in sorted(set(args.sizes)) if n <= len(authors)]
    if not sizes:
        parser.error(f"Only {len(authors)} eligible authors. No requested size is feasible.")
    if len(authors) < max(args.sizes):
        print(f"Only {len(authors)} eligible authors. Running sizes {sizes}.")
    authors = authors[:max(sizes)]
    print(f"Selected {len(authors)} authors", flush=True)
    scenarios = PAN20_PROTOCOLS[args.protocol]
    vectors, seconds = encode_excerpts(authors, args.output / "embeddings.npz", scenarios)
    rows, runs = run_scales(authors, vectors, seconds, sizes, scenarios, args.seed,
                            lambda n, s: print(f"Evaluated {n} authors, {s}", flush=True))
    for row in rows:
        print(f"{row['authors']:5} {row['scenario']:10} {row['method']:18} "
              f"top1={row['all_top1']:.2%} top3={row['all_top3']:.2%} "
              f"fit={row['fit_s']:.4f}s job={row['job_s']:.4f}s")
    now = datetime.now(timezone.utc).astimezone()
    stem = f"{now:%Y-%m-%d_%H-%M-%S%z}-pan20-scalability"
    import sklearn
    import torch
    from .encoder import Encoder
    report = dict(generated_at=now.isoformat(), seed=args.seed, protocol=args.protocol,
                  encoder=Encoder.version,
                  torch=torch.__version__, sklearn=sklearn.__version__, numpy=np.__version__,
                  matmul_precision="high", gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                  requested_sizes=args.sizes, manifest=manifest(authors), runs=runs)
    with (args.output / f"{stem}.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream)
    path = args.output / f"{stem}.csv"
    write_csv(rows, path)
    print(path)


if __name__ == "__main__":
    main()
