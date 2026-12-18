"""Shared work-level evaluation and the English PAN18 benchmark CLI."""
import argparse
import hashlib
import json
import tempfile
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter, sleep

import numpy as np
from sklearn.metrics import f1_score

from .core import METHODS, Library
from .jobs import Jobs, remaining
from .pan18 import load_problems

PROTOCOLS = {
    "uniform": (1, 3, 5),
    "unequal": (3, "extra_4", "mixed_1_5", "new_1_old_5"),
}
# Both protocols use the same three-reference control on the same sample.
PROTOCOLS["both"] = tuple(dict.fromkeys(PROTOCOLS["uniform"] + PROTOCOLS["unequal"]))


class TimedCache:
    """Charge each scenario the first measured extraction cost of its new works."""
    def __init__(self, encoder):
        self.encoder = encoder
        self.version = encoder.version
        self.vectors = {}
        self.seconds = {}

    def encode(self, text):
        if text not in self.vectors:
            start = perf_counter()
            self.vectors[text] = self.encoder.encode(text)
            self.seconds[text] = perf_counter() - start
        return self.vectors[text]


def metrics(expected, ranked, labels):
    # Filter by true author only. All candidates still compete for each prediction.
    rows = [(actual, top) for actual, top in zip(expected, ranked) if actual in labels]
    truth = [a for a, _ in rows]
    predictions = [top[0] for _, top in rows]
    return dict(n=len(rows), macro_f1=float(f1_score(truth, predictions, labels=labels,
                                                    average="macro", zero_division=0)),
                top1=mean(int(a == top[0]) for a, top in rows),
                top3=mean(int(a in top) for a, top in rows))


def reference_counts(problem, scenario):
    """Assign counts without consulting test labels, sharing one offset per problem."""
    authors = sorted(problem.references)
    if scenario in (1, 3, 5):
        return dict.fromkeys(authors, scenario)
    if scenario == "new_1_old_5":
        return {a: 1 if a in problem.newcomers else 5 for a in authors}
    # Seed 42 starts with candidate00001, matching the five-author Postman example.
    seed = problem.manifest["seed"]
    offset = problem.manifest["rotation_offset"] if seed is None else (seed - 42) % 5
    counts = {"extra_4": (4, 3, 3, 3, 3), "mixed_1_5": (1, 2, 3, 4, 5)}[scenario]
    return {a: counts[(i - offset) % 5] for i, a in enumerate(authors)}


def evaluate(problem, scenario, cache, folder, deadline=None):
    library = Library(cache, folder)
    authors = sorted(problem.references)
    new = problem.newcomers
    counts = reference_counts(problem, scenario)
    for author in authors:
        if author not in new:
            library.add(author, problem.references[author][:counts[author]])

    extraction = update = 0.
    for author in new:
        texts = problem.references[author][:counts[author]]
        update += library.add(author, texts)["update_s"]
        extraction += sum(cache.seconds[t] for t in texts)

    jobs = Jobs(library, timeout=remaining(deadline) if deadline is not None else 3600)
    job = jobs.start()
    while job["status"] == "running":
        sleep(.01)
        job = jobs.get(job["id"])
    if job["status"] == "timed_out":
        raise TimeoutError
    if job["status"] != "completed":
        raise RuntimeError(job)

    timings = dict(extraction_s=extraction, update_s=update,
                   fit_by_method_s=job["fit_by_method_s"], job_s=job["total_s"])
    result = dict(problem=problem.name, scenario=scenario, authors=len(authors),
                  newcomers=len(new), reference_counts=counts, timings=timings)
    truth = [author for author, _ in problem.tests]
    for method in METHODS:
        ranked = [[row["author"] for row in library.predict(text, method)]
                  for _, text in problem.tests]
        result[method] = dict(all=metrics(truth, ranked, authors), new=metrics(truth, ranked, new),
                              rankings=dict(zip(sorted(problem.manifest["tests"]), ranked)))
    return result


def summarize(results):
    """Equal weight per problem, regardless of the size of its candidate pool."""
    summary = []
    for scenario in dict.fromkeys(r["scenario"] for r in results):
        rows = [r for r in results if r["scenario"] == scenario]
        times = [r["timings"] for r in rows]
        for method in METHODS:
            row = dict(scenario=scenario, method=method,
                       extraction_s=mean(t["extraction_s"] for t in times),
                       update_s=mean(t["update_s"] for t in times),
                       fit_s=mean(t["fit_by_method_s"].get(method, 0.) for t in times),
                       job_s=0. if method == "cosine" else mean(t["job_s"] for t in times))
            # One job makes both classifiers available. Charge its wall time once per comparison.
            row["add_s"] = row["extraction_s"] + row["update_s"] + row["job_s"]
            for group in ("all", "new"):
                for metric in ("macro_f1", "top1", "top3"):
                    row[group+"_"+metric] = mean(r[method][group][metric] for r in rows)
            summary.append(row)
    return summary


def run_scenarios(problems, protocol, cache, progress, deadline=None):
    """Run each candidate pool in isolation for both CLI and API benchmarks."""
    results = []
    for problem in problems:
        for scenario in PROTOCOLS[protocol]:
            if deadline is not None:
                remaining(deadline)
            with tempfile.TemporaryDirectory() as folder:
                result = evaluate(problem, scenario, cache, folder, deadline)
            results.append(result)
            progress(problem.name, scenario)
    return results


def default_output(protocol, seed):
    if seed is not None:
        return Path(f"output/pan18-{protocol}-{seed}.json")
    local_time = datetime.now().astimezone()
    return Path(f"output/{local_time:%Y-%m-%d_%H-%M-%S.%f%z}-pan18-{protocol}.json")


def print_summary(summary):
    print("scenario    method            F1    top1  top3  newF1 new1  new3  add(s)")
    for row in summary:
        scores = [row[g+"_"+m] for g in ("all", "new") for m in ("macro_f1", "top1", "top3")]
        print(f"{str(row['scenario']):11} {row['method']:17}", *(f"{v:.3f}" for v in scores),
              f"{row['add_s']:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/pan18.zip"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--seed", type=int, help="Reproduce a specific draw instead of sampling afresh.")
    args = parser.parse_args()
    output = args.output or default_output(args.protocol, args.seed)
    problems = load_problems(args.archive, args.seed)
    import torch
    import sklearn
    from .encoder import Encoder

    encoder = Encoder()
    encoder.encode("Warm up CUDA before measuring the cost of adding an author.")
    cache = TimedCache(encoder)
    results = run_scenarios(problems, args.protocol, cache,
                            lambda name, scenario: print(name, scenario, flush=True))
    summary = summarize(results)
    report = dict(seed=args.seed, protocol=args.protocol,
                  archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                  encoder=cache.version, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  sklearn=sklearn.__version__, numpy=np.__version__, encodings=len(cache.vectors),
                  manifest=[p.manifest for p in problems], results=results, summary=summary)
    output.parent.mkdir(exist_ok=True, parents=True)
    mode = "x" if args.output is None and args.seed is None else "w"
    with output.open(mode, encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print_summary(summary)
    print(output)


if __name__ == "__main__":
    main()
