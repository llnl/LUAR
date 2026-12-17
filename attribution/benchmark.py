"""Reproduce the English PAN18 experiment with the same collection and jobs as the API."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from statistics import mean
from time import perf_counter, sleep

import numpy as np
from sklearn.metrics import f1_score

from .core import Library
from .jobs import Jobs
from .pan18 import load_problems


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


def evaluate(problem, k, cache, folder):
    library = Library(cache, folder)
    authors = sorted(problem.references)
    new = problem.newcomers
    for author in authors:
        if author not in new:
            library.add(author, problem.references[author][:k])

    extraction = update = 0.
    for author in new:
        texts = problem.references[author][:k]
        update += library.add(author, texts)["update_s"]
        extraction += sum(cache.seconds[t] for t in texts)

    jobs = Jobs(library)
    job = jobs.start()
    while job["status"] == "running":
        sleep(.01)
        job = jobs.get(job["id"])
    if job["status"] != "completed":
        raise RuntimeError(job)

    timings = dict(extraction_s=extraction, update_s=update, fit_s=job["fit_s"],
                   job_s=job["total_s"], cosine_add_s=extraction + update,
                   logistic_add_s=extraction + update + job["total_s"])
    result = dict(problem=problem.name, k=k, authors=len(authors), newcomers=len(new),
                  timings=timings)
    truth = [author for author, _ in problem.tests]
    for method in ("cosine", "logistic"):
        ranked = [[row["author"] for row in library.predict(text, method)]
                  for _, text in problem.tests]
        result[method] = dict(all=metrics(truth, ranked, authors), new=metrics(truth, ranked, new))
    return result


def summarize(results):
    """Equal weight per problem, regardless of the size of its candidate pool."""
    summary = []
    for k in (1, 3, 5):
        rows = [r for r in results if r["k"] == k]
        times = {key: mean(r["timings"][key] for r in rows) for key in rows[0]["timings"]}
        for method in ("cosine", "logistic"):
            row = dict(k=k, method=method, **times)
            for group in ("all", "new"):
                for metric in ("macro_f1", "top1", "top3"):
                    row[group+"_"+metric] = mean(r[method][group][metric] for r in rows)
            summary.append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/pan18.zip"))
    parser.add_argument("--output", type=Path, default=Path("output/pan18.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    problems = load_problems(args.archive, args.seed)
    import torch
    import sklearn
    from .encoder import Encoder

    encoder = Encoder()
    encoder.encode("Warm up CUDA before measuring the cost of adding an author.")
    cache = TimedCache(encoder)
    results = []
    for problem in problems:
        for k in (1, 3, 5):
            with tempfile.TemporaryDirectory() as folder:
                result = evaluate(problem, k, cache, folder)
            results.append(result)
            print(problem.name, k, "references per author", flush=True)
    summary = summarize(results)
    report = dict(seed=args.seed, archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                  encoder=cache.version, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  sklearn=sklearn.__version__, numpy=np.__version__, encodings=len(cache.vectors),
                  manifest=[p.manifest for p in problems], results=results, summary=summary)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("k method     F1    top1  top3  newF1 new1  new3  add(s)")
    for row in summary:
        scores = [row[g+"_"+m] for g in ("all", "new") for m in ("macro_f1", "top1", "top3")]
        print(row["k"], f"{row['method']:9}", *(f"{v:.3f}" for v in scores),
              f"{row[row['method']+'_add_s']:.3f}")
    print(args.output)


if __name__ == "__main__":
    main()
