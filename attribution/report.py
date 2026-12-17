"""Combine PAN18 JSON reports, weighting each seed equally."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def records(reports):
    for report in reports:
        for summary in report["summary"]:
            row = dict(seed=report["seed"], **summary)
            row["add_s"] = row.pop(row["method"] + "_add_s")
            row.pop("cosine_add_s", None)
            row.pop("logistic_add_s", None)
            if row["method"] == "cosine":
                row.update(fit_s=0., job_s=0.)
            yield row


def write_report(inputs, output):
    reports = sorted((json.loads(path.read_bytes()) for path in inputs), key=lambda r: r["seed"])
    if len({r["seed"] for r in reports}) != len(reports):
        raise ValueError("Duplicate seed")
    if len({(r["encoder"], r["archive_sha256"]) for r in reports}) != 1:
        raise ValueError("Incompatible checkpoints or datasets")
    rows = list(records(reports))
    averages = []
    for k in (1, 3, 5):
        for method in ("cosine", "logistic"):
            group = [r for r in rows if (r["k"], r["method"]) == (k, method)]
            if len(group) != len(reports):
                raise ValueError("Missing or repeated scenario")
            averages.append(dict(seed="mean", k=k, method=method, **{
                key: mean(r[key] for r in group)
                for key in group[0] if key not in {"seed", "k", "method"}
            }))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows + averages:
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output/summary.csv"))
    args = parser.parse_args()
    write_report(args.inputs, args.output)
