"""Summarize PAN18 and Gutenberg experiments, weighting each seed equally."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .benchmark import METHODS, PROTOCOLS


def records(reports):
    for report in reports:
        for summary in report["summary"]:
            row = dict(seed=report["seed"], **summary)
            if "scenario" in row:
                yield row
                continue
            # Original two-method reports used a separate time column for each method.
            row["add_s"] = row.pop(row["method"] + "_add_s")
            row.pop("cosine_add_s", None)
            row.pop("logistic_add_s", None)
            if row["method"] == "cosine":
                row.update(fit_s=0., job_s=0.)
            yield row


def write_report(inputs, output):
    reports = []
    for path in inputs:
        report = json.loads(path.read_bytes())
        if report.get("dataset") == "gutenberg":
            reports.extend(report["runs"])
        else:
            reports.append(report)
    write_summary(reports, output)


def write_summary(reports, output):
    if len(reports) > 1 and any(r["seed"] is None for r in reports):
        raise ValueError("An unseeded run must be reported separately")
    reports = sorted(reports, key=lambda r: r["seed"])
    if len({r["seed"] for r in reports}) != len(reports):
        raise ValueError("Duplicate seed")
    if len({(r["encoder"], r["dataset_sha256"] if "dataset_sha256" in r else r["archive_sha256"])
            for r in reports}) != 1:
        raise ValueError("Incompatible checkpoints or datasets")
    protocols = {r.get("protocol", "legacy") for r in reports}
    if len(protocols) != 1:
        raise ValueError("Cannot combine different benchmark protocols")
    protocol = protocols.pop()
    legacy = protocol == "legacy"
    key = "k" if legacy else "scenario"
    methods = ("cosine", "logistic") if legacy else METHODS
    scenarios = PROTOCOLS["uniform" if legacy else protocol]
    expected = [(s, m) for s in scenarios for m in methods]
    for report in reports:
        pairs = [(r[key], r["method"]) for r in report["summary"]]
        if len(pairs) != len(expected) or set(pairs) != set(expected):
            raise ValueError("Missing or repeated scenario")
    rows = list(records(reports))
    averages = []
    for scenario, method in expected:
        group = [r for r in rows if (r[key], r["method"]) == (scenario, method)]
        average = {"seed": "mean", key: scenario, "method": method}
        average.update({field: mean(r[field] for r in group)
                        for field in group[0] if field not in average})
        averages.append(average)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows + averages:
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()})
    return averages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output/summary.csv"))
    args = parser.parse_args()
    write_report(args.inputs, args.output)
