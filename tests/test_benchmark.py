import csv
import json
import tempfile
import unittest
from datetime import datetime
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from attribution.benchmark import (
    PROTOCOLS, TimedCache, default_output, evaluate, main, metrics, reference_counts, summarize,
)
from attribution.core import METHODS
from attribution.pan18 import Problem
from attribution.report import write_report, write_summary


def example_problem(seed):
    authors = list("ABCDE")
    references = {a: [f"{a} {i}" for i in range(5)] for a in authors}
    tests = [(a, f"{a} test") for a in authors]
    return Problem("example", references, tests, ["D"],
                   {"seed": seed, "tests": {f"{a}.txt": a for a in authors}})


class BenchmarkTests(unittest.TestCase):
    def test_cli_requires_protocol_and_names_unseeded_reports_by_local_time(self):
        with patch("sys.argv", ["benchmark"]), patch("sys.stderr", new_callable=StringIO) as stderr:
            with self.assertRaises(SystemExit) as exc:
                main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("--protocol", stderr.getvalue())
        self.assertEqual(default_output("uniform", 0), Path("output/pan18-uniform-0.json"))
        with patch("attribution.benchmark.datetime") as clock:
            clock.now.return_value.astimezone.return_value = datetime.fromisoformat(
                "2026-12-17T17:01:02.345678+02:00")
            self.assertEqual(default_output("unequal", None),
                             Path("output/2026-12-17_17-01-02.345678+0200-pan18-unequal.json"))

    def test_rotation_reuses_manifest_offset_in_both_scenarios(self):
        problem = example_problem(None)
        problem.manifest["rotation_offset"] = 3
        for p in (problem, example_problem(0)):
            self.assertEqual(reference_counts(p, "extra_4"), dict(A=3, B=3, C=3, D=4, E=3))
            self.assertEqual(reference_counts(p, "mixed_1_5"), dict(A=3, B=4, C=5, D=1, E=2))

    def test_unseeded_summary_has_blank_seed_and_cannot_be_aggregated(self):
        rows = [dict(scenario=s, method=m, all_top1=.5)
                for s in PROTOCOLS["uniform"] for m in METHODS]
        report = dict(protocol="uniform", seed=None, encoder="stub", archive_sha256="hash",
                      summary=rows)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "summary.csv"
            write_summary([report], output)
            with output.open() as stream:
                actual = list(csv.DictReader(stream))
            self.assertEqual([row["seed"] for row in actual], [""] * 9 + ["mean"] * 9)
            for seed in (None, 0, 42):
                with self.assertRaisesRegex(ValueError, "unseeded"):
                    write_summary([report, dict(report, seed=seed)], output)

    def test_reference_counts_rotate_and_keep_the_same_test_set(self):
        extra, mixed = [], []
        for seed in range(42, 47):
            problem = example_problem(seed)
            extra.append(reference_counts(problem, "extra_4"))
            mixed.append(reference_counts(problem, "mixed_1_5"))
            self.assertEqual(sum(mixed[-1].values()), 15)
            self.assertEqual(reference_counts(problem, "new_1_old_5"),
                             dict(A=5, B=5, C=5, D=1, E=5))
            for k in (1, 3, 5):
                self.assertEqual(set(reference_counts(problem, k).values()), {k})
        self.assertEqual(extra[0], dict(A=4, B=3, C=3, D=3, E=3))
        for a in "ABCDE":
            self.assertEqual(sorted(row[a] for row in extra), [3, 3, 3, 3, 4])
            self.assertEqual(sorted(row[a] for row in mixed), [1, 2, 3, 4, 5])

    def test_paired_evaluation_reuses_embeddings_and_records_individual_fit_times(self):
        class Encoder:
            version = "fake"

            def encode(self, text):
                return [int(a == text[0]) for a in "ABCDE"]

        problem = example_problem(42)
        cache = TimedCache(Encoder())
        with tempfile.TemporaryDirectory() as folder:
            result = evaluate(problem, "extra_4", cache, folder)
        self.assertEqual(len(cache.vectors), 16 + 5)
        self.assertNotIn("B 3", cache.vectors)
        for method in METHODS:
            self.assertEqual(set(result[method]["rankings"]), set(problem.manifest["tests"]))
            self.assertEqual(result[method]["all"]["n"], 5)
            self.assertEqual(result[method]["new"]["n"], 1)
        for row in summarize([result]):
            timings = result["timings"]
            self.assertEqual(row["fit_s"], timings["fit_by_method_s"].get(row["method"], 0))
            self.assertEqual(row["job_s"], 0 if row["method"] == "cosine" else timings["job_s"])
            self.assertAlmostEqual(row["add_s"], row["extraction_s"] + row["update_s"] + row["job_s"])

    def test_aggregate_requires_paired_rows_per_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "summary.csv"
            inputs = []
            for seed in (42, 43):
                rows = [dict(scenario=s, method=m, all_top1=float(seed-42))
                        for s in PROTOCOLS["unequal"] for m in METHODS]
                report = dict(protocol="unequal", seed=seed, encoder="stub", archive_sha256="hash",
                              summary=rows)
                path = Path(folder) / f"{seed}.json"
                path.write_text(json.dumps(report))
                inputs.append(path)
            write_report(inputs, output)
            with output.open() as stream:
                means = [row for row in csv.DictReader(stream) if row["seed"] == "mean"]
            self.assertEqual(len(means), 12)
            self.assertTrue(all(float(row["all_top1"]) == .5 for row in means))
            rows[-1] = rows[0]
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Missing or repeated"):
                write_report(inputs, output)

    def test_newcomers_compete_against_old_authors(self):
        result = metrics(["old", "new", "new"], [["old"], ["old", "new"], ["new"]], ["new"])
        self.assertEqual(result["n"], 2)
        self.assertAlmostEqual(result["macro_f1"], 2/3)
        self.assertEqual(result["top1"], 0.5)
        self.assertEqual(result["top3"], 1.0)

    def test_encode_once_per_work(self):
        class Stub:
            version = "fake"
            calls = 0

            def encode(self, text):
                self.calls += 1
                return [self.calls]

        cache = TimedCache(Stub())
        self.assertEqual(cache.encode("one"), [1])
        self.assertEqual(cache.encode("two"), [2])
        self.assertEqual(cache.encode("one"), [1])
        self.assertEqual(cache.encoder.calls, 2)
