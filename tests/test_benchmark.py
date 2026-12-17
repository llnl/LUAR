import csv
import json
import tempfile
import unittest
from pathlib import Path

from attribution.benchmark import PROTOCOLS, TimedCache, evaluate, metrics, reference_counts, summarize
from attribution.core import METHODS
from attribution.pan18 import Problem
from attribution.report import write_report


def example_problem(seed):
    authors = list("ABCDE")
    references = {a: [f"{a} {i}" for i in range(5)] for a in authors}
    tests = [(a, f"{a} test") for a in authors]
    return Problem("example", references, tests, ["D"],
                   {"seed": seed, "tests": {f"{a}.txt": a for a in authors}})


class BenchmarkTests(unittest.TestCase):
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
