import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from attribution.core import METHODS, fingerprint
from attribution.pan20 import Author, Excerpt
from attribution.scalability import (encode_excerpts, evaluate_scale, main, manifest,
                                     reference_count, required_excerpts, retrain)


def sample(size):
    authors = []
    for i in range(size):
        refs = [Excerpt(i * 7 + j + 1, str(i), 0, "A", f"{i} reference {j}") for j in range(5)]
        tests = [Excerpt(i * 7 + j + 6, str(i), 1, "B", f"{i} query {j}") for j in range(2)]
        authors.append(Author(str(i), refs, tests))
    return authors


def cache(authors):
    vectors = {fingerprint(x.text): np.eye(len(authors), dtype=np.float32)[i]
               for i, a in enumerate(authors) for x in a.references + a.tests}
    return vectors, {key: .25 for key in vectors}


class ScalabilityTest(unittest.TestCase):
    def test_equal_budgets_nested_queries_and_manifest(self):
        authors = sample(10)
        for scenario in ("uniform", "mixed_1_5"):
            counts = [reference_count(i, scenario) for i in range(10)]
            self.assertEqual(sum(counts), 30)
            self.assertEqual(counts[:5], counts[5:])
        self.assertEqual([reference_count(i, "mixed_1_5") for i in range(5)], [1, 2, 3, 4, 5])
        needed = list(required_excerpts(authors))
        self.assertEqual(len(needed), 56)
        self.assertEqual(needed[:28], list(required_excerpts(authors[:5])))
        self.assertNotIn("reference 0", json.dumps(manifest(authors)))
        self.assertEqual(manifest(authors)[0]["tests"][0]["sha256"], fingerprint("0 query 0"))

    def test_reuse_vectors_without_loading_the_model(self):
        authors = sample(5)
        with tempfile.TemporaryDirectory() as folder, \
                patch("attribution.encoder.Encoder") as encoder, \
                patch("torch.cuda.get_device_name", return_value="test"), \
                patch("torch.set_float32_matmul_precision"):
            path = Path(folder) / "cache.npz"
            encoder.version = "test"
            encoder.return_value.encode.return_value = [0, 4]
            first, times = encode_excerpts(authors, path)
            self.assertEqual(encoder.return_value.encode.call_count, 29)  # includes warm-up
            second, repeated = encode_excerpts(authors, path)
            encoder.assert_called_once()
            self.assertEqual(times, repeated)
            self.assertEqual(set(first), set(second))
            for vector in second.values():
                np.testing.assert_array_equal(vector, [0, 1])
            encoder.version = "different"
            with self.assertRaises(ValueError):
                encode_excerpts(authors, path)

    def test_one_shared_job_and_zero_cosine_fit(self):
        authors = sample(5)
        vectors, seconds = cache(authors)
        with patch("attribution.scalability.retrain", wraps=retrain) as training:
            rows, run = evaluate_scale(authors, vectors, seconds, "uniform", 2)
        training.assert_called_once()
        times = run["timings"]
        self.assertEqual([r["fit_s"] for r in rows], [0., times["logistic"], times["logistic_balanced"]])
        self.assertEqual([r["job_s"] for r in rows], [0., times["job_s"], times["job_s"]])
        self.assertEqual(run["rankings"]["logistic"], run["rankings"]["logistic_balanced"])
        for row in rows:
            self.assertEqual(row["all_top1"], 1.)
            self.assertEqual(row["fixed_authors"], 2)
            self.assertEqual(row["fixed_top1"], 1.)
            self.assertEqual(row["extraction_s"], 15 * .25)
            self.assertEqual(row["test_extraction_s"], 10 * .25)

    def test_cli_skips_unavailable_size_and_writes_paired_results(self):
        authors = sample(5)
        with tempfile.TemporaryDirectory() as folder, \
                patch("attribution.scalability.select_authors", return_value=authors), \
                patch("attribution.scalability.encode_excerpts", return_value=cache(authors)), \
                patch("sys.argv", ["scalability", "--protocol", "both", "--sizes", "5", "10",
                                   "--output", folder]):
            main()
            path, = Path(folder).glob("*.csv")
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            self.assertNotIn("repeats", rows[0])
            self.assertEqual({row["seed"] for row in rows}, {""})
            self.assertEqual({row["authors"] for row in rows}, {"5"})
            self.assertEqual({row["method"] for row in rows}, set(METHODS))
            report = json.loads(path.with_suffix(".json").read_bytes())
            self.assertEqual(len(report["manifest"]), 5)
            self.assertEqual(len(report["runs"]), 2)
            for run in report["runs"]:
                self.assertEqual(set(run["timings"]), {"job_s", "logistic", "logistic_balanced"})
                for ranking in run["rankings"].values():
                    self.assertEqual(len(ranking), 10)
                    self.assertTrue(all(len(r) == 3 for r in ranking))
