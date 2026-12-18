"""Exercise Gutenberg enrollment and isolated benchmarks without a model download."""
import csv
import tempfile
import time
import unittest
from io import StringIO
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from attribution.api import create_app
from attribution.core import METHODS, Library, fingerprint
from attribution.gutenberg import split_books

if __package__:
    from .test_gutenberg import StubEncoder, example_books
else:
    from test_gutenberg import StubEncoder, example_books


class GutenbergApiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.manifest = root / "manifest.csv"
        self.manifest.touch()
        self.books = example_books()
        loader = patch("attribution.gutenberg.load_books", return_value=self.books)
        self.loader = loader.start()
        self.addCleanup(loader.stop)
        self.library = Library(StubEncoder(), root / "live")
        self.reports = root / "reports"
        self.cache = root / "cache" / "embeddings.npz"
        self.client = TestClient(create_app(self.library, gutenberg_dir=root,
                                            gutenberg_cache=self.cache, report_dir=self.reports))
        self.addCleanup(self.client.close)

    def wait(self, response, expected="completed"):
        self.assertEqual(response.status_code, 202, response.text)
        job = response.json()
        deadline = time.monotonic() + 30
        while job["status"] == "running":
            self.assertLess(time.monotonic(), deadline, job)
            time.sleep(.02)
            job = self.client.get("/jobs/" + job["id"]).json()
        self.assertEqual(job["status"], expected, job)
        return job

    def test_import_default_repeat_and_opt_in_test_works(self):
        job = self.wait(self.client.post("/gutenberg/import"))
        self.assertEqual(job["kind"], "gutenberg_import")
        self.assertEqual((job["added"], job["skipped"], job["authors_added"]), (100, 0, 20))
        expected = split_books(self.books, 42).manifest
        self.assertEqual(job["available_tests"], expected["tests"])
        self.assertEqual(self.client.get("/authors").json()["authors"],
                         dict.fromkeys(expected["references"], 5))
        references = {fingerprint(book.text) for key, book in self.books.items()
                      if key not in expected["tests"]}
        self.assertEqual(set(self.library.works), references)
        self.assertEqual(self.client.get(f"/jobs/{job['id']}/report").status_code, 404)
        self.wait(self.client.post("/train"))
        key, author = next(iter(job["available_tests"].items()))
        for method in METHODS:
            query = {"text": self.books[key].text, "method": method}
            result = self.client.post("/predict", json=query).json()
            self.assertEqual(result["candidates"][0]["author"], author)
        revision = self.library.revision
        self.library.encoder.calls.clear()
        repeat = self.wait(self.client.post("/gutenberg/import", json={"seed": 42, "include_test": False}))
        self.assertEqual((repeat["added"], repeat["skipped"]), (0, 100))
        self.assertFalse(self.library.encoder.calls)
        self.assertEqual(self.library.revision, revision)
        self.assertTrue(self.client.get("/authors").json()["balanced_ready"])

        full = self.wait(self.client.post("/gutenberg/import", json={"include_test": True}))
        self.assertEqual((full["added"], full["total_works"], full["authors_added"]), (40, 140, 0))
        self.assertEqual(full["available_tests"], {})
        restarted = Library(StubEncoder(), self.library.folder)
        self.assertEqual((len(restarted.profiles), len(restarted.works)), (20, 140))
        self.assertIsNone(restarted.classifier)
        self.assertIsNone(restarted.balanced_classifier)

    def test_held_out_list_excludes_books_already_in_the_live_collection(self):
        expected = split_books(self.books, 17).manifest["tests"]
        key, author = expected.popitem()
        self.library.add(author, [self.books[key].text])
        job = self.wait(self.client.post("/gutenberg/import", json={"seed": 17}))
        self.assertEqual(job["available_tests"], expected)
        self.assertEqual(job["total_works"], 101)

    def test_conflicting_label_does_not_publish_a_partial_collection(self):
        problem = split_books(self.books, 42)
        self.library.add("Other", [next(iter(problem.references.values()))[0]])
        before = self.library.path.read_bytes()
        self.wait(self.client.post("/gutenberg/import"), "failed")
        self.assertEqual(self.library.path.read_bytes(), before)
        self.assertEqual(self.client.get("/authors").json()["authors"], {"Other": 1})

    def test_benchmark_reuses_import_vectors_and_downloads_an_isolated_report(self):
        imported = self.wait(self.client.post("/gutenberg/import", json={"include_test": True}))
        self.assertEqual(imported["cache"]["encoded"], 140)
        with np.load(self.cache, allow_pickle=False) as data:
            self.assertEqual(data["version"].item(), StubEncoder.version + ":matmul-high")
            self.assertEqual(data["vectors"].shape, (140, 512))
        self.library.add("Manual", ["existing"])
        self.library.encoder.calls.clear()
        before = self.library.path.read_bytes()
        body = {"dataset": "gutenberg", "protocol": "uniform", "seeds": [42]}
        response = self.client.post("/benchmark", json=body)
        job = self.wait(response)
        self.assertEqual(job["dataset"], "gutenberg")
        self.assertEqual(response.json()["completed_scenarios"], 0)
        self.assertEqual((job["completed_scenarios"], job["total_scenarios"]), (3, 3))
        self.assertEqual((job["cache"]["reused"], job["cache"]["encoded"]), (140, 0))
        self.assertFalse(self.library.encoder.calls)
        self.assertEqual(self.library.path.read_bytes(), before)

        path = Path(job["report_path"])
        self.assertEqual(path.parent, self.reports)
        self.assertTrue(path.name.endswith("-gutenberg-uniform.csv"))
        report = self.client.get(job["report_url"])
        self.assertEqual(report.status_code, 200)
        self.assertEqual(report.content, path.read_bytes())
        rows = list(csv.DictReader(StringIO(report.text)))
        self.assertCountEqual([(r["seed"], r["scenario"], r["method"]) for r in rows],
                              [(s, k, m) for s in ("42", "mean")
                               for k in ("1", "3", "5") for m in METHODS])
        self.assertTrue(all(float(r["all_top1"]) == 1 for r in rows))

    def test_random_benchmark_excludes_import_and_invalid_corpus_fails_cleanly(self):
        started, release = Event(), Event()

        def invalid(*args, **kwargs):
            started.set()
            release.wait(5)
            raise ValueError("Checksum mismatch")

        self.loader.side_effect = invalid
        body = {"dataset": "gutenberg", "protocol": "both"}
        with self.assertLogs(level="ERROR"):
            response = self.client.post("/benchmark", json=body)
            try:
                self.assertTrue(started.wait(5))
                self.assertIsNone(response.json()["seeds"])
                self.assertEqual(response.json()["total_scenarios"], 6)
                self.assertEqual(self.client.post("/gutenberg/import").status_code, 409)
            finally:
                release.set()
            job = self.wait(response, "failed")
        self.assertIn("Checksum", job["error"])
        self.assertFalse(self.library.path.exists())
        self.assertFalse(self.cache.exists())
        self.assertFalse(list(self.reports.glob("*.csv")))

    def test_request_validation_and_missing_manifest(self):
        for body in ({"seed": True}, {"seed": "42"}, {"include_test": "false"}, {"folder": "x"}):
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/gutenberg/import", json=body).status_code, 422)
        benchmark = {"dataset": "gutenberg", "protocol": "unequal"}
        for body in ({"dataset": "gutenberg"}, dict(benchmark, sizes=[5]), dict(benchmark, seeds=[]),
                     dict(benchmark, seeds=[42, 42]), dict(benchmark, seed=42)):
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/benchmark", json=body).status_code, 422)
        self.manifest.unlink()
        self.assertEqual(self.client.post("/gutenberg/import").status_code, 404)
        self.assertEqual(self.client.post("/benchmark", json=benchmark).status_code, 404)
        self.loader.assert_not_called()
