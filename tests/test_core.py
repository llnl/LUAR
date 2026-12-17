import tempfile
import time
import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression

from attribution.core import Conflict, Library, unit
from attribution.jobs import Jobs
from attribution.train import fit


class FakeEncoder:
    version = "fake-v1"

    def __init__(self):
        self.calls = []

    def encode(self, text):
        self.calls.append(text)
        return {
            "first work": [2, 0],
            "second": [0, 3],
            "third": [-1, 0],
            "fourth": [0, -1],
            "fifth": [1, -1],
            "query": [4, 4],
            "bad": [np.nan, 0],
        }[text]


class LibraryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.encoder = FakeEncoder()
        self.library = Library(self.encoder, folder.name)

    def restart(self):
        return Library(self.encoder, self.library.folder)

    def test_duplicates_conflicts_and_failed_upload_are_atomic(self):
        result = self.library.add(" Ada ", ["first work", " first work "])
        self.assertEqual((result["author"], result["added"], result["skipped"]), ("Ada", 1, 1))
        revision = self.library.revision
        self.assertEqual(self.library.add("Ada", ["first\nwork"])["added"], 0)
        with self.assertRaises(Conflict):
            self.library.add("Bob", ["second", "first  work"])
        self.assertEqual(self.encoder.calls, ["first work"])
        with self.assertRaises(ValueError):
            self.library.add("Ada", ["second", "bad"])
        for collection in (self.library, self.restart()):
            self.assertEqual(collection.revision, revision)
            self.assertEqual(len(collection.works), 1)

    def test_profile_includes_earlier_works_and_top_three_survive_restart(self):
        self.library.add("Ada", ["first work"])
        self.library.add("Ada", ["second"])
        self.library.add("Charlie", ["third"])
        self.library.add("Bob", ["fourth"])
        self.library.add("Dan", ["fifth"])
        ranking = self.restart().predict("query")
        self.assertEqual([r["author"] for r in ranking], ["Ada", "Dan", "Bob"])
        np.testing.assert_allclose([r["score"] for r in ranking], [1, 0, -1/np.sqrt(2)], atol=1e-6)
        self.encoder.version = "fake-v2"
        with self.assertRaises(Conflict):
            self.restart()

    def test_invalid_requests_do_not_encode(self):
        with self.assertRaises(Conflict):
            self.library.predict("query")
        self.library.add("Ada", ["first work"])
        with self.assertRaises(Conflict):
            Jobs(self.library).start()
        with self.assertRaises(ValueError):
            self.library.predict("query", "unknown")
        for texts in ([], ["  "], ["second", "bad\x00text"]):
            with self.assertRaises(ValueError):
                self.library.add("Bob", texts)
        self.assertEqual(self.encoder.calls, ["first work"])

    def wait_for_job(self, jobs, job):
        deadline = time.monotonic() + 30
        while job["status"] == "running":
            self.assertLess(time.monotonic(), deadline, job)
            time.sleep(0.02)
            job = jobs.get(job["id"])
        return job

    def test_training_reuses_vectors_and_invalidates_only_on_change(self):
        self.library.add("Ada", ["first work", "second"])
        self.library.add("Bob", ["third"])
        jobs = Jobs(self.library)
        job = self.wait_for_job(jobs, jobs.start())
        self.assertEqual(job["status"], "completed", job)
        self.assertEqual(job["extraction_s"], 0)
        self.assertGreaterEqual(job["total_s"], job["fit_s"])
        self.assertEqual(self.encoder.calls, ["first work", "second", "third"])
        results = {method: self.library.predict("query", method)
                   for method in ("logistic", "logistic_balanced")}
        self.assertEqual(results["logistic"][0]["author"], "Ada")
        self.assertNotEqual(results["logistic"], results["logistic_balanced"])
        restarted = self.restart()
        restarted.add("Ada", ["second"])
        for method, result in results.items():
            self.assertEqual(restarted.predict("query", method), result)
        restarted.add("Charlie", ["fourth"])
        for collection in (restarted, self.restart()):
            for method in results:
                with self.assertRaises(Conflict):
                    collection.predict("query", method)
            self.assertEqual(len(collection.predict("query")), 3)

    def test_overlapping_training_and_stale_result(self):
        self.library.add("Ada", ["first work"])
        self.library.add("Bob", ["second"])
        jobs = Jobs(self.library)
        # Hold publication until the newer revision is committed.
        with self.library.lock:
            job = jobs.start()
            with self.assertRaises(Conflict):
                jobs.start()
            self.library.add("Charlie", ["third"])
        result = self.wait_for_job(jobs, job)
        self.assertEqual(result["status"], "stale", result)
        self.assertEqual(result["works"], 2)
        self.assertFalse(self.library.model_path.exists())

    def test_training_timeout(self):
        self.library.add("Ada", ["first work"])
        self.library.add("Bob", ["second"])
        self.assertEqual(Jobs(self.library, timeout=7200).timeout, 3600)
        jobs = Jobs(self.library, timeout=0.01)
        job = self.wait_for_job(jobs, jobs.start())
        self.assertEqual(job["status"], "timed_out", job)
        self.assertFalse(self.library.model_path.exists())


class ClassifierTests(unittest.TestCase):
    def assert_matches_sklearn(self, x, labels, class_weight=None):
        expected = LogisticRegression(class_weight=class_weight, max_iter=1000,
                                      random_state=42).fit(x, labels)
        ranker, _ = fit(x, labels, class_weight=class_weight)
        for vector, probabilities in zip(x, expected.predict_proba(x)):
            indices = np.argsort(-probabilities)[:3]
            ranking = ranker.predict(vector)
            self.assertEqual([r["author"] for r in ranking], expected.classes_[indices].tolist())
            np.testing.assert_allclose([r["score"] for r in ranking], probabilities[indices])

    def test_ranking_and_probabilities_match_sklearn(self):
        rng = np.random.default_rng(42)
        for n in (2, 3, 5):
            with self.subTest(classes=n):
                x = np.stack([unit(row) for row in rng.normal(size=(4*n, 8))])
                labels = [str(i % n) for i in range(len(x))]
                self.assert_matches_sklearn(x, labels)

    def test_balanced_matches_sklearn_on_unequal_counts(self):
        rng = np.random.default_rng(42)
        for counts in ([5, 1], [4, 3, 3, 3, 3], [1, 3, 5]):
            with self.subTest(counts=counts):
                x = np.stack([unit(row) for row in rng.normal(size=(sum(counts), 8))])
                labels = np.repeat([str(i) for i in range(len(counts))], counts)
                self.assert_matches_sklearn(x, labels, class_weight="balanced")

    def test_equal_counts_make_weighting_neutral(self):
        x = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        labels = ["A", "A", "B", "B"]
        standard, _ = fit(x, labels)
        balanced, _ = fit(x, labels, class_weight="balanced")
        np.testing.assert_allclose(standard.weights, balanced.weights)
        np.testing.assert_allclose(standard.bias, balanced.bias)
