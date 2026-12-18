import csv
import json
import tempfile
import time
import unittest
from datetime import datetime
from io import StringIO
from pathlib import Path

from fastapi.testclient import TestClient

from attribution.api import create_app
from attribution.core import METHODS, Library


def write_pairs(folder):
    """Five authors, each with six source excerpts and two held-out excerpts."""
    data, truth = [], []
    for author in range(5):
        for i in range(4):
            key = f"{author}-{i}"
            texts = [" ".join(f"story-{key}-{side}-{j}" for j in range(12))
                     for side in range(2)]
            fandom = "source" if i < 3 else "target"
            data.append(dict(id=key, pair=texts, fandoms=[fandom, fandom]))
            truth.append(dict(id=key, same=True, authors=[str(author)] * 2))
    for name, rows in (("data.jsonl", data), ("truth.jsonl", truth)):
        (folder / name).write_text("".join(json.dumps(row) + "\n" for row in rows),
                                   encoding="utf-8")


class Stub:
    version = "pan20-test"

    def __init__(self):
        self.excerpts = []

    def encode(self, text):
        if text.startswith("story-"):
            self.excerpts.append(text)
            author = int(text.split("-")[1])
            return [float(i == author) for i in range(5)]
        return [1., 0., 0., 0., 0.]


class Pan20ApiTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cache = self.root / "cache" / "embeddings.npz"
        self.reports = self.root / "reports"
        self.library = Library(Stub(), self.root / "live")
        self.library.add("Manual", ["existing"])
        self.client = TestClient(create_app(self.library, pan20_dir=self.root,
                                            pan20_cache=self.cache, report_dir=self.reports))
        self.addCleanup(self.client.close)

    def benchmark(self, protocol, scenarios, seeds=None):
        body = dict(dataset="pan20", protocol=protocol, sizes=[5])
        if seeds is not None:
            body["seeds"] = seeds
        response = self.client.post("/benchmark", json=body)
        self.assertEqual(response.status_code, 202, response.text)
        job = response.json()
        count = len(scenarios) * (len(seeds) if seeds else 1)
        self.assertEqual(job["completed_scenarios"], 0)
        self.assertEqual(job["total_scenarios"], count)
        deadline = time.monotonic() + 20
        while job["status"] == "running":
            self.assertLess(time.monotonic(), deadline, job)
            time.sleep(.05)
            job = self.client.get("/jobs/" + job["id"]).json()
        self.assertEqual(job["status"], "completed", job)
        self.assertEqual(job["dataset"], "pan20")
        self.assertEqual(job["sizes"], [5])
        self.assertEqual(job["seeds"], seeds)
        self.assertFalse({"seed", "seed_count", "repeats"}.intersection(job))
        self.assertEqual(job["completed_scenarios"], count)
        self.assertEqual(job["total_scenarios"], count)
        path = Path(job["report_path"])
        stamp = datetime.fromisoformat(job["generated_at"])
        self.assertEqual(path.parent, self.reports)
        self.assertIn(path.name, [f"{stamp.strftime(fmt)}-pan20-{protocol}.csv"
                                  for fmt in ("%Y-%m-%d_%H-%M-%S%z", "%Y-%m-%d_%H-%M-%S.%f%z")])
        report = self.client.get(job["report_url"])
        self.assertEqual(report.status_code, 200)
        self.assertTrue(report.headers["content-type"].startswith("text/csv"))
        self.assertEqual(report.content, path.read_bytes())
        rows = list(csv.DictReader(StringIO(report.text)))
        labels = [str(seed) for seed in seeds] if seeds else [""]
        if len(labels) > 1:
            labels.append("mean")
        self.assertCountEqual(
            [(r["seed"], r["scenario"], r["method"]) for r in rows],
            [(s, scenario, method) for s in labels for scenario in scenarios for method in METHODS])
        self.assertFalse({"seed_count", "repeats"}.intersection(rows[0]))
        return rows

    def test_unseeded_both_protocols_keep_collection_isolated(self):
        write_pairs(self.root)
        before = self.client.get("/authors").json()
        revision = self.library.revision
        rows = self.benchmark("both", ["uniform", "mixed_1_5"])
        for row in rows:
            self.assertEqual((row["authors"], row["references"], row["tests"]), ("5", "15", "10"))
            if row["method"] == "cosine":
                self.assertEqual(float(row["all_top1"]), 1.)
        self.assertEqual(self.client.get("/authors").json(), before)
        self.assertEqual(Library(Stub(), self.library.folder).revision, revision)

    def test_explicit_seeds_and_warm_cache(self):
        write_pairs(self.root)
        rows = self.benchmark("unequal", ["mixed_1_5"], seeds=[7, 42])
        for method in METHODS:
            samples = {r["seed"]: r for r in rows if r["method"] == method}
            for key in ("all_top1", "fixed_top1", "fit_s", "job_s"):
                expected = (float(samples["7"][key]) + float(samples["42"][key])) / 2
                self.assertAlmostEqual(float(samples["mean"][key]), expected, places=6)
        self.assertTrue(self.cache.is_file())
        self.assertTrue(self.library.encoder.excerpts)
        self.library.encoder.excerpts.clear()
        self.benchmark("unequal", ["mixed_1_5"], seeds=[7])
        self.assertEqual(self.library.encoder.excerpts, [])

    def test_missing_pan20_files(self):
        body = dict(dataset="pan20", protocol="uniform", sizes=[5])
        for file in ("truth.jsonl", "data.jsonl"):
            write_pairs(self.root)
            (self.root / file).unlink()
            with self.subTest(missing=file):
                self.assertEqual(self.client.post("/benchmark", json=body).status_code, 404)
