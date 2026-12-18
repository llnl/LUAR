import csv
import hashlib
import tempfile
import time
import unittest
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient

from attribution.api import create_app
from attribution.benchmark_jobs import publish_report
from attribution.core import METHODS, Library
from attribution.pan18 import Catalog, Problem


class Stub:
    version = "fake"

    def encode(self, text):
        return [1, len(text)]


class Pan18ApiTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.archive = root / "pan18.zip"
        self.archive.write_bytes(b"fixture")
        self.upload = {"archive": ("pan18.zip", b"fixture", "application/zip")}
        digest = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        checksum = patch("attribution.api.PAN18_HASH", digest)
        checksum.start()
        self.addCleanup(checksum.stop)
        self.library = Library(Stub(), root / "collection")
        self.library.add("Manual", ["existing"])
        self.reports = root / "reports"
        self.client = TestClient(create_app(self.library, archive_path=self.archive,
                                            report_dir=self.reports))
        self.addCleanup(self.client.close)
        self.catalog = Catalog({"A": ["existing", "another"], "B": ["third"]},
                               {"A": ["test A"], "B": ["test B"]}, {"first": "A", "other": "B"})

    def wait(self, response, expected="completed"):
        self.assertEqual(response.status_code, 202, response.text)
        url = "/jobs/" + response.json()["id"]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            job = self.client.get(url).json()
            if job["status"] != "running":
                self.assertEqual(job["status"], expected, job)
                return job
            time.sleep(.01)
        self.fail("Job timed out")

    def test_import_upload_repeat_and_opt_in_test_works(self):
        self.archive.unlink()
        with patch("attribution.pan18_jobs.load_catalog", return_value=self.catalog):
            first = self.wait(self.client.post("/pan18/import", files=self.upload))
            self.assertEqual(first["aliases"], {"first": "Manual", "other": "B"})
            self.assertEqual((first["added"], first["skipped"], first["authors_added"]), (2, 1, 1))
            self.assertEqual(self.client.get("/authors").json()["authors"], {"Manual": 2, "B": 1})
            self.assertEqual(self.client.get("/jobs/" + first["id"] + "/report").status_code, 404)
            revision = self.library.revision
            repeat = self.wait(self.client.post("/pan18/import", files=self.upload))
            self.assertEqual(repeat["added"], 0)
            self.assertEqual(self.library.revision, revision)
            full = self.wait(self.client.post("/pan18/import", files=self.upload,
                                              data={"language": "all", "include_unknown": "true"}))
            self.assertEqual(full["total_works"], 5)
            restarted = Library(Stub(), self.library.folder)
            self.assertEqual(len(restarted.works), 5)

    def test_import_rejects_ambiguous_author_without_partial_writes(self):
        self.library.add("Other", ["another"])
        revision = self.library.revision
        with patch("attribution.pan18_jobs.load_catalog", return_value=self.catalog):
            job = self.wait(self.client.post("/pan18/import", files=self.upload), "failed")
        self.assertIn("multiple names", job["error"])
        self.assertEqual(self.library.revision, revision)
        self.assertEqual(len(Library(Stub(), self.library.folder).works), 2)

    def test_failed_batch_never_publishes_partial_collection(self):
        revision = self.library.revision
        with patch.object(self.library.encoder, "encode", side_effect=[[1, 2], ValueError("invalid")]):
            with self.assertRaises(ValueError):
                self.library.add_many({"A": ["first"], "B": ["second"]})
        self.assertEqual(self.library.revision, revision)
        self.assertEqual(len(Library(Stub(), self.library.folder).works), 1)

    def test_benchmark_requires_explicit_settings(self):
        self.assertEqual(self.client.post("/benchmark").status_code, 422)
        pan18 = dict(dataset="pan18", protocol="uniform")
        pan20 = dict(dataset="pan20", protocol="both", sizes=[5])
        invalid = [{}, {"dataset": "pan18"}, {"protocol": "uniform"},
                   dict(pan18, protocol="invalid"), dict(pan18, sizes=[5]), dict(pan18, sizes=None),
                   dict(dataset="pan20", protocol="uniform"), dict(dataset="pan20", sizes=[5]),
                   dict(pan20, dataset="other"), dict(pan20, protocol="other")]
        invalid.extend(dict(pan20, sizes=s) for s in (None, [], [0], [1], [5, 5], [-5], ["5"], [5.0]))
        for base in (pan18, pan20):
            invalid.extend(dict(base, seeds=s) for s in (
                None, [], [1, 1], ["42"], [True], list(range(11)), 42))
            invalid.extend({**base, key: 1} for key in ("seed", "seed_count", "repeats", "output"))
        for body in invalid:
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/benchmark", json=body).status_code, 422)

    def test_benchmark_schema_distinguishes_datasets(self):
        doc = self.client.get("/openapi.json").json()
        body = doc["paths"]["/benchmark"]["post"]["requestBody"]
        self.assertTrue(body["required"])
        content = body["content"]["application/json"]
        self.assertNotIn("examples", content)
        discriminator = content["schema"]["discriminator"]
        self.assertEqual(discriminator["propertyName"], "dataset")
        for dataset in ("pan18", "pan20", "gutenberg"):
            name = discriminator["mapping"][dataset].split("/")[-1]
            schema = doc["components"]["schemas"][name]
            required = {"dataset", "protocol"}
            if dataset == "pan20":
                required.add("sizes")
            else:
                self.assertNotIn("sizes", schema["properties"])
            self.assertEqual(set(schema["required"]), required)
            self.assertEqual(schema["properties"]["protocol"]["enum"], ["uniform", "unequal", "both"])

    def test_input_validation(self):
        missing = self.client.post("/pan18/import")
        self.assertEqual(missing.status_code, 422)
        self.assertEqual(missing.json()["detail"][0]["loc"], ["body", "archive"])
        self.assertEqual(self.client.post("/pan18/import", files=self.upload,
                                          data={"language": "xx"}).status_code, 422)
        self.assertEqual(self.client.post("/pan18/import", files={"archive": ("bad.zip", b"bad")})
                         .status_code, 422)
        self.assertEqual(self.client.get("/jobs/unknown/report").status_code, 404)
        self.archive.unlink()
        self.assertEqual(self.client.post("/benchmark", json={"dataset": "pan18",
                                                            "protocol": "uniform"}).status_code, 404)
        self.assertEqual(self.client.post("/pan18/import").status_code, 422)

    def test_report_local_time_and_same_second_collision(self):
        self.reports.mkdir()
        temporary = self.reports / "summary.csv"
        temporary.write_bytes(b"new")
        first = self.reports / "2026-12-17_23-59-59-0330-pan18-unequal.csv"
        first.write_bytes(b"original")
        local = datetime.fromisoformat("2026-12-17T23:59:59.123456-03:30")
        with patch("attribution.benchmark_jobs.datetime") as clock:
            clock.now.return_value.astimezone.return_value = local
            generated, path = publish_report(temporary, self.reports, "pan18", "unequal")
            clock.now.assert_called_once_with(timezone.utc)
            clock.now.return_value.astimezone.assert_called_once_with()
        self.assertEqual(generated.isoformat(), local.isoformat())
        self.assertEqual(path.name, "2026-12-17_23-59-59.123456-0330-pan18-unequal.csv")
        self.assertEqual(first.read_bytes(), b"original")
        self.assertEqual(path.read_bytes(), b"new")

    def test_benchmark_progress_exclusion_isolation_and_download(self):
        release = Event()
        started = Event()
        revision = self.library.revision

        def evaluate(problem, scenario, cache, folder, deadline):
            self.assertNotEqual(Path(folder), self.library.folder)
            started.set()
            self.assertTrue(release.wait(5))
            times = dict(extraction_s=.1, update_s=.01, job_s=.2,
                         fit_by_method_s=dict(logistic=.01, logistic_balanced=.02))
            scores = dict(top1=.5, top3=1., macro_f1=.4)
            return dict(scenario=scenario, timings=times,
                        **{method: dict(all=scores, new=scores) for method in METHODS})

        problems = [Problem(str(i), {}, [], [], {}) for i in range(4)]
        with patch("attribution.benchmark_jobs.load_problems", return_value=problems) as loader, \
                patch("attribution.benchmark.evaluate", side_effect=evaluate):
            body = dict(dataset="pan18", protocol="unequal")
            response = self.client.post("/benchmark", json=dict(body, seeds=list(range(42, 47))))
            try:
                self.assertTrue(started.wait(5))
                self.assertEqual(self.client.post("/pan18/import", files=self.upload).status_code, 409)
                self.assertEqual(self.client.get("/jobs/" + response.json()["id"] + "/report")
                                 .status_code, 409)
            finally:
                release.set()
            job = self.wait(response)
            self.assertEqual(job["completed_scenarios"], 80)
            self.assertEqual(job["seeds"], list(range(42, 47)))
            self.assertNotIn("report_id", job)
            generated = datetime.fromisoformat(job["generated_at"])
            self.assertEqual(generated.utcoffset(), generated.astimezone().utcoffset())
            self.assertEqual(Path(job["report_path"]).name,
                             f"{generated:%Y-%m-%d_%H-%M-%S%z}-pan18-unequal.csv")
            report = self.client.get(job["report_url"])
            self.assertEqual(report.content, Path(job["report_path"]).read_bytes())
            self.assertTrue(report.headers["content-type"].startswith("text/csv"))
            self.assertEqual(len(list(csv.DictReader(StringIO(report.text)))), 72)
            quick = self.wait(self.client.post("/benchmark", json=dict(body, protocol="uniform", seeds=[0])))
            self.assertEqual(loader.call_args.args[1], 0)
            self.assertEqual(quick["completed_scenarios"], 12)
            generated = datetime.fromisoformat(quick["generated_at"])
            self.assertEqual(Path(quick["report_path"]).name,
                             f"{generated:%Y-%m-%d_%H-%M-%S%z}-pan18-uniform.csv")
            self.assertEqual(len(list(self.reports.glob("*.csv"))), 2)
            # A new API instance can publish another report without overwriting the first.
            self.client.close()
            self.client = TestClient(create_app(self.library, archive_path=self.archive,
                                                report_dir=self.reports))
            self.addCleanup(self.client.close)
            resumed = self.wait(self.client.post("/benchmark", json=dict(body, protocol="both")))
            self.assertIsNone(resumed["seeds"])
            self.assertIsNone(loader.call_args.args[1])
            self.assertEqual(resumed["total_scenarios"], 24)
            self.assertEqual(resumed["completed_scenarios"], 24)
            csv_text = self.client.get(resumed["report_url"]).text
            samples = [r for r in csv.DictReader(StringIO(csv_text)) if r["seed"] == ""]
            self.assertCountEqual([(r["scenario"], r["method"]) for r in samples],
                                  [(s, m) for s in ("1", "3", "5", "extra_4", "mixed_1_5",
                                                    "new_1_old_5") for m in METHODS])
            self.assertNotEqual(resumed["report_path"], job["report_path"])
            self.assertEqual(len(list(self.reports.glob("*.csv"))), 3)
            self.assertEqual(Path(job["report_path"]).read_bytes(), report.content)
        self.assertEqual(self.library.revision, revision)
        self.assertEqual(len(self.library.works), 1)
