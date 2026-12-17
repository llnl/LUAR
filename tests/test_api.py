import tempfile
import time
import unittest

from fastapi.testclient import TestClient

from attribution.api import MAX_BYTES, create_app
from attribution.core import Library


class EncoderStub:
    version = "test"

    def encode(self, text):
        return [text.count("a"), text.count("b"), text.count("c"), 1]


class ApiTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.client = TestClient(create_app(Library(EncoderStub(), self.folder)))

    def upload(self, name, *texts):
        return self.client.post("/authors", data={"name": name},
                                files=[("files", ("work.txt", text)) for text in texts])

    def test_round_trip(self):
        self.assertEqual(self.client.post("/train").status_code, 409)
        self.assertEqual(self.upload("A", "aaa", "aaaa").json()["added"], 2)
        self.upload("B", "bbb")
        self.upload("C", "ccc")
        self.assertEqual(self.upload("D", "aaa").status_code, 409)
        query = {"text": "aaaaaaaa"}
        top = self.client.post("/predict", json=query).json()["candidates"]
        self.assertEqual(len(top), 3)
        self.assertEqual(top[0]["author"], "A")
        query["method"] = "logistic"
        self.assertEqual(self.client.post("/predict", json=query).status_code, 409)
        response = self.client.post("/train")
        self.assertEqual(response.status_code, 202)
        url = "/jobs/" + response.json()["id"]
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            job = self.client.get(url).json()
            if job["status"] != "running":
                break
            time.sleep(.05)
        self.assertEqual(job["status"], "completed", job)
        self.assertEqual(job["extraction_s"], 0)
        self.assertGreater(job["fit_s"], 0)
        self.client = TestClient(create_app(Library(EncoderStub(), self.folder)))
        self.assertTrue(self.client.get("/authors").json()["classifier_ready"])
        predictions = self.client.post("/predict", json=query).json()["candidates"]
        self.assertEqual(predictions[0]["author"], "A")
        self.upload("D", "abc")
        self.assertEqual(self.client.post("/predict", json=query).status_code, 409)

    def test_validation(self):
        self.assertEqual(self.client.get("/jobs/no-such-job").status_code, 404)
        self.assertEqual(self.upload("A", "aaa", "   ").status_code, 422)
        self.assertEqual(self.upload("A", b"\xff").status_code, 422)
        self.assertEqual(self.upload("A", "b" * (MAX_BYTES + 1)).status_code, 413)
        response = self.client.post("/authors", data={"name": "B"}, files={"files": ("x.pdf", "c")})
        self.assertEqual(response.status_code, 415)
        self.assertFalse(self.client.get("/authors").json()["authors"])
        self.assertEqual(self.client.post("/predict", json={"text": "a", "method": "x"}).status_code, 422)
