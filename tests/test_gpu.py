"""Opt-in end-to-end check with the real GPU encoder and PAN18."""
import os
import tempfile
import time
import unittest

from fastapi.testclient import TestClient

from attribution.api import create_app
from attribution.core import Library
from attribution.pan18 import load_problems


@unittest.skipUnless(os.environ.get("LUAR_GPU_TEST") == "1", "set LUAR_GPU_TEST=1")
class GpuTest(unittest.TestCase):
    def test_pan18_upload_train_restart(self):
        from attribution.encoder import Encoder
        encoder = Encoder()
        self.assertTrue(encoder.linear.weight.is_cuda)
        problem = load_problems("data/pan18.zip")[-1]
        with tempfile.TemporaryDirectory() as folder:
            with TestClient(create_app(Library(encoder, folder))) as client:
                self.assertEqual(client.get("/docs").status_code, 200)
                self.assertEqual(client.get("/openapi.json").status_code, 200)
                for author, works in problem.references.items():
                    count = 4 if author == "candidate00001" else 3
                    files = [("files", (f"{i}.txt", text.encode("utf-8")))
                             for i, text in enumerate(works[:count])]
                    result = client.post("/authors", data={"name": author}, files=files)
                    self.assertEqual(result.json()["added"], count)
                query = {"text": problem.tests[0][1]}
                original = client.post("/predict", json=query).json()["candidates"]
                self.assertEqual(len(original), 3)
                job = client.post("/train").json()
                deadline = time.monotonic() + 60
                while job["status"] == "running":
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.05)
                    job = client.get("/jobs/" + job["id"]).json()
                self.assertEqual(job["status"], "completed", job)
                self.assertEqual(job["works"], 16)
            with TestClient(create_app(Library(encoder, folder))) as client:
                self.assertEqual(client.post("/predict", json=query).json()["candidates"], original)
                for method in ("logistic", "logistic_balanced"):
                    query["method"] = method
                    top = client.post("/predict", json=query).json()["candidates"]
                    self.assertEqual(len(top), 3)
                    self.assertTrue(all(row["author"] in problem.references for row in top))
