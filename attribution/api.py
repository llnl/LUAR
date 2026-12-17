"""Run with python -m uvicorn attribution.api:create_app --factory."""
from collections import Counter
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StrictInt, StrictStr

from .benchmark import PROTOCOLS
from .core import Conflict, Library
from .download import PAN18_HASH
from .jobs import Jobs
from .pan18_jobs import benchmark_pan18, import_pan18

MAX_BYTES = 2 * 1024 * 1024
MAX_ARCHIVE_BYTES = 16 * 1024 * 1024


class Query(BaseModel):
    text: StrictStr
    method: Literal["cosine", "logistic", "logistic_balanced"] = "cosine"


class BenchmarkRequest(BaseModel):
    protocol: Literal["uniform", "unequal"] = "unequal"
    seeds: List[StrictInt] = Field(default_factory=lambda: list(range(42, 47)),
                                   min_items=1, max_items=10, unique_items=True)

    class Config:
        extra = "forbid"


def read_archive(stream):
    """Keep the verified ZIP bytes alive after the input stream closes."""
    data = stream.read(MAX_ARCHIVE_BYTES + 1)
    if len(data) > MAX_ARCHIVE_BYTES:
        raise HTTPException(413, "Maximum PAN18 archive size is 16 MiB")
    if sha256(data).hexdigest() != PAN18_HASH:
        raise HTTPException(422, "Expected the official PAN18 ZIP from Zenodo record 3737849")
    return data


def create_app(library=None, *, archive_path=Path("data/pan18.zip"),
               report_dir=Path("output/benchmarks")):
    if library is None:
        from .encoder import Encoder
        library = Library(Encoder())
    jobs = Jobs(library)
    app = FastAPI(title="LUAR Author Attribution", version="1.2")

    @app.exception_handler(Conflict)
    async def conflict(request, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def invalid_input(request, exc):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/authors")
    def authors():
        """List authors, distinct works per author and classifier availability."""
        with library.lock:
            counts = Counter(name for name, _ in library.works.values())
            return {"authors": dict(counts), "classifier_ready": library.classifier is not None,
                    "balanced_ready": library.balanced_classifier is not None}

    @app.post("/authors")
    def add_author(name: str = Form(...), files: List[UploadFile] = File(...)):
        """Create or extend a profile with one UTF-8 .txt file per work."""
        texts = []
        for upload in files:
            if not (upload.filename or "").lower().endswith(".txt"):
                raise HTTPException(415, "Expected .txt files")
            data = upload.file.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise HTTPException(413, "Maximum size per work is 2 MiB")
            try:
                texts.append(data.decode("utf-8-sig"))
            except UnicodeDecodeError:
                raise HTTPException(422, "Expected UTF-8 text")
        return library.add(name, texts)

    @app.post("/train", status_code=202)
    def train():
        """Fit standard and class-balanced logistic regression on the same saved vectors."""
        return jobs.start()

    @app.post("/benchmark", status_code=202)
    def benchmark(request: Optional[BenchmarkRequest] = None):
        """Benchmark the English PAN18 test problems in temporary collections."""
        options = request or BenchmarkRequest()
        if not archive_path.is_file():
            raise HTTPException(404, "Run python -m attribution.download --pan18 first")
        with archive_path.open("rb") as stream:
            archive = read_archive(stream)
        operation = partial(benchmark_pan18, jobs, archive, options.protocol, options.seeds,
                            report_dir)
        return jobs.submit("benchmark", operation, protocol=options.protocol, seeds=options.seeds,
                           completed_scenarios=0,
                           total_scenarios=4 * len(PROTOCOLS[options.protocol]) * len(options.seeds))

    @app.post("/pan18/import", status_code=202)
    def load_pan18(archive: UploadFile = File(...),
                   language: Literal["en", "fr", "it", "pl", "sp", "all"] = Form("en"),
                   split: Literal["test", "train", "all"] = Form("all"),
                   include_unknown: bool = Form(False)):
        """Extend the live collection. Enrolling unknown texts makes them unsuitable for testing."""
        data = read_archive(archive.file)
        operation = partial(import_pan18, jobs, data, language, split, include_unknown)
        return jobs.submit("pan18_import", operation, language=language, split=split,
                           include_unknown=include_unknown)

    @app.get("/jobs/{job_id}")
    def job(job_id: str):
        try:
            return jobs.get(job_id)
        except KeyError:
            raise HTTPException(404, "Unknown job")

    @app.get("/jobs/{job_id}/report", response_class=FileResponse)
    def report(job_id: str):
        """Download the CSV generated by a completed benchmark job."""
        state = job(job_id)
        if state["kind"] != "benchmark":
            raise HTTPException(404, "This job has no report")
        if state["status"] != "completed":
            raise Conflict("The benchmark has no completed report")
        path = Path(state["report_path"])
        if not path.is_file():
            raise HTTPException(404, "Report file no longer available")
        return FileResponse(path, media_type="text/csv", filename=path.name)

    @app.post("/predict")
    def predict(query: Query):
        """Rank up to three authors by cosine similarity or either classifier's probability."""
        if len(query.text.encode("utf-8")) > MAX_BYTES:
            raise HTTPException(413, "Maximum size is 2 MiB")
        return {"method": query.method, "candidates": library.predict(query.text, query.method)}

    return app
