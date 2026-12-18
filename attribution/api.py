"""Run with python -m uvicorn attribution.api:create_app --factory."""
from collections import Counter
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import List, Literal, Optional, Union

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StrictBool, StrictInt, StrictStr, conint, validator

from .benchmark import PROTOCOLS
from .benchmark_jobs import benchmark_pan18, benchmark_pan20
from .core import Conflict, Library
from .download import PAN18_HASH
from .gutenberg import DATA as GUTENBERG_DATA, OUTPUT as GUTENBERG_OUTPUT
from .gutenberg_jobs import benchmark_gutenberg, import_gutenberg
from .jobs import Jobs
from .pan18_jobs import import_pan18
from .scalability import PAN20_PROTOCOLS

MAX_BYTES = 2 * 1024 * 1024
MAX_ARCHIVE_BYTES = 16 * 1024 * 1024


class Query(BaseModel):
    text: StrictStr
    method: Literal["cosine", "logistic", "logistic_balanced"] = "cosine"


class BenchmarkRequest(BaseModel):
    protocol: Literal["uniform", "unequal", "both"]
    seeds: Optional[List[StrictInt]] = Field(
        None, min_items=1, max_items=10, unique_items=True,
        description="Omit for one random sample, or provide distinct integer seeds.")

    @validator("seeds")
    def check_seeds(cls, value):
        if value is None:
            raise ValueError("Omit seeds for a random sample")
        return value

    class Config:
        extra = "forbid"


class Pan18Benchmark(BenchmarkRequest):
    dataset: Literal["pan18"]


class GutenbergBenchmark(BenchmarkRequest):
    dataset: Literal["gutenberg"]


class GutenbergImport(BaseModel):
    seed: StrictInt = Field(42, description="Choose the same five references as this benchmark seed.")
    include_test: StrictBool = Field(False, description="Also enroll the two test works per author.")

    class Config:
        extra = "forbid"


class Pan20Benchmark(BenchmarkRequest):
    dataset: Literal["pan20"]
    sizes: List[conint(strict=True, gt=0, multiple_of=5)] = Field(
        ..., min_items=1, unique_items=True)


def read_archive(stream):
    """Keep the verified ZIP bytes alive after the input stream closes."""
    data = stream.read(MAX_ARCHIVE_BYTES + 1)
    if len(data) > MAX_ARCHIVE_BYTES:
        raise HTTPException(413, "Maximum PAN18 archive size is 16 MiB")
    if sha256(data).hexdigest() != PAN18_HASH:
        raise HTTPException(422, "Expected the official PAN18 ZIP from Zenodo record 3737849")
    return data


def create_app(library=None, *, archive_path=Path("data/pan18.zip"),
               pan20_dir=Path("data/pan_paragraph"), pan20_cache=Path("output/pan20/embeddings.npz"),
               gutenberg_dir=GUTENBERG_DATA, gutenberg_cache=GUTENBERG_OUTPUT / "embeddings.npz",
               report_dir=Path("output/benchmarks")):
    if library is None:
        from .encoder import Encoder
        library = Library(Encoder())
    jobs = Jobs(library)
    app = FastAPI(title="LUAR Author Attribution", version="2.0")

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

    def require_gutenberg():
        if not (gutenberg_dir / "manifest.csv").is_file():
            raise HTTPException(404, "Run python scripts/setup_gutenberg.py first")

    @app.post("/benchmark", status_code=202)
    def benchmark(request: Union[Pan18Benchmark, Pan20Benchmark, GutenbergBenchmark] = Body(
            ..., discriminator="dataset")):
        """Run PAN18, PAN20 or Gutenberg in temporary collections. Omit seeds for one random sample."""
        seeds = request.seeds if request.seeds is not None else [None]
        if isinstance(request, Pan18Benchmark):
            if not archive_path.is_file():
                raise HTTPException(404, "Run python -m attribution.download --pan18 first")
            with archive_path.open("rb") as stream:
                archive = read_archive(stream)
            operation = partial(benchmark_pan18, jobs, archive, request.protocol, seeds, report_dir)
            count = 4 * len(PROTOCOLS[request.protocol])
        elif isinstance(request, GutenbergBenchmark):
            require_gutenberg()
            operation = partial(benchmark_gutenberg, jobs, gutenberg_dir, gutenberg_cache,
                                request.protocol, seeds, report_dir)
            count = len(PROTOCOLS[request.protocol])
        else:
            if not all((pan20_dir / name).is_file() for name in ("data.jsonl", "truth.jsonl")):
                raise HTTPException(404, "PAN20 requires local data.jsonl and truth.jsonl")
            operation = partial(benchmark_pan20, jobs, pan20_dir, pan20_cache, request.protocol,
                                request.sizes, seeds, report_dir)
            count = len(request.sizes) * len(PAN20_PROTOCOLS[request.protocol])
        return jobs.submit("benchmark", operation, **request.dict(), completed_scenarios=0,
                           total_scenarios=count * len(seeds))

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

    @app.post("/gutenberg/import", status_code=202)
    def load_gutenberg(request: GutenbergImport = Body(GutenbergImport())):
        """Add five works per author from the prepared local corpus, or all seven with include_test."""
        require_gutenberg()
        operation = partial(import_gutenberg, jobs, gutenberg_dir, gutenberg_cache,
                            request.seed, request.include_test)
        return jobs.submit("gutenberg_import", operation, **request.dict())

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
