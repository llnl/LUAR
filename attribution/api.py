"""Run with python -m uvicorn attribution.api:create_app --factory."""
from collections import Counter
from typing import List, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StrictStr

from .core import Conflict, Library
from .jobs import Jobs

MAX_BYTES = 2 * 1024 * 1024


class Query(BaseModel):
    text: StrictStr
    method: Literal["cosine", "logistic", "logistic_balanced"] = "cosine"


def create_app(library=None):
    if library is None:
        from .encoder import Encoder
        library = Library(Encoder())
    jobs = Jobs(library)
    app = FastAPI(title="LUAR Author Attribution", version="1.1")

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

    @app.get("/jobs/{job_id}")
    def job(job_id: str):
        try:
            return jobs.get(job_id)
        except KeyError:
            raise HTTPException(404, "Unknown job")

    @app.post("/predict")
    def predict(query: Query):
        """Rank up to three authors by cosine similarity or either classifier's probability."""
        if len(query.text.encode("utf-8")) > MAX_BYTES:
            raise HTTPException(413, "Maximum size is 2 MiB")
        return {"method": query.method, "candidates": library.predict(query.text, query.method)}

    return app
