"""Common work embeddings, cosine profiles and persistent author collection."""
import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter

import numpy as np

METHODS = ("cosine", "logistic", "logistic_balanced")


class Conflict(Exception):
    """The current collection does not allow this operation."""


def clean(text):
    text = text.strip()
    if not text or "\x00" in text:
        raise ValueError("Expected non-empty text without NUL characters")
    return text


def fingerprint(text):
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid embedding")
    return vector / norm


def profile(vectors):
    return unit(np.mean(vectors, axis=0))


@dataclass
class Ranker:
    names: np.ndarray
    weights: np.ndarray
    bias: np.ndarray = None

    @classmethod
    def cosine(cls, profiles):
        names = sorted(profiles)
        return cls(np.array(names), np.stack([profiles[a] for a in names]))

    def predict(self, vector):
        scores = self.weights @ vector
        if self.bias is not None:
            logits = scores + self.bias
            scores = np.exp(logits - logits.max())
            scores /= scores.sum()
        order = np.argsort(-scores, kind="stable")[:3]
        return [{"author": str(self.names[i]), "score": float(scores[i])} for i in order]


def save_arrays(path, **arrays):
    # Publish only a complete archive, including after a failed upload.
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


class Library:
    def __init__(self, encoder, folder=Path("output/attribution")):
        self.encoder = encoder
        self.lock = RLock()
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "works.npz"
        self.model_path = self.folder / "logistic.npz"
        self.revision = None
        self.classifier = None
        self.balanced_classifier = None
        self.works = {}
        self.profiles = {}
        if self.path.exists():
            with np.load(self.path, allow_pickle=False) as data:
                if data["version"].item() != encoder.version:
                    raise Conflict("Incompatible encoder. Use a separate data directory.")
                self.works = dict(zip(data["keys"], zip(data["authors"], data["vectors"])))
                self.profiles = dict(zip(data["names"], data["profiles"]))
                self.revision = data["revision"].item()
            if self.model_path.exists():
                with np.load(self.model_path, allow_pickle=False) as model:
                    if model["revision"].item() == self.revision:
                        names = model["names"]
                        self.classifier = Ranker(names, model["weights"], model["bias"])
                        # Archives written before balanced training contain only the standard fit.
                        if "balanced_weights" in model:
                            self.balanced_classifier = Ranker(
                                names, model["balanced_weights"], model["balanced_bias"])

    def add(self, author, texts):
        author = clean(author)
        return dict(author=author, **self.add_many({author: texts}))

    def add_many(self, groups, *, progress=None, encode=None):
        """Validate all labels before encoding and publish a single collection revision."""
        # A bulk importer can supply a validated cache without replacing the live encoder.
        if encode is None:
            encode = self.encoder.encode
        incoming = {}
        total = 0
        for author, texts in groups.items():
            author = clean(author)
            for text in texts:
                total += 1
                key = fingerprint(text)
                if key in incoming and incoming[key][0] != author:
                    raise Conflict("This work belongs to another author")
                incoming[key] = (author, clean(text))
        if not incoming:
            raise ValueError("Upload at least one work")
        with self.lock:
            for key in incoming.keys() & self.works.keys():
                if self.works[key][0] != incoming[key][0]:
                    raise Conflict("This work belongs to another author")
            pending = {key: pair for key, pair in incoming.items() if key not in self.works}
            start = perf_counter()
            added = {}
            for key, (author, text) in pending.items():
                if progress:
                    progress(len(added), len(pending))
                added[key] = (author, unit(encode(text)))
            if progress:
                progress(len(added), len(pending))
            extracted = perf_counter()
            if added:
                works = {**self.works, **added}
                profiles = self.profiles.copy()
                affected = {a: [] for a, _ in added.values()}
                for a, vector in works.values():
                    if a in affected:
                        affected[a].append(vector)
                profiles.update({a: profile(vectors) for a, vectors in affected.items()})
                authors, vectors = zip(*works.values())
                revision = uuid.uuid4().hex
                save_arrays(self.path, version=self.encoder.version, revision=revision, keys=list(works),
                            authors=authors, vectors=vectors, names=list(profiles),
                            profiles=list(profiles.values()))
                self.works, self.profiles = works, profiles
                self.revision = revision
                self.classifier = self.balanced_classifier = None
            return dict(added=len(added), skipped=total - len(added),
                        extraction_s=extracted-start, update_s=perf_counter()-extracted)

    def publish(self, revision, classifier, balanced_classifier):
        with self.lock:
            if revision != self.revision:
                raise Conflict("Collection changed during training. Train again.")
            save_arrays(self.model_path, revision=revision, names=classifier.names,
                        weights=classifier.weights, bias=classifier.bias,
                        balanced_weights=balanced_classifier.weights,
                        balanced_bias=balanced_classifier.bias)
            self.classifier = classifier
            self.balanced_classifier = balanced_classifier

    def predict(self, text, method="cosine"):
        with self.lock:
            if not self.profiles:
                raise Conflict("Add an author first")
            if method == "cosine":
                model = Ranker.cosine(self.profiles)
            elif method in ("logistic", "logistic_balanced"):
                model = self.classifier if method == "logistic" else self.balanced_classifier
                if model is None:
                    raise Conflict("Train the classifier on the current collection first")
            else:
                raise ValueError("Unknown method")
            vector = unit(self.encoder.encode(clean(text)))
            return model.predict(vector)
