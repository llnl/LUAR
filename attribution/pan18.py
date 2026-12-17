"""English PAN18 attribution problems from the official Zenodo bundle (3737849)."""
import json
from dataclasses import dataclass
from io import BytesIO
from random import Random
from zipfile import ZipFile

from .core import clean, fingerprint


@dataclass
class Problem:
    name: str
    references: dict[str, list[str]]
    tests: list[tuple[str, str]]
    newcomers: list[str]
    manifest: dict


def _read_problem(archive, root, name, seed):
    folder = f"{root}/{name}/"
    info = json.loads(archive.read(folder + "problem-info.json"))
    truth = json.loads(archive.read(folder + "ground-truth.json"))["ground_truth"]
    authors = sorted(row["author-name"] for row in info["candidate-authors"])
    rng = Random(f"{seed}/{name}")
    newcomers = sorted(rng.sample(authors, max(1, round(len(authors) / 5))))
    files = sorted(path[len(folder):] for path in archive.namelist()
                   if path.startswith(folder) and path.endswith(".txt"))
    seen = {}
    duplicates = {}

    def read_work(path, author, role):
        text = clean(archive.read(folder + path).decode("utf-8-sig"))
        key = fingerprint(text)
        if key in seen:
            owner, kind, original = seen[key]
            if kind != role or owner != author:
                raise ValueError(f"{name}: overlapping content in {original} and {path}")
            duplicates[path] = original
        else:
            seen[key] = (author, role, path)
        return text

    references = {}
    selected = {}
    for author in authors:
        known = {}
        for path in files:
            if path.startswith(f"{author}/known"):
                text = read_work(path, author, "reference")
                if path not in duplicates:
                    known[path] = text
        if len(known) < 5:
            raise ValueError(f"{name}/{author}: need five distinct known works")
        selected[author] = rng.sample(list(known), 5)
        references[author] = [known[path] for path in selected[author]]

    unknown = info["unknown-folder"] + "/"
    labels = {unknown + row["unknown-text"]: row["true-author"] for row in truth}
    test_paths = [path for path in files if path.startswith(unknown)]
    if (len(labels) != len(truth) or sorted(labels) != test_paths
            or set(labels.values()) != set(authors)):
        raise ValueError(f"{name}: inconsistent test files, authors or ground truth")
    # Keep every official test case, even if another case has identical contents.
    tests = [(labels[path], read_work(path, labels[path], "test")) for path in test_paths]
    manifest = dict(archive=root + ".zip", name=name, seed=seed, newcomers=newcomers,
                    references=selected, tests=labels, duplicates=duplicates)
    return Problem(name, references, tests, newcomers, manifest)


def load_problems(path, seed=42) -> list[Problem]:
    """Keep author IDs scoped to their problem. References are ordered for 1/3/5."""
    root = "pan18-cross-domain-authorship-attribution-test-dataset2-2018-04-20"
    with ZipFile(path) as bundle:
        inner = bundle.read(root + ".zip")
    with ZipFile(BytesIO(inner)) as archive:
        collection = json.loads(archive.read(root + "/collection-info.json"))
        names = sorted(row["problem-name"] for row in collection if row["language"] == "en")
        if len(names) != 4 or len(set(names)) != 4:
            raise ValueError("Expected four English PAN18 test problems")
        return [_read_problem(archive, root, name, seed) for name in names]
