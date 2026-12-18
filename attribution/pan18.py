"""PAN18 attribution problems from the official Zenodo bundle (3737849)."""
import json
from dataclasses import dataclass, field
from io import BytesIO
from random import Random
from zipfile import ZipFile

from .core import clean, fingerprint

ROOTS = {
    "test": "pan18-cross-domain-authorship-attribution-test-dataset2-2018-04-20",
    "train": "pan18-cross-domain-authorship-attribution-training-dataset-2017-12-02",
}
LANGUAGES = ("en", "fr", "it", "pl", "sp")


@dataclass
class Catalog:
    references: dict[str, list[str]]
    unknowns: dict[str, list[str]]
    aliases: dict[str, str]
    filenames: dict[str, str] = field(default_factory=dict)


@dataclass
class Problem:
    name: str
    references: dict[str, list[str]]
    tests: list[tuple[str, str]]
    newcomers: list[str]
    manifest: dict


def _read_problem(archive, root, name, seed, *, all_references=False):
    folder = f"{root}/{name}/"
    info = json.loads(archive.read(folder + "problem-info.json"))
    truth = json.loads(archive.read(folder + "ground-truth.json"))["ground_truth"]
    authors = sorted(row["author-name"] for row in info["candidate-authors"])
    rng = Random() if seed is None else Random(f"{seed}/{name}")
    if not authors or len(set(authors)) != len(authors):
        raise ValueError(f"{name}: missing or duplicate candidate authors")
    newcomers = [] if all_references else sorted(rng.sample(authors, max(1, round(len(authors) / 5))))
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
        if all_references:
            if not known:
                raise ValueError(f"{name}/{author}: no known works")
            selected[author] = list(known)
        else:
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
    if seed is None and not all_references:
        # Both rotating scenarios must use the same assignment within one problem.
        manifest["rotation_offset"] = rng.randrange(5)
    return Problem(name, references, tests, newcomers, manifest)


def load_problems(path, seed=None) -> list[Problem]:
    """Sample per problem from fresh randomness unless an explicit seed is supplied."""
    root = ROOTS["test"]
    with ZipFile(path) as bundle:
        inner = bundle.read(root + ".zip")
    with ZipFile(BytesIO(inner)) as archive:
        collection = json.loads(archive.read(root + "/collection-info.json"))
        names = sorted(row["problem-name"] for row in collection if row["language"] == "en")
        if len(names) != 4 or len(set(names)) != 4:
            raise ValueError("Expected four English PAN18 test problems")
        return [_read_problem(archive, root, name, seed) for name in names]


def load_catalog(path, language="en", split="all") -> Catalog:
    """Resolve repeated PAN18 candidate IDs using their complete sets of known works."""
    if language != "all" and language not in LANGUAGES:
        raise ValueError("Unsupported PAN18 language")
    if split != "all" and split not in ROOTS:
        raise ValueError("Unsupported PAN18 split")

    catalog = Catalog({}, {}, {})
    identities = {}
    seen = {}

    def add_problem(part, lang, problem):
        # Candidate numbers can change across subsets and have no cross-split meaning.
        local = {}
        for author, works in problem.references.items():
            signature = frozenset(fingerprint(text) for text in works)
            identity = (part, lang, signature)
            if identity not in identities:
                key = f"pan18:{part}:{lang}:{author}"
                if key in catalog.references:
                    key = f"pan18:{part}:{lang}:{problem.name}:{author}"
                identities[identity] = key
                catalog.references[key] = works
                catalog.unknowns[key] = []
                for text, path in zip(works, problem.manifest["references"][author]):
                    digest = fingerprint(text)
                    if digest in seen:
                        raise ValueError(f"{problem.name}: conflicting reference assignment")
                    seen[digest] = (key, "reference")
                    catalog.filenames[digest] = path.split("/")[-1]
            local[author] = identities[identity]
            catalog.aliases[f"{part}/{lang}/{problem.name}/{author}"] = local[author]

        for path, (author, text) in zip(sorted(problem.manifest["tests"]), problem.tests):
            key = local[author]
            digest = fingerprint(text)
            if digest not in seen:
                seen[digest] = (key, "test")
                catalog.unknowns[key].append(text)
                catalog.filenames[digest] = problem.name + "-" + path.split("/")[-1]
            elif seen[digest] != (key, "test"):
                raise ValueError(f"{problem.name}: conflicting test assignment")

    with ZipFile(path) as bundle:
        for part, root in ROOTS.items():
            if split not in ("all", part):
                continue
            with ZipFile(BytesIO(bundle.read(root + ".zip"))) as archive:
                collection = json.loads(archive.read(root + "/collection-info.json"))
                # The first problem per language has the full candidate pool in PAN18.
                for row in sorted(collection, key=lambda row: row["problem-name"]):
                    lang = row["language"]
                    if language in ("all", lang):
                        problem = _read_problem(archive, root, row["problem-name"],
                                                seed=None, all_references=True)
                        add_problem(part, lang, problem)
    if not catalog.references:
        raise ValueError("No matching PAN18 authors")
    return catalog
