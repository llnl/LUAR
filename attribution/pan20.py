"""Build nested closed-set attribution samples from local PAN20 verification pairs."""
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, zip_longest
from random import Random

from .core import clean, fingerprint
from .jobs import remaining


@dataclass
class Excerpt:
    line: int
    pair_id: str
    side: int
    fandom: str
    text: str


@dataclass
class Author:
    name: str
    references: list[Excerpt]
    tests: list[Excerpt]


def _index(data, truth, deadline):
    """Keep offsets instead of loading the multi-gigabyte text corpus into memory."""
    index = defaultdict(list)
    offset = 0
    for line, (raw, labels) in enumerate(zip_longest(data, truth), 1):
        if deadline is not None and line % 1000 == 1:
            remaining(deadline)
        if raw is None or labels is None:
            raise ValueError(f"PAN20 file lengths differ at line {line}")
        pair, label = json.loads(raw), json.loads(labels)
        authors = label["authors"]
        if (pair["id"] != label["id"] or len(authors) != 2 or len(pair["pair"]) != 2
                or len(pair["fandoms"]) != 2 or (authors[0] == authors[1]) != label["same"]):
            raise ValueError(f"Inconsistent PAN20 pair at line {line}")
        for side, name in enumerate(authors):
            index[str(name)].append((offset, line, side))
        offset += len(raw)
    return index


def build_index(folder, deadline=None):
    with (folder / "data.jsonl").open("rb") as data, (folder / "truth.jsonl").open("rb") as truth:
        return _index(data, truth, deadline)


def _split(data, entries, used):
    # These are excerpts with no story ID. Exclude overlapping passages before
    # choosing any role and reserve whole fandoms for the author's test texts.
    seen = set()
    phrases = set()
    excerpts = []
    for offset, line, side in entries:
        data.seek(offset)
        pair = json.loads(data.readline())
        text = clean(pair["pair"][side])
        digest = fingerprint(text)
        if digest in seen or digest in used:
            continue
        seen.add(digest)
        words = text.lower().split()
        if len(words) < 10:
            continue
        grams = set(zip(*(words[i:] for i in range(10))))
        if not phrases.isdisjoint(grams):
            continue
        phrases.update(grams)
        excerpts.append(Excerpt(line, pair["id"], side, pair["fandoms"][side], text))
        if len(excerpts) >= 7:
            for a, b in combinations(excerpts, 2):
                held_out = {a.fandom, b.fandom}
                refs = [x for x in excerpts if x.fandom not in held_out]
                if len(refs) >= 5:
                    return refs[:5], [a, b]
    return None


def select_authors(folder, limit, seed, *, index=None, deadline=None):
    """Keep author pools nested within a run. Reuse an immutable index across seeds."""
    if limit < 1:
        raise ValueError("A positive author limit is required")
    selected = []
    used = set()
    rng = Random() if seed is None else Random(seed)
    if index is None:
        index = build_index(folder, deadline)
    with (folder / "data.jsonl").open("rb") as data:
        candidates = sorted(name for name, entries in index.items() if len(entries) >= 7)
        rng.shuffle(candidates)
        for name in candidates:
            if deadline is not None:
                remaining(deadline)
            entries = index[name].copy()
            rng.shuffle(entries)
            split = _split(data, entries, used)
            if split:
                references, tests = split
                selected.append(Author(name, references, tests))
                used.update(fingerprint(x.text) for x in references + tests)
                if len(selected) == limit:
                    break
    return selected
