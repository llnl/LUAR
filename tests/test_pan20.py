import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from attribution.core import fingerprint
from attribution.pan20 import build_index, select_authors


def stories(author, count=7):
    """Five excerpts in the source fandom and the rest in the target fandom."""
    return [(author, "source" if i < 5 else "target",
             " ".join(f"word-{author}-{i}-{j}" for j in range(14)))
            for i in range(count)]


def pairs(*groups):
    """Pack stories into PAN pairs, allowing an author to appear on either side."""
    items = [item for group in groups for item in group]
    if len(items) % 2:
        items.append(stories("singleton", count=1)[0])
    data, truth = [], []
    for i in range(0, len(items), 2):
        names, fandoms, texts = zip(*items[i:i + 2])
        pair_id = f"pair-{i}"
        data.append(dict(id=pair_id, pair=texts, fandoms=fandoms))
        truth.append(dict(id=pair_id, same=names[0] == names[1], authors=names))
    return data, truth


class Pan20Test(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, data, truth):
        for name, rows in (("data.jsonl", data), ("truth.jsonl", truth)):
            (self.folder / name).write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_seeded_selection_and_provenance(self):
        data, truth = pairs(*(stories(str(i)) for i in range(20)))
        self.write(data, truth)
        authors = select_authors(self.folder, limit=8, seed=42)
        self.assertEqual(len(authors), 8)
        self.assertEqual(authors, select_authors(self.folder, limit=8, seed=42))
        names = {a.name for a in authors}
        self.assertEqual(len(names), 8)
        self.assertNotEqual(names, {str(i) for i in range(8)})
        self.assertNotEqual(names, {a.name for a in select_authors(self.folder, limit=8, seed=7)})
        self.assertEqual(select_authors(self.folder, limit=3, seed=42), authors[:3])
        full = select_authors(self.folder, limit=30, seed=42)
        self.assertEqual(len(full), 20)
        self.assertEqual(full[:8], authors)
        with self.assertRaises(ValueError):
            select_authors(self.folder, limit=0, seed=42)
        for author in authors:
            self.assertEqual(len(author.references), 5)
            self.assertEqual(len(author.tests), 2)
            self.assertTrue({e.fandom for e in author.references}.isdisjoint(
                e.fandom for e in author.tests))
            for excerpt in author.references + author.tests:
                self.assertIn(excerpt.side, (0, 1))
                self.assertGreaterEqual(excerpt.line, 1)
                row = data[excerpt.line - 1]
                self.assertEqual(excerpt.pair_id, row["id"])
                self.assertEqual(excerpt.text, row["pair"][excerpt.side])
                self.assertEqual(excerpt.fandom, row["fandoms"][excerpt.side])
                self.assertEqual(author.name, truth[excerpt.line - 1]["authors"][excerpt.side])

    def test_unseeded_selection_and_index_reuse(self):
        self.write(*pairs(*(stories(str(i)) for i in range(10))))
        index = build_index(self.folder)
        expected = select_authors(self.folder, 5, seed=0)
        with patch("attribution.pan20.Random") as random:
            select_authors(self.folder, 5, seed=None, index=index)
            random.assert_called_once_with()
        select_authors(self.folder, 5, seed=7, index=index)
        self.assertEqual(select_authors(self.folder, 5, seed=0, index=index), expected)

    def test_excludes_insufficient_diversity_and_overlapping_excerpts(self):
        single = [(a, "same", t) for a, _, t in stories("single")]
        overlap = stories("overlap")
        # Exactly ten matching words after folding case, away from either boundary.
        shared = " ".join(overlap[0][2].split()[2:12]).upper()
        overlap[6] = ("overlap", "target", f"begin {shared} end")
        duplicate = stories("duplicate")
        duplicate[6] = ("duplicate", "target", duplicate[5][2].replace(" ", "   "))
        self.write(*pairs(single, overlap, duplicate, stories("short", count=6), stories("ok")))
        selected = select_authors(self.folder, limit=10, seed=42)
        self.assertEqual([a.name for a in selected], ["ok"])

    def test_no_duplicate_fingerprints_across_authors(self):
        first, second = stories("a"), stories("b")
        second[0] = ("b", "source", first[0][2].replace(" ", "  "))
        self.write(*pairs(first, second, stories("c")))
        selected = select_authors(self.folder, limit=3, seed=42)
        self.assertEqual(len(selected), 2)
        self.assertIn("c", {author.name for author in selected})
        digests = [fingerprint(e.text) for a in selected for e in a.references + a.tests]
        self.assertEqual(len(digests), len(set(digests)))

    def test_two_held_out_fandoms_and_nine_shared_words_are_allowed(self):
        samples = stories("a")
        shared = " ".join(samples[0][2].split()[2:11])
        samples[-1] = ("a", "other", f"begin {shared} end")
        self.write(*pairs(samples))
        author, = select_authors(self.folder, limit=1, seed=7)
        self.assertEqual({e.fandom for e in author.references}, {"source"})
        self.assertEqual({e.fandom for e in author.tests}, {"target", "other"})

    def test_rejects_misaligned_records_even_after_enough_authors(self):
        for issue in ("missing_data", "missing_truth", "id", "same"):
            data, truth = pairs(stories("a"), stories("b"), stories("c"))
            if issue == "missing_data":
                data.pop()
            elif issue == "missing_truth":
                truth.pop()
            elif issue == "id":
                truth[-1]["id"] = "unrelated"
            else:
                truth[-1]["same"] = not truth[-1]["same"]
            self.write(data, truth)
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                select_authors(self.folder, limit=1, seed=42)
