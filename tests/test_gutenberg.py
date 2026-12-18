"""Work-level Gutenberg splits, paired evaluation and persistent embedding reuse."""
import csv
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from attribution.benchmark import PROTOCOLS, evaluate, reference_counts
from attribution.core import METHODS
from attribution.gutenberg import Book, encode_books, load_books, main, split_books
from attribution.report import write_report


def example_books():
    books = {}
    for i in range(140):
        key = str(i + 1)
        author = f"Author {i // 7:02}"
        text = f"{author} work {key}"
        digest = hashlib.sha256(text.encode()).hexdigest()
        books[key] = Book(author, f"Title {key}", digest, text)
    return books


class StubEncoder:
    version = "fixture-v1"

    def __init__(self):
        self.calls = []

    def encode(self, text):
        self.calls.append(text)
        vector = np.zeros(512, dtype=np.float32)
        # All works by the same synthetic author point along the same axis.
        index = int(text.split()[1]) if text.startswith("Author ") else 0
        vector[index] = 1
        return vector


class GutenbergTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.books = example_books()
        self.path = self.folder / "embeddings.npz"

    def encode(self, books, encoder):
        with redirect_stdout(StringIO()):
            return encode_books(books, self.path, encoder=encoder)

    def test_load_checks_selected_works_and_content_before_encoding(self):
        selection = self.folder / "selection.csv"
        manifest = self.folder / "manifest.csv"
        with selection.open("w", newline="") as selected, manifest.open("w", newline="") as output:
            ids = csv.writer(selected)
            rows = csv.writer(output)
            ids.writerow(["gutenberg_id", "author", "title"])
            rows.writerow(["gutenberg_id", "author", "title", "language", "path", "sha256"])
            for key, book in self.books.items():
                relative = f"clean/{book.author}/{key}.txt"
                path = self.folder / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(book.text.encode())
                ids.writerow([key, book.author, book.title])
                rows.writerow([key, book.author, book.title, "en", relative, book.sha256])
        self.assertEqual(load_books(self.folder, selection), self.books)
        book = self.books["140"]
        path = self.folder / "clean" / book.author / "140.txt"
        path.write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            load_books(self.folder, selection)
        # Matching checksums do not legitimize a second copy of an earlier work.
        duplicate = self.books["1"].text.replace(" ", "   ")
        path.write_bytes(duplicate.encode())
        manifest.write_text(manifest.read_text().replace(
            book.sha256, hashlib.sha256(duplicate.encode()).hexdigest()))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_books(self.folder, selection)

    def test_split_is_deterministic_and_disjoint_by_work(self):
        problem = split_books(self.books, 42)
        reversed_books = dict(reversed(list(self.books.items())))
        self.assertEqual(problem, split_books(reversed_books, 42))
        self.assertNotEqual(problem.tests, split_books(self.books, 43).tests)
        self.assertEqual(len(set(problem.newcomers)), 4)
        self.assertEqual(problem.newcomers, problem.manifest["newcomers"])
        refs = problem.manifest["references"]
        tests = problem.manifest["tests"]
        self.assertEqual(Counter(tests.values()), dict.fromkeys(refs, 2))
        keys = {key for group in refs.values() for key in group}
        self.assertEqual(len(keys), 100)
        self.assertTrue(keys.isdisjoint(tests))
        self.assertEqual(keys.union(tests), set(self.books))
        for author, group in refs.items():
            self.assertEqual(len(group), 5)
            self.assertTrue(all(self.books[k].author == author for k in group))
            self.assertEqual(problem.references[author], [self.books[k].text for k in group])
        self.assertEqual(problem.tests, [(self.books[k].author, self.books[k].text)
                                         for k in sorted(tests)])
        self.books.pop("1")
        with self.assertRaises(ValueError):
            split_books(self.books, 42)

    def test_seven_seed_rotation_covers_every_work_and_new_author(self):
        test_counts = Counter()
        newcomer_counts = Counter()
        for seed in range(42, 49):
            problem = split_books(self.books, seed)
            test_counts.update(problem.manifest["tests"].keys())
            newcomer_counts.update(problem.newcomers)
        self.assertEqual(test_counts, dict.fromkeys(self.books, 2))
        self.assertEqual(set(newcomer_counts), {book.author for book in self.books.values()})

    def test_scenario_counts_and_newcomers(self):
        expected = {1: 20, 3: 60, 5: 100, "extra_4": 64, "mixed_1_5": 60, "new_1_old_5": 84}
        for seed in (None, 42):
            problem = split_books(self.books, seed)
            counts = {s: reference_counts(problem, s) for s in PROTOCOLS["both"]}
            self.assertEqual({s: sum(c.values()) for s, c in counts.items()}, expected)
            self.assertEqual(Counter(counts["mixed_1_5"].values()), dict.fromkeys(range(1, 6), 4))
            self.assertEqual(counts["new_1_old_5"], {
                a: 1 if a in problem.newcomers else 5 for a in problem.references})

    def test_rankings_stay_aligned_with_test_ids_for_all_methods(self):
        problem = split_books(self.books, 42)
        cache, _ = self.encode(self.books, StubEncoder())
        result = evaluate(problem, 1, cache, self.folder / "collection")
        for method in METHODS:
            self.assertEqual(result[method]["all"]["n"], 40)
            self.assertEqual(result[method]["new"]["n"], 8)
            self.assertEqual({k: ranking[0] for k, ranking in result[method]["rankings"].items()},
                             problem.manifest["tests"])

    def test_resume_after_interruption_and_reuse_original_times(self):
        class Interrupted(StubEncoder):
            def encode(self, text):
                if text.endswith("work 2"):
                    raise RuntimeError("interrupted")
                return super().encode(text)

        books = {k: self.books[k] for k in ("1", "2")}
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.encode(books, Interrupted())
        encoder = StubEncoder()
        cache, stats = self.encode(books, encoder)
        self.assertEqual((stats["reused"], stats["encoded"]), (1, 1))
        self.assertNotIn(books["1"].text, encoder.calls)
        self.assertEqual(encoder.calls.count(books["2"].text), 1)
        encoder.calls.clear()
        restored, stats = self.encode(books, encoder)
        self.assertFalse(encoder.calls)
        self.assertEqual(stats["extraction_s"], 0)
        self.assertEqual(stats["original_extraction_s"], sum(cache.seconds.values()))
        self.assertEqual(restored.seconds, cache.seconds)
        for book in books.values():
            np.testing.assert_array_equal(restored.encode(book.text), cache.encode(book.text))
        # Replacing a work under the same ID must invalidate only its own vector.
        books["1"] = self.books["3"]
        _, stats = self.encode(books, encoder)
        self.assertEqual((stats["reused"], stats["encoded"]), (1, 1))
        self.assertIn(books["1"].text, encoder.calls)

    def test_rejects_incompatible_encoder_and_invalid_vector(self):
        encoder = StubEncoder()
        books = {"1": self.books["1"]}
        self.encode(books, encoder)
        encoder.version = "fixture-v2"
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            self.encode(books, encoder)
        np.savez(self.path, version=encoder.version + ":matmul-high", keys=[books["1"].sha256],
                 vectors=np.full((1, 512), np.nan), seconds=[1.0])
        with self.assertRaisesRegex(ValueError, "embedding"):
            self.encode(books, encoder)

    def test_cli_writes_paired_reports_without_loading_a_cached_encoder(self):
        (self.folder / "manifest.csv").touch()
        encoder = StubEncoder()
        self.encode(self.books, encoder)
        with patch("attribution.gutenberg.load_books", return_value=self.books), \
                patch("attribution.encoder.Encoder", version=StubEncoder.version) as factory, \
                redirect_stdout(StringIO()):
            summary, details = main(["--data", str(self.folder), "--output-dir", str(self.folder),
                                     "--protocol", "uniform", "--seeds", "42", "43"])
        factory.assert_not_called()
        self.assertEqual(summary.stem, details.stem)
        report = json.loads(details.read_bytes())
        self.assertEqual(report["cache"]["reused"], 140)
        self.assertEqual(report["cache"]["encoded"], 0)
        self.assertEqual([r["seed"] for r in report["runs"]], [42, 43])
        self.assertEqual(len(report["books"]), 140)
        self.assertNotIn("text", report["books"]["1"])
        with summary.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(Counter(row["seed"] for row in rows), {"42": 9, "43": 9, "mean": 9})
        self.assertTrue(all(float(row["all_top1"]) == 1 for row in rows))
        rebuilt = self.folder / "rebuilt.csv"
        write_report([details], rebuilt)
        self.assertEqual(summary.read_bytes(), rebuilt.read_bytes())

    def test_cli_requires_protocol_and_distinct_seeds_and_allows_random_sampling(self):
        (self.folder / "manifest.csv").touch()
        args = ["--data", str(self.folder)]
        with patch("attribution.gutenberg.benchmark") as run, patch("sys.stderr", new_callable=StringIO):
            with self.assertRaises(SystemExit):
                main(args)
            with self.assertRaises(SystemExit):
                main(args + ["--protocol", "both", "--seeds", "42", "42"])
            run.assert_not_called()
            main(args + ["--protocol", "unequal"])
            self.assertEqual(run.call_args.args[-2:], ("unequal", [None]))
