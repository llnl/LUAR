import csv
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from scripts import setup_gutenberg as setup


def fixture(number="1", text="First sentence.\nSecond sentence.", author="Jane Austen"):
    body = f"Title page\nContents\n{text}\nPublisher advertisements"
    book = dict(gutenberg_id=number, author=author, title="Example",
                first_line="3", last_line=str(len(body.splitlines()) - 1),
                body_sha256=hashlib.sha256(body.encode()).hexdigest())
    data = (f"Title: Example\nAuthor: {author}\nRelease date: May 1, 2000 [eBook #{number}]\n"
            f"Language: English\n*** START OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***\n\n"
            f"{body}\n\n*** END OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***\nLicence\n")
    return book, data.encode()


class GutenbergTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        minimum = patch.object(setup, "MIN_WORDS", 3)
        minimum.start()
        self.addCleanup(minimum.stop)

    def test_selection(self):
        books = setup.load_selection(setup.SELECTION)
        self.assertEqual(len(books), 140)
        self.assertEqual(len({book["author"] for book in books}), 20)
        self.assertIn("Pride and Prejudice", [book["title"] for book in books])
        path = self.folder / "selection.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=books[0].keys())
            writer.writeheader()
            writer.writerows(books[:-1] + [books[-2]])
        with self.assertRaisesRegex(ValueError, "duplicate gutenberg_id"):
            setup.load_selection(path)

    def test_boundaries_and_nested_captions_preserve_prose(self):
        book, data = fixture("8954", "“Yes!”\x97she said.\n[Illustration: scene\n[Copyright]]\n"
                                      "\n[She nodded.] Next line.\n[Picture: Taps [music score]]")
        data = data.replace(b"\n", b"\r\n").replace(b"May 1", b"June 4")
        self.assertEqual(setup.clean_book(book, data), "“Yes!”—she said.\n\n[She nodded.] Next line.\n")

    def test_wrong_book_language_corruption_and_truncation(self):
        book, data = fixture()
        for old, new in [(b"#1", b"#12"), (b"Example", b"Other"), (b"Jane", b"Mary"),
                         (b"English", b"French"), (b"First", b"First!"), (b"END OF", b""),
                         (b"START OF", b""), (b"First", b"\xff")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                setup.clean_book(book, data.replace(old, new))

    def test_bad_boundaries_and_residual_material(self):
        book, data = fixture()
        with self.assertRaisesRegex(ValueError, "boundaries"):
            setup.clean_book(dict(book, last_line="100"), data)
        for text in ["a\nb", "Hello\nProject Gutenberg text", "An invalid\ncontrol\x00 character",
                     "Hello\n[Illustration: broken caption"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                setup.clean_book(*fixture(text=text))

    def test_cached_rerun_offline_and_preserve_local_edits(self):
        book, data = fixture()
        with patch.object(setup, "load_selection", return_value=[book]), \
                patch.object(setup, "urlopen", return_value=io.BytesIO(data)) as get:
            with self.assertRaisesRegex(ValueError, "Missing offline source"):
                setup.prepare(self.folder, offline=True)
            setup.prepare(self.folder)
            with (self.folder / "manifest.csv").open(encoding="utf-8") as stream:
                row, = csv.DictReader(stream)
            output = self.folder / row["path"]
            self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(), row["sha256"])
            output.unlink()
            setup.prepare(self.folder, offline=True)
            self.assertTrue(output.exists())
            output.write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "Local file differs"):
                setup.prepare(self.folder)
            self.assertEqual(output.read_bytes(), b"edited")
            get.assert_called_once()

    def test_duplicate_story_and_no_incomplete_manifest(self):
        first, data = fixture()
        second, other = fixture("2", "First  sentence.\nSecond sentence.")
        with patch.object(setup, "load_selection", return_value=[first, second]), \
                patch.object(setup, "urlopen", side_effect=[io.BytesIO(data), io.BytesIO(other)]), \
                patch.object(setup.time, "sleep"):
            with self.assertRaisesRegex(ValueError, "Duplicate of Gutenberg #1"):
                setup.prepare(self.folder)
        self.assertFalse((self.folder / "manifest.csv").exists())

    def test_invalid_download_uses_other_mirror_and_respects_rate_limit(self):
        book, data = fixture()
        with patch.object(setup, "urlopen", side_effect=[io.BytesIO(b"html"), io.BytesIO(data)]) as get, \
                patch.object(setup.time, "sleep"):
            self.assertEqual(setup.download(book)[0], data)
            self.assertNotEqual(get.call_args_list[0].args[0].host, get.call_args_list[1].args[0].host)
        with patch.object(setup, "urlopen", side_effect=HTTPError("url", 429, "", {}, None)) as get:
            with self.assertRaises(HTTPError):
                setup.download(book)
            get.assert_called_once()
