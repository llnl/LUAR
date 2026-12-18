import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from scripts import setup_pan20 as setup


class Pan20SetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "pan_paragraph"
        self.archive = Path(temp.name) / "large set.zip"
        self.files = {"data.jsonl": b"data", "truth.jsonl": b"truth"}
        specs = {}
        with ZipFile(self.archive, "w") as archive:
            for name, body in self.files.items():
                member = setup.FILES[name][0]
                archive.writestr(member, body)
                specs[name] = (member, len(body), hashlib.sha256(body).hexdigest())
            archive.writestr("../unexpected.txt", b"unrelated")
        patcher = patch.object(setup, "FILES", specs)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_local_zip_and_offline_rerun(self):
        with patch.object(setup, "urlopen") as fetch:
            setup.install(self.folder, self.archive)
            setup.install(self.folder)
            fetch.assert_not_called()
        self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir()}, self.files)
        self.assertTrue(self.archive.is_file())

    def test_download_is_temporary(self):
        content = self.archive.read_bytes()
        with patch.object(setup, "ARCHIVE_SIZE", len(content)), \
                patch.object(setup, "urlopen", return_value=io.BytesIO(content)):
            setup.install(self.folder)
        self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir()}, self.files)

    def test_bad_checksum_publishes_neither_file(self):
        member, size, _ = setup.FILES["truth.jsonl"]
        setup.FILES["truth.jsonl"] = member, size, "bad"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            setup.install(self.folder, self.archive)
        self.assertFalse(list(self.folder.iterdir()))

    def test_preserves_other_dataset(self):
        self.folder.mkdir()
        path = self.folder / "data.jsonl"
        path.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            setup.install(self.folder, self.archive)
        self.assertEqual(path.read_bytes(), b"other")
