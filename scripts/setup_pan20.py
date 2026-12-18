"""Install the optional PAN20 large training pairs for the scalability benchmark."""
import argparse
import hashlib
import os
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

STEM = "pan20-authorship-verification-training-large"
URL = f"https://zenodo.org/records/3724096/files/{STEM}.zip?download=1"
ARCHIVE_SIZE = 4_389_876_627
TARGET = Path(__file__).resolve().parents[1] / "data" / "pan_paragraph"
# Member name, uncompressed bytes and SHA-256 from the benchmark corpus.
FILES = {
    "data.jsonl": (f"{STEM}/{STEM}.jsonl", 12_025_198_484,
                   "11c4f1312986bc0e0b4ad8f92e5912c02d9631dfae4761d4449f72a9571e2425"),
    "truth.jsonl": (f"{STEM}/{STEM}-truth.jsonl", 26_375_711,
                    "b7c4d4f04697471a8abc48cd68aa217aa68897e7398b007b7e6c96334f049448"),
}


def verify(source, name, output=None):
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
        if output is not None:
            output.write(chunk)
    if digest.hexdigest() != FILES[name][2]:
        raise ValueError(f"Unexpected SHA-256 for {name}. Check the PAN20 large training set.")
    print("Verified", name, flush=True)


def download(path):
    print("Downloading the 4.4 GB PAN20 archive from Zenodo", flush=True)
    with urlopen(URL, timeout=120) as response, path.open("xb") as output:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            output.write(chunk)
            if output.tell() % (256 * 1024 * 1024) == 0:
                print(f"{output.tell() / ARCHIVE_SIZE:.0%}", flush=True)
    if path.stat().st_size != ARCHIVE_SIZE:
        raise ValueError("Unexpected archive size. Retry or supply the original large ZIP.")


def install(folder, archive=None):
    folder.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in FILES:
        path = folder / name
        if path.exists():
            with path.open("rb") as source:
                verify(source, name)
        else:
            missing.append(name)
    if not missing:
        return

    required = sum(FILES[name][1] for name in missing)
    if archive is None:
        required += ARCHIVE_SIZE
    if disk_usage(folder).free < required:
        raise OSError(f"PAN20 needs at least {required / 1e9:.2f} GB free in {folder}.")

    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        if archive is None:
            archive = stage / f"{STEM}.zip"
            download(archive)
        with ZipFile(archive) as dataset:
            for name in missing:
                member, size, _ = FILES[name]
                if member not in dataset.namelist() or dataset.getinfo(member).file_size != size:
                    raise ValueError(f"Expected {member} from the PAN20 large training ZIP.")
                print("Extracting", name, flush=True)
                with dataset.open(member) as source, (stage / name).open("xb") as output:
                    verify(source, name, output)
        # Publish only verified files, without replacing an existing dataset.
        for name in missing:
            os.link(stage / name, folder / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path,
                        help="Use a local large training ZIP instead of downloading it.")
    args = parser.parse_args()
    try:
        install(TARGET, args.archive)
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"PAN20 setup failed. {error}\nSource: {URL}\n")
    print("PAN20 is ready in", TARGET)
