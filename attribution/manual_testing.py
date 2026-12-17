"""Export the official PAN18 bundle into per-author folders for manual API tests."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from .core import fingerprint
from .download import PAN18_HASH
from .pan18 import load_catalog


def export_pan18(archive, destination):
    data = archive.read_bytes()
    if sha256(data).hexdigest() != PAN18_HASH:
        raise ValueError("Expected the official PAN18 ZIP from Zenodo record 3737849")
    catalog = load_catalog(BytesIO(data), language="all")
    counts = {"train": 0, "test": 0}
    for role, groups in (("train", catalog.references), ("test", catalog.unknowns)):
        for author, texts in groups.items():
            folder = destination / author.replace(":", "-") / role
            folder.mkdir(parents=True, exist_ok=True)
            for text in texts:
                path = folder / catalog.filenames[fingerprint(text)]
                content = text.encode("utf-8")
                try:
                    with path.open("xb") as stream:
                        stream.write(content)
                except FileExistsError:
                    if path.read_bytes() != content:
                        raise FileExistsError(f"Refusing to overwrite modified file: {path}") from None
                counts[role] += 1
    return len(catalog.references), counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/pan18.zip"))
    args = parser.parse_args()
    destination = Path("data/manual-testing/pan18")
    try:
        authors, counts = export_pan18(args.archive, destination)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{destination}: {authors} authors, {counts['train']} train texts, {counts['test']} test texts")
