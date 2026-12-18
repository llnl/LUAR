"""Download, clean and verify the selected Project Gutenberg fiction corpus."""
import argparse
import csv
import hashlib
import io
import os
import re
import time
from collections import Counter
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "gutenberg"
SELECTION = ROOT / "datasets" / "gutenberg.csv"
# Official mirrors of the generated UTF-8 collection, not the public web interface.
MIRRORS = ("https://mirror.cs.odu.edu/gutenberg-epub", "https://gutenberg.pglaf.org/cache/epub")
MAX_BYTES = 8 * 1024 * 1024
MIN_WORDS = 10_000
BYLINES = {"Mary Elizabeth Braddon": "M. E. Braddon", "Margaret Oliphant": "Mrs. Oliphant"}
# Captions can contain nested [copyright] or [music score] annotations.
CAPTION = re.compile(r"\[(?:Ill+ustration|Picture)\b(?:[^\[\]]|\[[^\[\]]*\])*\]", re.I)
# Two editorial insertions in the narrative, separate from the author's own notes.
INSERTIONS = {
    "94": r"\[See “The Barrel Organ by Alfred Noyes\. Ed\.\] \[I have placed it at the\nend for your convenience\]",
    "432": r"\[Note: In the 1909 New York Edition [^\]]*electronic text\]",
}


def load_selection(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        books = list(csv.DictReader(stream))
    counts = Counter(book["author"] for book in books)
    if len(counts) != 20 or set(counts.values()) != {7}:
        raise ValueError("Expected 20 authors with seven works each")
    for field in ("gutenberg_id", "title", "body_sha256"):
        values = {book[field].strip().casefold() for book in books}
        if "" in values or len(values) != len(books):
            raise ValueError(f"Missing or duplicate {field}")
    for book in books:
        if not (re.fullmatch(r"[1-9][0-9]*", book["gutenberg_id"])
                and re.fullmatch(r"[A-Za-z][A-Za-z .'-]*[A-Za-z]", book["author"])
                and re.fullmatch(r"[0-9a-f]{64}", book["body_sha256"])):
            raise ValueError(f"Invalid selection entry for {book['title']}")
    return books


def clean_book(book, data):
    """Check the edition before applying reviewed, one-based inclusive line ranges."""
    text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    header, start, rest = text.partition("*** START OF THE PROJECT GUTENBERG EBOOK ")
    content, end, _ = rest.partition("*** END OF THE PROJECT GUTENBERG EBOOK ")
    if not start or not end:
        raise ValueError("Missing Gutenberg start or end marker")
    book_id = book["gutenberg_id"]
    author = BYLINES.get(book["author"], book["author"])
    if not re.search(rf"(?i)\[ebook #{book_id}\]", header):
        raise ValueError("Wrong Gutenberg ID")
    if not re.search(r"(?im)^Language: English *$", header):
        raise ValueError("Expected English text")
    if not re.search(rf"(?im)^(?:Author|Creator): {re.escape(author)} *$", header):
        raise ValueError("Unexpected author")
    title = re.search(r"(?m)^Title: (.+)$", header)
    if not title or not book["title"].casefold().startswith(title[1].strip().casefold()):
        raise ValueError("Unexpected title")

    # Ignore changes to the licence, release date, line endings and trailing spaces.
    lines = [line.rstrip() for line in content.splitlines()[1:]]
    body = "\n".join(lines).strip("\n")
    if hashlib.sha256(body.encode()).hexdigest() != book["body_sha256"]:
        raise ValueError("Edition differs from the reviewed text. Check the source and line ranges.")
    lines = body.split("\n")
    first, last = int(book["first_line"]), int(book["last_line"])
    if not 1 <= first < last <= len(lines) or not lines[first - 1] or not lines[last - 1]:
        raise ValueError("Invalid narrative boundaries")
    story = "\n".join(lines[first - 1:last])
    if book_id in INSERTIONS:
        story, removed = re.subn(INSERTIONS[book_id], "", story)
        if removed != 1:
            raise ValueError("Expected one editorial insertion")
    if book_id == "8954":
        story = story.replace("\x97", "—")  # Misencoded em dashes in Lady Audley's Secret.
    story = CAPTION.sub("", story)
    story = re.sub(r"\n(?:[ \t]*\n)+", "\n\n", story).strip() + "\n"
    if re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ufffd]", story):
        raise ValueError("Unexpected control or replacement character")
    if re.search(r"project gutenberg|gutenberg\.org|\[(?:ill+ustration|picture)\b|"
                 r"transcriber['’]s notes?|^\s*table of contents\s*$", story, re.I | re.M):
        raise ValueError("Unremoved editorial material")
    if len(story.split()) < MIN_WORDS:
        raise ValueError("Fewer than 10,000 words after cleaning")
    return story


def download(book):
    book_id = book["gutenberg_id"]
    for attempt in range(3):
        base = MIRRORS[attempt % len(MIRRORS)]
        url = f"{base}/{book_id}/pg{book_id}.txt"
        try:
            request = Request(url, headers={"User-Agent": "LUAR-AuthorAttribution/1.0"})
            with urlopen(request, timeout=45) as response:
                data = response.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError("Source file exceeds 8 MiB")
            return data, clean_book(book, data)
        except (OSError, HTTPException, ValueError) as error:
            if isinstance(error, HTTPError) and error.code in (403, 429):
                raise
            if attempt == 2:
                raise
            print(f"{url}: {error}. Retrying...", flush=True)
            time.sleep(2 ** attempt)


def publish(path, data):
    """Create a complete file without replacing an existing local edit."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Local file differs. Move it aside before retrying: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        staged.write_bytes(data)
        os.link(staged, path)


def prepare(folder=TARGET, selection=SELECTION, *, offline=False):
    books = load_selection(selection)
    seen = {}
    records = []
    downloaded = 0
    for index, book in enumerate(books, 1):
        book_id = book["gutenberg_id"]
        raw = folder / "raw" / f"{book_id}.txt"
        clean = folder / "clean" / book["author"] / raw.name
        try:
            if raw.is_file():
                story = clean_book(book, raw.read_bytes())
            elif offline:
                raise ValueError(f"Missing offline source {raw}")
            else:
                if downloaded:
                    time.sleep(1)
                data, story = download(book)
                publish(raw, data)
                downloaded += 1
            words = story.split()
            digest = hashlib.sha256(" ".join(words).encode()).hexdigest()
            if digest in seen:
                raise ValueError(f"Duplicate of Gutenberg #{seen[digest]}")
            seen[digest] = book_id
            content = story.encode("utf-8")
            publish(clean, content)
        except (OSError, HTTPException, ValueError) as error:
            raise ValueError(f"#{book_id} {book['title']}: {error}") from error
        records.append(dict(gutenberg_id=book_id, author=book["author"], title=book["title"],
                            url=f"https://www.gutenberg.org/ebooks/{book_id}", language="en",
                            path=clean.relative_to(folder).as_posix(), words=len(words),
                            bytes=len(content), sha256=hashlib.sha256(content).hexdigest()))
        if index % 10 == 0:
            print(f"Verified {index}/{len(books)} works", flush=True)

    # Publish the inventory only after every selected work has passed validation.
    report = io.StringIO(newline="")
    writer = csv.DictWriter(report, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    publish(folder / "manifest.csv", report.getvalue().encode("utf-8"))
    print(f"Verified works: {len(records)}. Authors: {len({r['author'] for r in records})}. "
          f"Downloaded: {downloaded}.")
    print("Corpus manifest:", folder / "manifest.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use only cached raw files.")
    args = parser.parse_args()
    try:
        prepare(offline=args.offline)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.exit(1, f"Gutenberg setup failed. {error}\n")
