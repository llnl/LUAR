# Copyright 2023 Lawrence Livermore National Security, LLC and other
# LUAR Project Developers.
#
# SPDX-License-Identifier: Apache-2.0

import json
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from itertools import islice, zip_longest
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

from tqdm import tqdm


def jsonl_records(source):
    offset = 0
    for line_number, line in enumerate(source, start=1):
        if not line.isspace():
            try:
                record = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{source.name}:{line_number}: invalid JSON") from error
            yield offset, record
        offset += len(line)


def gather_author_offsets(data_path, truth_path):
    author_offsets = defaultdict(list)
    seen_data = defaultdict(set)

    with data_path.open("rb") as data_file, truth_path.open("rb") as truth_file, tqdm(
        total=data_path.stat().st_size, desc="Indexing PAN pairs", unit="B", unit_scale=True
    ) as progress:
        for pair_number, (data, truth) in enumerate(
            zip_longest(jsonl_records(data_file), jsonl_records(truth_file)), start=1
        ):
            if data is None or truth is None:
                raise ValueError("PAN data and truth files have different numbers of records")

            offset, pair = data
            _, label = truth
            if pair.get("id") != label.get("id"):
                raise ValueError(f"PAN data and truth IDs differ at record {pair_number}")

            # Keep compact fingerprints instead of retaining the stories used for deduplication.
            left, right = (
                sha256(text.encode("utf-8", errors="surrogatepass")).digest()
                for text in pair["pair"]
            )
            for side, (author, fingerprint) in enumerate(zip(label["authors"], (left, right))):
                if fingerprint not in seen_data[author]:
                    author_offsets[author].append((offset, side))
                    # Preserve the original pairing rule, which marks the second text as seen.
                    seen_data[author].add(right)
            progress.update(data_file.tell() - progress.n)

    return author_offsets


def initialize_worker(data_path):
    from spacy.lang.en import English

    global worker_data, nlp
    worker_data = data_path.open("rb")
    nlp = English()
    nlp.add_pipe("sentencizer")


def read_story(offset, side):
    worker_data.seek(offset)
    pair = json.loads(worker_data.readline())
    return pair["pair"][side], pair["fandoms"][side]


def paragraph_split(text, topic):
    """Split a story into groups of eight sentences."""
    nlp.max_length = max(nlp.max_length, len(text))
    sentences = [str(sentence) for sentence in nlp(text).sents]
    paragraph_length = 8
    paragraphs = [
        " ".join(sentences[index:index + paragraph_length])
        for index in range(0, len(sentences), paragraph_length)
    ]
    return {"syms": paragraphs, "topic": [topic] * len(paragraphs)}


def process_author(author):
    author_id, offsets = author
    stories = (read_story(offset, side) for offset, side in offsets)

    if len(offsets) == 2:
        query, target = (paragraph_split(text, topic) for text, topic in stories)
        query["author_id"] = author_id
        target["author_id"] = author_id
        return (("queries_raw.jsonl", query), ("targets_raw.jsonl", target))

    row = {"syms": [], "topic": [], "author_id": author_id}
    for text, topic in stories:
        split = paragraph_split(text, topic)
        row["syms"].extend(split["syms"])
        row["topic"].extend(split["topic"])
    return (("train_raw.jsonl", row),)


def main():
    parser = ArgumentParser()
    parser.add_argument("data_path", type=Path, help="Path to the PAN AV data.jsonl file.")
    parser.add_argument("truth_path", type=Path, help="Path to the PAN AV truth.jsonl file.")
    parser.add_argument("--num_workers", type=int, default=40, help="Number of worker processes.")
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error("--num_workers must be positive")

    author_offsets = gather_author_offsets(args.data_path, args.truth_path)
    authors = enumerate(author_offsets.values())
    output_dir = Path("data/pan_paragraph")
    output_dir.mkdir(parents=True, exist_ok=True)
    filenames = ("train_raw.jsonl", "queries_raw.jsonl", "targets_raw.jsonl")

    with TemporaryDirectory(prefix=".pan-preprocess-", dir=output_dir) as temporary_dir:
        staging_dir = Path(temporary_dir)
        with ExitStack() as stack:
            outputs = {
                name: stack.enter_context((staging_dir / name).open("w", encoding="utf-8"))
                for name in filenames
            }
            pool = stack.enter_context(
                Pool(args.num_workers, initializer=initialize_worker, initargs=(args.data_path,))
            )
            progress = stack.enter_context(
                tqdm(total=len(author_offsets), desc="Preparing authors", unit="author")
            )
            # Bound the number of results that workers can queue ahead of the writer.
            while batch := list(islice(authors, args.num_workers * 4)):
                for rows in pool.imap(process_author, batch):
                    for filename, row in rows:
                        outputs[filename].write(json.dumps(row) + "\n")
                    progress.update()

        for name in filenames:
            (staging_dir / name).replace(output_dir / name)


if __name__ == "__main__":
    main()
