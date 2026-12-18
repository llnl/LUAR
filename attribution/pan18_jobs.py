"""PAN18 import into the active collection."""
from collections import defaultdict
from io import BytesIO

from .core import Conflict, fingerprint
from .jobs import remaining
from .pan18 import load_catalog


def resolve_names(catalog, works):
    """Reuse manual labels only when all their texts identify one archive author."""
    existing = defaultdict(set)
    for digest, (author, _) in works.items():
        existing[author].add(digest)

    names = {}
    for key, texts in catalog.references.items():
        hashes = {fingerprint(text) for text in texts + catalog.unknowns[key]}
        matches = {works[h][0] for h in hashes if h in works}
        if len(matches) > 1:
            raise Conflict(f"Works for {key} are registered under multiple names")
        name = next(iter(matches), key)
        if (existing[name] - hashes or (name != key and key in existing)
                or name in names.values()):
            raise Conflict(f"Ambiguous PAN18 author mapping for {key}")
        names[key] = str(name)
    return names


def import_pan18(jobs, archive, language, split, include_unknown, job_id, deadline):
    catalog = load_catalog(BytesIO(archive), language, split)
    library = jobs.library

    def progress(done, total):
        remaining(deadline)
        jobs.progress(job_id, processed=done, pending_at_start=total)

    with library.lock:
        names = resolve_names(catalog, library.works)
        groups = {names[key]: texts + (catalog.unknowns[key] if include_unknown else [])
                  for key, texts in catalog.references.items()}
        before = len(library.profiles)
        result = library.add_many(groups, progress=progress)
        return dict(**result, authors_in_archive=len(groups),
                    authors_added=len(library.profiles) - before,
                    total_authors=len(library.profiles), total_works=len(library.works),
                    references=sum(map(len, catalog.references.values())),
                    unknowns=sum(map(len, catalog.unknowns.values())),
                    aliases={alias: names[key] for alias, key in catalog.aliases.items()})
