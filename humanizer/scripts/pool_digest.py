"""Fingerprints of a built pool, to check a rebuild against the published values.

    uv run python scripts/pool_digest.py var/pool-ar-v8

prints the number of texts and two hashes:

* ``content_sha256`` — over the sorted ``text_id`` + public metadata lines (``store.content_sha256``; the
  value the builder writes into ``manifest.json``);
* ``text_sha256`` — over the sorted lines ``<text_id>\\t<sha256 of the text, UTF-8>``: the texts themselves.

Equal values mean the same texts with the same ids, genres, clusters, length bins and registers. The pool's
parquet bytes are not compared (they depend on the pyarrow version).
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from humanizer_eval.pool.store import POOL_FILE, content_sha256, with_defaults


def digest(pool_dir: Path) -> dict:
    import pyarrow.parquet as pq

    rows = [with_defaults(r) for r in pq.read_table(pool_dir / POOL_FILE).to_pylist()]
    lines = sorted(f"{r['text_id']}\t{hashlib.sha256(r['text'].encode('utf-8')).hexdigest()}" for r in rows)
    h = hashlib.sha256()
    for ln in lines:
        h.update(ln.encode("utf-8") + b"\n")
    return {
        "n_texts": len(rows),
        "content_sha256": content_sha256(rows),
        "text_sha256": h.hexdigest(),
        "by_genre": dict(sorted(Counter(r["genre"] for r in rows).items())),
        "by_source": dict(sorted(Counter(r["source_id"] for r in rows).items())),
    }


def main() -> None:
    for p in sys.argv[1:] or ["."]:
        print(json.dumps({"pool": Path(p).name, **digest(Path(p))}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
