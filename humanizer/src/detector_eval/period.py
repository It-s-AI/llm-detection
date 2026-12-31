"""A detector-competition period from the builder's rows (detector-spec DD-10..DD-14).

``assemble`` shuffles the rows with the period's seed and gives each an id. What a detector sees is
``items.jsonl`` (``{"id", "text"}``: the augmented text, as the validator sends it); what scores it is the
gold (per-word labels of the augmented text, the text's label, and where it came from: model, tier,
mode, data source), kept encrypted at rest (``gold.enc``) until the period is revealed. ``manifest.json``
holds the counts and the sha256 of both files' plaintext: notarized on chain before the first evaluation
(``detector_eval/commitments.py``, DD-17), so the revealed period can be checked against it.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from humanizer_eval.period.crypto import decrypt_at_rest, encrypt_at_rest, write_private


def _jsonl(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()


def lines(s: str) -> list[str]:
    """JSONL lines split on ``\\n`` only: ``str.splitlines`` also splits on U+2028/U+2029/U+0085 and other
    characters that ``json.dumps(ensure_ascii=False)`` leaves raw inside a text."""
    return s.split("\n")


def assemble(rows: list[dict[str, Any]], *, seed: int, period_id: str, tiers: dict[str, str] | None = None
             ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:  # fmt: skip
    """``tiers``: model name -> proprietary tier (frontier/mid/cheap); open-source models get ``open_source``."""
    tiers = tiers or {}
    good = [
        r
        for r in rows
        if r.get("text_auged") and len(r["text_auged"].split()) == len(r["auged_segmentation_labels"])
    ]
    rnd = random.Random(seed)
    rnd.shuffle(good)
    items, gold = [], []
    for k, r in enumerate(good):
        tid = f"{period_id}-{k:05d}"
        items.append({"id": tid, "text": r["text_auged"]})
        model = r.get("model_name")
        gold.append({"id": tid, "label": bool(r["label"]), "labels": [int(x) for x in r["auged_segmentation_labels"]],
                     "model": model, "tier": "human" if not r["label"] else tiers.get(model, "open_source"),
                     "mode": r.get("mode"), "data_source": r.get("data_source"),
                     "augmentations": r.get("augmentations", [])})  # fmt: skip
    manifest = {
        "period_id": period_id,
        "n_texts": len(items),
        "n_dropped": len(rows) - len(good),
        "by_tier": dict(Counter(g["tier"] for g in gold)),
        "by_mode": dict(Counter(g["mode"] for g in gold)),
        "n_words": sum(len(g["labels"]) for g in gold),
        "items_sha256": hashlib.sha256(_jsonl(items)).hexdigest(),
        "gold_sha256": hashlib.sha256(_jsonl(gold)).hexdigest(),
    }
    return items, gold, manifest


def write(out: Path, items, gold, manifest, key: bytes) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_private(out / "items.enc", encrypt_at_rest(key, _jsonl(items)))
    write_private(out / "gold.enc", encrypt_at_rest(key, _jsonl(gold)))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


def load(out: Path, key: bytes) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    items = [
        json.loads(x)
        for x in lines(decrypt_at_rest(key, (out / "items.enc").read_bytes()).decode())
        if x
    ]
    gold = [
        json.loads(x)
        for x in lines(decrypt_at_rest(key, (out / "gold.enc").read_bytes()).decode())
        if x
    ]
    return items, {g["id"]: g for g in gold}


def builder_rows(d: Path, key: bytes) -> str:
    """The builder's rows of period dir ``d``, whole: the encrypted copy ``assemble`` left (``rows.jsonl.enc``)
    plus any rows a resumed build added in plaintext (``rows.jsonl``), the encrypted rows not repeated. Lines that
    are not JSON (a row cut off by a killed generator) are dropped. A resumed build and ``assemble`` both read
    this, so a build resumed after an ``assemble`` neither pays for the rows again nor loses them."""
    plain, enc = d / "rows.jsonl", d / "rows.jsonl.enc"
    old = lines(decrypt_at_rest(key, enc.read_bytes()).decode()) if enc.exists() else []
    seen = set(old)  # a resumed build's plaintext starts with the encrypted rows (restored from them)
    new = [x for x in lines(plain.read_text()) if x not in seen] if plain.exists() else []
    out = []
    for x in old + new:
        if not x.strip():
            continue
        try:
            json.loads(x)
        except ValueError:
            continue
        out.append(x + "\n")
    return "".join(out)
