"""Every corpus a production pool streams is read at a pinned commit (docs/pools.md)."""

from __future__ import annotations

import json
from pathlib import Path

from humanizer_eval.pool.revisions import HF_REVISIONS, hf_path, revision
from humanizer_eval.pool.sources import enabled_sources


def test_every_enabled_source_is_pinned():
    for lang in ("en", "ar"):
        for s in enabled_sources(lang=lang):
            if s.prescan:  # read from a local prescan bucket, pinned where the bucket is made
                continue
            assert revision(s.hf_id), f"{lang} source {s.id}: {s.hf_id} has no pinned revision"


def test_pins_are_full_commit_shas():
    for repo, sha in HF_REVISIONS.items():
        assert len(sha) == 40 and int(sha, 16) >= 0, repo


def test_hf_path():
    assert hf_path("arbml/BRAD") == f"datasets/arbml/BRAD@{HF_REVISIONS['arbml/BRAD']}"
    assert hf_path("someone/unpinned") == "datasets/someone/unpinned"
    assert revision("someone/unpinned") is None


def test_period_config_pools_are_documented():
    root = Path(__file__).resolve().parents[2]
    langs = json.loads((root / "configs/period.json").read_text())["languages"]
    doc = (root / "docs/pools.md").read_text()
    for spec in langs.values():
        pool = Path(spec["pool"] if isinstance(spec, dict) else spec).name
        assert f"`{pool}`" in doc, f"{pool} (configs/period.json) has no rebuild recipe in docs/pools.md"
