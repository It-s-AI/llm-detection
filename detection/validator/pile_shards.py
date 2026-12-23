"""Pile documents sampled uniformly from whole shards (the detector competition's period builder).

The validator's online stream (``PileDataset``) reads the Pile from the head of a shard (a 100k-document
shuffle buffer): a period built that way has its human texts among the first few hundred thousand
documents of some shard, so anyone with an n-gram index of the shard heads can look a text up and label it
human. The period builder instead downloads ``n_shards`` whole shards, chosen by the period's seed (a period
is reproducible), and draws its documents uniformly at random from everything in them (reservoir sampling
over all their lines), never from the head. The documents follow from the seed: it must stay secret until
the period's reveal (it comes from the period's on-chain commitment: humanizer/src/detector_eval/commitments.py).

monology/pile-uncopyrighted has 30 shards of ~11.15 GB (zstd jsonl, 2026-12-18): 2 shards (the default)
are ~22.3 GB to download per period, ~12M documents to sample from.

This module needs only the standard library, ``zstandard`` and (to download) ``huggingface_hub``.
"""

from __future__ import annotations

import io
import json
import logging
import os
import random
import threading
import time
from collections.abc import Callable, Iterable, Iterator

log = logging.getLogger(__name__)

PILE_REPO = "monology/pile-uncopyrighted"
PILE_N_SHARDS = 30
PILE_SHARD_GB = 11.15
DEFAULT_SHARDS = 2


def shard_names(seed: int, n_shards: int = DEFAULT_SHARDS, total: int = PILE_N_SHARDS) -> list[str]:
    """The shards of a period: ``n_shards`` distinct ones of ``total``, chosen by the seed alone."""
    if not 1 <= n_shards <= total:
        raise ValueError(f"n_shards must be in 1..{total}")
    rng = random.Random(f"pile-shards:{seed}")  # reproducible by design: the seed is secret
    return [f"train/{i:02d}.jsonl.zst" for i in sorted(rng.sample(range(total), n_shards))]


def iter_lines(path: str) -> Iterator[bytes]:
    """The non-empty lines of a ``.jsonl.zst`` (or plain ``.jsonl``) file."""
    with open(path, "rb") as f:
        if path.endswith(".zst"):
            import zstandard

            dec = zstandard.ZstdDecompressor(max_window_size=2**31)
            reader = dec.stream_reader(f, read_across_frames=True)
            stream = io.BufferedReader(reader, buffer_size=1 << 20)
        else:
            stream = f
        for line in stream:
            if line.strip():
                yield line


def reservoir(lines: Iterable[bytes], k: int, rng: random.Random) -> tuple[list[bytes], int]:
    """A uniform sample of ``k`` of ``lines`` (all if fewer), in random order; and how many lines there were."""
    out: list[bytes] = []
    n = 0
    for n, line in enumerate(lines, 1):
        if n <= k:
            out.append(line)
        else:
            j = rng.randrange(n)
            if j < k:
                out[j] = line
    rng.shuffle(out)
    return out, n


def hf_download(name: str, cache_dir: str, tries: int = 5) -> str:
    """One shard from the Hugging Face hub into ``cache_dir`` (a few tries: pods lose their network at times)."""
    from huggingface_hub import hf_hub_download

    for k in range(tries):
        try:
            return hf_hub_download(PILE_REPO, name, repo_type="dataset", local_dir=cache_dir)
        except Exception as e:  # network errors of every kind: retried
            if k == tries - 1:
                raise
            log.warning("download of %s failed (%s), retrying", name, e)
            time.sleep(30 * (k + 1))
    raise AssertionError("unreachable")


class PileShardPool:
    """Documents drawn uniformly from the period's shards, each handed out once (thread-safe).

    ``n_docs`` documents are sampled per pass; a pool that runs out takes a fresh pass (another seed); ``salt``
    changes the draw but not the shards (a resumed build draws other documents from the same shards).
    """

    def __init__(self, seed: int, n_docs: int, cache_dir: str, n_shards: int = DEFAULT_SHARDS, salt: int = 0,
                 download: Callable[[str, str], str] = hf_download, total: int = PILE_N_SHARDS):  # fmt: skip
        self.seed, self.n_docs, self.salt = seed, int(n_docs), salt
        self.names = shard_names(seed, n_shards, total)
        os.makedirs(cache_dir, exist_ok=True)
        log.info("Pile shards of seed %s: %s (~%.1f GB)", seed, self.names, len(self.names) * PILE_SHARD_GB)
        self.paths = [download(n, cache_dir) for n in self.names]
        self.passes = 0
        self.n_lines = 0
        self._docs: list[bytes] = []
        self._lock = threading.Lock()

    def _refill(self) -> None:
        rng = random.Random(f"pile-docs:{self.seed}:{self.salt}:{self.passes}")
        self.passes += 1
        lines = (line for p in self.paths for line in iter_lines(p))
        docs, self.n_lines = reservoir(lines, self.n_docs, rng)
        if not docs:
            raise RuntimeError(f"no documents in {self.paths}")
        log.info("Pile pass %d: %d of %d documents", self.passes, len(docs), self.n_lines)
        self._docs = docs[::-1]  # pop() from the end hands them out in the sampled order

    def take(self) -> dict:
        with self._lock:
            while True:
                if not self._docs:
                    self._refill()
                try:
                    el = json.loads(self._docs.pop())
                except ValueError:
                    continue
                if isinstance(el, dict) and isinstance(el.get("text"), str):
                    return el

    def __iter__(self) -> Iterator[dict]:
        while True:
            yield self.take()
