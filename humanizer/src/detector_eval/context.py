"""The current period of the detector competition, as the intake and the worker see it.

A period directory (``detector_eval/period.py``: ``items.enc``, ``gold.enc``, ``manifest.json``) is loaded
into a ``DetectorPeriod``. It offers what ``IntakeService`` reads from a humanizer ``PeriodContext``
(``period_id``, ``n``, ``detectors``, ``input_words()``), so the same intake serves both competitions; the
quote of the detector card has no per-word lines, so the word counts only fill the interface.

The current period is the one named in ``<periods>/CURRENT`` (one line, the period id), as the humanizer's.
"""

from __future__ import annotations

import contextlib
import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from detector_eval.period import load


@dataclass
class DetectorPeriod:
    period_id: str
    items: list[dict[str, Any]]
    gold: dict[str, dict[str, Any]]
    seed: int
    dir: Path | None = None
    detectors: tuple[str, ...] = ()  # no paid detectors in this competition (IntakeService reads it)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.items)

    @property
    def h_id(self) -> str:
        """Fingerprint of the texts: a king run made on other texts is never reused."""
        h = hashlib.sha256()
        for it in self.items:
            h.update(it["id"].encode())
            h.update(b"\0")
            h.update(it["text"].encode())
            h.update(b"\0")
        return h.hexdigest()[:16]

    def input_words(self) -> list[int]:
        return [len(it["text"].split()) for it in self.items]


def period_seed(period_id: str) -> int:
    """The crown's bootstrap seed, fixed by the period (anyone can recompute the verdict after the reveal)."""
    return int(hashlib.sha256(f"sn32-detector/{period_id}".encode()).hexdigest()[:8], 16)


class NotNotarized(RuntimeError):
    """A period whose seed commitment and manifest are not both on chain (DD-17): not served in prod."""


def load_period(pdir: Path, key: bytes, *, require_notarized: bool = False) -> DetectorPeriod:
    if require_notarized:
        from detector_eval.commitments import is_notarized

        if not is_notarized(pdir):
            raise NotNotarized(f"period {Path(pdir).name}: its commitment and manifest are not both on chain")
    items, gold = load(pdir, key)
    return DetectorPeriod(pdir.name, items, gold, period_seed(pdir.name), dir=pdir)


SERVED = "served"  # in a period dir: it has been the current period (only then can it be revealed)
REVEALED = "revealed"  # in a period dir: its gold is public; it is never served again


class CurrentDetectorPeriod:
    """``<periods>/CURRENT`` -> the loaded period, reloaded when the name changes."""

    def __init__(self, periods: Path, key: bytes,
                 loader: Callable[[Path, bytes], DetectorPeriod] = load_period):  # fmt: skip
        self.periods = Path(periods)
        self.key = key
        self.loader = loader
        self._cache: dict[str, DetectorPeriod] = {}
        self._lock = threading.Lock()

    def _get(self, pid: str) -> DetectorPeriod:
        with self._lock:
            if pid not in self._cache:
                self._cache = {pid: self.loader(self.periods / pid, self.key), **self._cache}
                for old in list(self._cache)[2:]:  # the current and the previous period stay loaded
                    del self._cache[old]
            return self._cache[pid]

    def _current(self) -> str:
        return (self.periods / "CURRENT").read_text().strip()

    def __call__(self) -> DetectorPeriod:
        pid = self._current()
        if not pid or "/" in pid or pid.startswith("."):
            raise RuntimeError("periods/CURRENT must name a period directory")
        pdir = self.periods / pid
        if (pdir / REVEALED).exists():
            raise RuntimeError(f"period {pid} was revealed: its answers are public, it cannot be served")
        ctx = self._get(pid)
        if not (pdir / SERVED).exists():
            with contextlib.suppress(OSError):
                (pdir / SERVED).write_text(f"{time.time():.0f}\n")
        return ctx


class FixedDetectorPeriod(CurrentDetectorPeriod):
    """One named period served whatever ``CURRENT`` says (an owner's pin), with the same checks: never a
    revealed period, and marked served."""

    def __init__(self, periods: Path, pid: str, key: bytes,
                 loader: Callable[[Path, bytes], DetectorPeriod] = load_period):  # fmt: skip
        super().__init__(periods, key, loader)
        self.pid = pid

    def _current(self) -> str:
        return self.pid
