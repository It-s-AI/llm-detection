"""Adapter: the phase-2 PoolStore -> the PoolLike protocol used by the period builder.

A period holds texts of several languages (design 08) when ``configs/period.json`` has ``languages``::

    "languages": {"en": {"share": 0.5, "pool": "pool-full-v2"},
                  "ar": {"share": 0.5, "pool": "pool-ar-v8"}}

Each language has its own pool directory (same schema). ``MultiPool`` splits the period's ``n`` across the
languages by share (largest remainder, ties in ``lang.LANGS`` order), draws each language's slots from its
own pool with the same genre mix (or the language's own ``genre_proportions``; a genre the language's pool
lacks is dropped and the rest renormalized within that language, ``missing="renormalize"``, so the language
split never changes), and draws each language's
human reference from its own pool: a slot, an item and a human text never cross languages. A config without
``languages`` is English only: one ``PoolAdapter``, exactly as before the Arabic track.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from humanizer_eval.lang import LANGS, check_lang
from humanizer_eval.pool.store import PoolStore, Slot

#: the English pool of the server before the Arabic track (scripts' ``--pool`` default)
DEFAULT_POOL = "pool-full-v2"
_SLOT_BASE = ("genre", "cluster_id", "cluster_label", "length_bin", "register")
_SLOT_HAS_LANG = "lang" in Slot._fields  # the pool's Slot carries the language (pool agent, design 08)


def _make_slot(key: tuple, lang: str | None) -> Slot:
    base = tuple(key[: len(_SLOT_BASE)])
    if _SLOT_HAS_LANG:
        return Slot(*base, lang=check_lang(lang)) if lang else Slot(*base)
    return Slot(*base)


class PoolAdapter:
    """One pool. ``lang`` set: every slot and human text it returns is marked with that language (and a pool
    that marks its records with another language is refused); None: the pre-Arabic English adapter."""

    def __init__(self, store: PoolStore, lang: str | None = None):
        self.store = store
        self.lang = check_lang(lang) if lang else None

    @classmethod
    def load(cls, path: Path | str, lang: str | None = None) -> PoolAdapter:
        return cls(PoolStore.load(path), lang)

    def _mark(self, d: dict[str, Any]) -> dict[str, Any]:
        if self.lang is None:
            return d
        own = d.get("lang")  # absent: a pool (or a Slot) from before the lang column
        if own and own != self.lang:
            raise ValueError(f"the pool for {self.lang!r} holds a text of language {own!r}")
        d["lang"] = self.lang
        return d

    def sample_slots(self, n: int, genre_proportions: dict[str, float], seed: int) -> list[dict[str, Any]]:
        total = sum(genre_proportions.values())
        props = {g: v / total for g, v in genre_proportions.items()}
        return [
            self._mark(s._asdict()) for s in self.store.sample_slots(n, props, seed, missing="renormalize")
        ]

    def sample_reference(self, slot_counts: dict[tuple, int], seed: int) -> list[dict[str, Any]]:
        """``slot_counts`` keys: the 5 slot fields, optionally followed by the language."""
        counts: dict[Slot, int] = {}
        for key, k in slot_counts.items():
            lang = key[len(_SLOT_BASE)] if len(key) > len(_SLOT_BASE) else self.lang
            if self.lang is not None and lang not in (None, self.lang):
                raise ValueError(f"a slot of language {lang!r} asked of the {self.lang!r} pool")
            s = _make_slot(key, lang)
            counts[s] = counts.get(s, 0) + k
        refs = self.store.sample_reference(counts, seed)
        return [
            self._mark(
                {
                    "id": r.text_id,
                    "text": r.text,
                    "source_id": r.source_id,
                    "match": r.match,
                    **r.actual._asdict(),
                }
            )
            for r in refs
        ]


def split_by_share(n: int, shares: Mapping[str, float]) -> dict[str, int]:
    """``n`` across languages by the largest-remainder method; ties go to the language first in LANGS."""
    pos = {lang: float(s) for lang, s in shares.items() if s and s > 0}
    total = sum(pos.values())
    if total <= 0:
        raise ValueError("no language has a positive share")
    order = sorted(pos, key=lambda lang: LANGS.index(lang))
    quotas = {lang: n * pos[lang] / total for lang in order}
    out = {lang: math.floor(q) for lang, q in quotas.items()}
    rest = n - sum(out.values())
    for lang in sorted(order, key=lambda lang: (-(quotas[lang] - out[lang]), LANGS.index(lang)))[:rest]:
        out[lang] += 1
    return out


def lang_seed(seed: int, lang: str) -> int:
    """The seed a language's draw uses: English keeps the period's own seed (an English-only period draws
    exactly what it drew before the Arabic track); every other language an independent one derived from it."""
    if lang == "en":
        return seed
    d = hashlib.sha256(f"{seed}|lang:{lang}".encode()).digest()
    return int.from_bytes(d[:8], "big") >> 1


class MultiPool:
    """Several single-language pools behind the PoolLike protocol (see the module docstring)."""

    def __init__(
        self,
        pools: Mapping[str, Any],
        shares: Mapping[str, float],
        genre_proportions: Mapping[str, Mapping[str, float]] | None = None,
    ):
        for lang in [*pools, *shares]:
            check_lang(lang)
        if set(pools) != set(shares):
            raise ValueError(
                f"languages with a pool {sorted(pools)} differ from those with a share {sorted(shares)}"
            )
        self.pools = dict(pools)
        self.shares = {lang: float(shares[lang]) for lang in sorted(shares, key=LANGS.index)}
        self.genre_proportions = {k: dict(v) for k, v in (genre_proportions or {}).items()}

    @property
    def languages(self) -> dict[str, float]:
        return dict(self.shares)

    def subset(self, langs: Any) -> MultiPool:
        """The same pools, shares and genre mixes, restricted to ``langs`` (each draws exactly as it does
        in the full pool: ``lang_seed`` depends on the language only)."""
        keep = [lang for lang in self.shares if lang in set(langs)]
        if not keep:
            raise ValueError(f"none of {sorted(langs)} is a language of this pool")
        return MultiPool({lang: self.pools[lang] for lang in keep}, {lang: self.shares[lang] for lang in keep},
                         {lang: g for lang, g in self.genre_proportions.items() if lang in keep})  # fmt: skip

    def split(self, n: int) -> dict[str, int]:
        return split_by_share(n, self.shares)

    def props(self, lang: str, default: Mapping[str, float]) -> dict[str, float]:
        return dict(self.genre_proportions.get(lang) or default)

    def sample_slots_lang(
        self, lang: str, n: int, genre_proportions: Mapping[str, float], seed: int
    ) -> list[dict[str, Any]]:
        if n <= 0:
            return []
        out = self.pools[lang].sample_slots(n, self.props(lang, genre_proportions), lang_seed(seed, lang))
        for s in out:
            if s.setdefault("lang", lang) != lang:
                raise ValueError(f"the pool for {lang!r} returned a slot of language {s['lang']!r}")
        return out

    def sample_slots(self, n: int, genre_proportions: dict[str, float], seed: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for lang, k in self.split(n).items():
            out += self.sample_slots_lang(lang, k, genre_proportions, seed)
        return out

    def sample_reference(self, slot_counts: dict[tuple, int], seed: int) -> list[dict[str, Any]]:
        """Keys end with the language (``period.build``); each language is drawn from its own pool."""
        by_lang: dict[str, dict[tuple, int]] = defaultdict(dict)
        for key, k in slot_counts.items():
            if len(key) <= len(_SLOT_BASE):
                raise ValueError("a multi-language period needs the language in every slot key")
            by_lang[check_lang(key[len(_SLOT_BASE)])][key] = k
        out: list[dict[str, Any]] = []
        for lang in sorted(by_lang, key=LANGS.index):
            refs = self.pools[lang].sample_reference(by_lang[lang], lang_seed(seed, lang))
            for r in refs:
                if r.setdefault("lang", lang) != lang:
                    raise ValueError(f"the pool for {lang!r} returned a human text of language {r['lang']!r}")
            out += refs
        return out


def languages_of(cfg: Mapping[str, Any] | None) -> dict[str, dict[str, Any]] | None:
    """The ``languages`` section of a period config, checked; None for an English-only config."""
    langs = (cfg or {}).get("languages")
    if not langs:
        return None
    out: dict[str, dict[str, Any]] = {}
    for lang, spec in langs.items():
        check_lang(lang)
        if not isinstance(spec, Mapping) or "pool" not in spec or "share" not in spec:
            raise ValueError(f"languages.{lang}: needs 'share' and 'pool'")
        if float(spec["share"]) < 0:
            raise ValueError(f"languages.{lang}: negative share")
        out[lang] = dict(spec)
    if sum(float(s["share"]) for s in out.values()) <= 0:
        raise ValueError("languages: no positive share")
    return out


def pool_names(cfg: Mapping[str, Any] | None, en_pool: str | None = None) -> dict[str, str]:
    """{lang: pool dir name in var/} of a period config; ``en_pool`` (a script's ``--pool``) replaces the
    English pool's name."""
    langs = languages_of(cfg)
    if langs is None:
        return {"en": en_pool or DEFAULT_POOL}
    out = {lang: str(spec["pool"]) for lang, spec in langs.items()}
    if en_pool and "en" in out:
        out["en"] = en_pool
    return out


def load_pools(cfg: Mapping[str, Any] | None, var: Path | str, en_pool: str | None = None) -> Any:
    """The pool(s) a period config builds from: a plain ``PoolAdapter`` for an English-only config (no
    ``languages``), else a ``MultiPool`` of one pool per language (``var/<pool name>``)."""
    langs = languages_of(cfg)
    names = pool_names(cfg, en_pool)
    if langs is None:
        return PoolAdapter.load(Path(var) / names["en"])
    pools = {}
    for lang in langs:
        p = Path(var) / names[lang]
        if not p.exists():
            raise FileNotFoundError(f"languages.{lang}: pool {p} does not exist")
        pools[lang] = PoolAdapter.load(p, lang)
    gp = {lang: spec["genre_proportions"] for lang, spec in langs.items() if spec.get("genre_proportions")}
    return MultiPool(pools, {lang: float(spec["share"]) for lang, spec in langs.items()}, gp)


def reference_pool_names(
    cfg: Mapping[str, Any] | None, names: str | list[str], var: Path | str | None = None
) -> list[str]:
    """Pool dirs to look human texts up in: ``names`` (a script's ``--pool``, comma-separated) followed by
    every language pool the period config names (an Arabic period's H lives in the Arabic pool). With
    ``var``, a config pool that does not exist there (yet) is left out; ``names`` are kept as given."""
    base = names.split(",") if isinstance(names, str) else list(names)
    extra = list(pool_names(cfg).values()) if languages_of(cfg) else []
    if var is not None:
        extra = [n for n in extra if (Path(var) / n).exists()]
    return list(dict.fromkeys([n for n in [*base, *extra] if n]))


def manifest_pool(cfg: Mapping[str, Any] | None, en_pool: str | None = None) -> str | dict[str, str]:
    """The manifest's ``pool``: the pool's name for an English-only config (as before), else {lang: name}."""
    names = pool_names(cfg, en_pool)
    return names if languages_of(cfg) else names["en"]
