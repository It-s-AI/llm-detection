"""Build one period dataset D_t (D-51..D-57).

Flow: seed -> slots (metadata only, from the pool) -> topics (topic model sees only
genre + cluster label) -> AI inputs (generator mix, user-like prompts) -> facts ->
human reference H (same stratum counts) -> Merkle root -> encrypted dataset +
public manifest.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from humanizer_eval.gates.judges import Judge
from humanizer_eval.gates.meaning import extract_facts_v2, prepare_facts
from humanizer_eval.lang import check_lang
from humanizer_eval.period.crypto import encrypt_at_rest
from humanizer_eval.period.generate import GenConfig, generate_input, propose_topics
from humanizer_eval.period.merkle import leaf_hash, merkle_root
from humanizer_eval.period.seed import commitment, derive_seed, subseed


class PoolLike(Protocol):
    def sample_slots(
        self, n: int, genre_proportions: dict[str, float], seed: int
    ) -> list[dict[str, Any]]: ...

    def sample_reference(self, slot_counts: dict[tuple, int], seed: int) -> list[dict[str, Any]]: ...


@dataclass
class PeriodResult:
    manifest: dict[str, Any]
    items: list[dict[str, Any]]
    human_ref: list[dict[str, Any]]
    cost_usd: float


SLOT_FIELDS = ("genre", "cluster_id", "cluster_label", "length_bin", "register")
#: the topic of a slot whose topic requests all failed: the cluster label, for these readers
FALLBACK_AUDIENCE = {"en": "general readers", "ar": "عامة القراء"}


def _slot_key(slot: dict[str, Any], with_lang: bool = False) -> tuple:
    """The stratum a human text is drawn for; a multi-language period adds the language (last)."""
    key = tuple(slot.get(f) for f in SLOT_FIELDS)
    return (*key, slot.get("lang") or "en") if with_lang else key


def _languages(pool: Any) -> dict[str, float] | None:
    """{lang: share} of a multi-language pool (``MultiPool``); None: an English-only period as before."""
    langs = getattr(pool, "languages", None)
    return dict(langs) if langs else None


def _facts_kwargs(fn: Any, lang: str | None) -> dict[str, Any]:
    """``lang=`` for the facts functions once they take it (the gates own them); English-only: nothing."""
    if lang is None:
        return {}
    try:
        return {"lang": lang} if "lang" in inspect.signature(fn).parameters else {}
    except (TypeError, ValueError):
        return {}


def build_period(
    period_id: str,
    secret: bytes,
    block_hash: str,
    pool: PoolLike,
    llm,
    cfg: GenConfig,
    n: int,
    *,
    human_factor: float = 1.0,
    workers: int = 8,
    retry_rounds: int = 3,
    retry_pause_s: float = 60.0,
    topup_rounds: int = 2,
    sleep: Any = time.sleep,
    inherit: Any = None,
) -> PeriodResult:
    """A multi-language pool (``MultiPool``, from ``languages`` in the config) gives each language its share
    of the ``n`` slots; every item, slot and human text then carries ``lang``, and an item whose generation
    or facts failed is generated again for the same slot (``topup_rounds`` times, a fresh generator draw),
    so the final count per language matches its share (S weighs the languages by item counts:
    scoring/metric.py). An English-only pool builds exactly what it built before the Arabic track.

    ``inherit`` ({lang: ``period.inherit.InheritedPart``}, opt-in): those languages are taken verbatim from
    an earlier, never-started build of the same period and only the other languages are drawn with this
    seed; ``n`` is then ignored (period/inherit.py says how the counts are set)."""
    if inherit:
        from humanizer_eval.period.inherit import build_with_inherited

        return build_with_inherited(
            period_id, secret, block_hash, pool, llm, cfg, inherit, human_factor=human_factor,
            workers=workers, retry_rounds=retry_rounds, retry_pause_s=retry_pause_s,
            topup_rounds=topup_rounds, sleep=sleep,
        )  # fmt: skip
    seed = derive_seed(secret, block_hash)
    langs = _languages(pool)
    slots = pool.sample_slots(n, cfg.genre_proportions, subseed(seed, "slots"))
    if langs is not None:
        for s in slots:
            s["lang"] = check_lang(s.get("lang"))

    def lang_of(i: int) -> str | None:
        return slots[i]["lang"] if langs is not None else None

    cost = 0.0
    # topics: one batched request per (language, genre, cluster) group
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(slots):
        groups[(s.get("lang") or "en", s["genre"], s.get("cluster_label", s["genre"]))].append(i)
    topics: dict[int, dict[str, Any]] = {}
    for (lang, genre, label), idx in sorted(groups.items()):
        need = len(idx)
        got: list[dict] = []
        tries = 0
        tag = f"topics:{genre}:{label}" if lang == "en" else f"topics:{lang}:{genre}:{label}"
        kw = {"lang": lang} if lang != "en" else {}
        while len(got) < need and tries < 3:
            batch, c = propose_topics(
                llm,
                cfg.topic_model,
                genre,
                label,
                min(25, need - len(got) + 2),
                subseed(seed, f"{tag}:{tries}"),
                **kw,
            )
            cost += c
            got.extend(batch)
            tries += 1
        fallback = {"topic": label, "audience": FALLBACK_AUDIENCE[lang], "stance": ""}
        for k, i in enumerate(idx):
            topics[i] = got[k % len(got)] if got else dict(fallback)

    # generation (parallel; per-item RNG keeps results independent of scheduling)
    def _gen(job: tuple[int, str]):
        i, tag = job
        item_rng = random.Random(subseed(seed, tag))
        return i, generate_input(llm, item_rng, cfg, slots[i], topics[i])

    with ThreadPoolExecutor(max_workers=workers) as ex:
        gens = dict(ex.map(_gen, [(i, f"item:{i}") for i in range(len(slots))]))
    facts_judge = Judge(cfg.facts_model)
    validators = tuple(Judge(m) for m in cfg.fact_validators)
    if validators and len(validators) != 2:
        raise ValueError("fact_validators must name exactly two models (two judge families)")

    def _facts(i: int):
        g = gens[i]
        if not g.ok:
            return i, None, 0.0, False
        if validators:
            kw = _facts_kwargs(prepare_facts, lang_of(i))
            f, rep = prepare_facts(llm, facts_judge, validators, g.text, **kw)
            c, failed = rep.cost_usd, bool(rep.error)  # an error of a call (429, timeout), not a verdict
        else:
            f, c = extract_facts_v2(llm, facts_judge, g.text, **_facts_kwargs(extract_facts_v2, lang_of(i)))
            failed = f is None
        return i, [x.to_dict() for x in f] if f else None, c, failed

    facts: dict[int, tuple[Any, float]] = {}

    def _facts_rounds(todo: list[int]) -> None:
        for rnd in range(1 + retry_rounds):  # a rate-limited provider must not shrink the period: wait, retry
            if rnd:
                sleep(retry_pause_s * 2 ** (rnd - 1))
            with ThreadPoolExecutor(max_workers=workers) as ex:
                out = list(ex.map(_facts, todo))
            for i, f, c, _ in out:
                facts[i] = (f, facts.get(i, (None, 0.0))[1] + c)
            todo = [i for i, _, _, failed in out if failed]
            if not todo:
                break

    _facts_rounds(list(range(len(slots))))
    if langs is not None:  # the language shares hold exactly: a failed slot is generated again
        for rnd in range(1, topup_rounds + 1):
            failed = [i for i in range(len(slots)) if not gens[i].ok or not facts[i][0]]
            if not failed:
                break
            for i in failed:  # the failed attempt's cost stays in the period's cost
                cost += gens[i].cost_usd + facts[i][1]
                facts[i] = (None, 0.0)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                gens.update(ex.map(_gen, [(i, f"item:{i}:topup:{rnd}") for i in failed]))
            _facts_rounds(failed)
    items = []
    for i, s in enumerate(slots):
        g = gens[i]
        f, c = facts[i]
        cost += g.cost_usd + c
        if not g.ok or not f:
            continue
        item = {
            "id": hashlib.sha256(g.text.encode()).hexdigest()[:16],
            "slot": {k: s.get(k) for k in SLOT_FIELDS},
            "topic": topics[i],
            "generator": {"model": g.model, "provider": g.provider, "template": g.template},
            "target_words": g.target_words,
            "text": g.text,
            "facts": f,
        }
        if langs is not None:
            item["slot"]["lang"] = item["lang"] = s["lang"]
        items.append(item)
    counts = Counter(_slot_key(it["slot"], langs is not None) for it in items)
    want = {k: max(1, round(v * human_factor)) for k, v in counts.items()}
    human_ref = pool.sample_reference(want, subseed(seed, "reference"))
    lang_requested = dict(Counter(s["lang"] for s in slots)) if langs is not None else None
    return _result(period_id, secret, block_hash, cfg, items, human_ref, n, cost, langs, lang_requested)


def _result(
    period_id: str,
    secret: bytes,
    block_hash: str,
    cfg: GenConfig,
    items: list[dict[str, Any]],
    human_ref: list[dict[str, Any]],
    n_requested: int,
    cost: float,
    langs: dict[str, float] | None,
    lang_requested: dict[str, int] | None,
) -> PeriodResult:
    """The Merkle root over every item and human id, and the public manifest."""
    root = merkle_root(
        [leaf_hash(it) for it in items] + [leaf_hash({"human_id": h["id"]}) for h in human_ref]
    )
    manifest = {
        "period_id": period_id,
        "commitment": commitment(secret),
        "block_hash": block_hash,
        "merkle_root": root.hex(),
        "n_items": len(items),
        "n_requested": n_requested,
        "n_human_ref": len(human_ref),
        "genre_counts": dict(Counter(it["slot"]["genre"] for it in items)),
        "generator_counts": dict(Counter(it["generator"]["model"] for it in items)),
        "config_sha256": hashlib.sha256(
            json.dumps(cfg.fingerprint_dict(), sort_keys=True).encode()
        ).hexdigest(),
        "created_at": time.time(),
        "cost_usd": round(cost, 4),
    }
    if langs is not None:
        by_lang: dict[str, Counter] = defaultdict(Counter)
        for it in items:
            by_lang[it["lang"]][it["slot"]["genre"]] += 1
        manifest.update(
            languages=langs,
            lang_requested=lang_requested,
            lang_counts={lang: sum(c.values()) for lang, c in sorted(by_lang.items())},
            genre_counts_by_lang={lang: dict(c) for lang, c in sorted(by_lang.items())},
            human_lang_counts=dict(Counter(h.get("lang", "en") for h in human_ref)),
        )
    return PeriodResult(manifest, items, human_ref, cost)


def save_period(result: PeriodResult, out_dir: Path | str, key: bytes) -> Path:
    """Hidden data is written ONLY encrypted; the manifest (public commitments) in clear."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    human_keys = ("genre", "length_bin", "register", "cluster_id")
    if "lang_counts" in result.manifest:  # a multi-language period: every human text names its language
        human_keys += ("lang",)
    blob = json.dumps(
        {
            "items": result.items,
            "human_ref": [{"id": h["id"], **{k: h.get(k) for k in human_keys}} for h in result.human_ref],
        }
    ).encode()
    (out / "dataset.enc").write_bytes(encrypt_at_rest(key, blob))
    (out / "manifest.json").write_text(json.dumps(result.manifest, indent=1))
    return out
