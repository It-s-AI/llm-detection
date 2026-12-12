"""A period whose part in one language is taken from an earlier, never-started build of the same period.

Why: p4 was built English-only and its texts scored; adding Arabic by rebuilding p4 from scratch would
re-draw every English item (a new commitment, a new seed block, a new seed) and pay again for the English
generation and facts, the human texts' detector scores and the king's rescore. With ``inherit`` the new build
takes the English items and human reference verbatim from the abandoned build and draws only the other
languages from the new seed (``lang_seed(new seed, "ar")``, exactly as a full build draws them).

Counts. The inherited languages keep their built item counts (never halved). Every fresh language together
gets ``round(N_inh * S_fresh / S_inh)`` slots, ``N_inh`` the inherited items, ``S_*`` the summed shares of
``languages`` in the config, split among the fresh languages by share (largest remainder). en 0.5 / ar 0.5
with 484 English items: 484 Arabic slots (top-ups keep the built count at the requested one, as in any
multi-language build). ``n`` of the build is ignored.

Layout. Items and human texts come in the order a full build gives (``LANGS`` order: English, then Arabic).
An inherited item gets the ``lang`` tags a multi-language build sets (``item.lang``, ``item.slot.lang``; a
human text ``lang``) when the old build was English-only; nothing else of it changes (id, text, topic,
generator, facts), so the detector cache (sha256 of the text) and the judge cache answer for it. An
inherited item looks exactly like an English item of a fresh mixed build: only ``lang`` tells the parts
apart, and it tells nothing a miner did not know (every English item is inherited).

Why it is sound (D-57). The commit-reveal exists so that nobody, the owner included, chooses the period's
texts. (1) The inherited part was drawn from the old seed, H(old secret || old block), whose commitment was
published (and notarized) before the old block; its Merkle root is on chain since the old build. It was never
revealed and never evaluated: the old period never started (only the king's run, inside the hardened pod,
saw it, as with every next period). (2) The decision to inherit is made public with the new commitment,
before the new seed block (the schedule record's ``inherits``), so it cannot depend on the new seed. (3) The
new Merkle root covers every item and human id of both languages and is notarized like any other; the
manifest's ``inherited`` names the old commitment, seed block and Merkle root, and the reveal publishes the
old secret too (``inherited.<lang>.secret.hex``): anyone recomputes the old root from the inherited items
(``check_inherited``) and the old commitment from the old secret. The old secret is kept private until then:
with the pools it tells which human texts the old seed drew, i.e. the English H of the new period.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from humanizer_eval.lang import LANGS, check_lang
from humanizer_eval.period.crypto import decrypt_at_rest, encrypt_at_rest, write_private
from humanizer_eval.period.merkle import leaf_hash, merkle_root
from humanizer_eval.period.pool_adapter import split_by_share
from humanizer_eval.period.seed import verify_commitment

#: the king's outputs on the inherited items, from the old period's king run (intake/worker.py replays them)
KING_OUTPUTS = "inherited_king_outputs.enc"
#: the private file next to the secrets that tells the rotation's builder what to inherit (lifecycle.py)
INHERIT_FILE = ".{pid}.inherit.json"


@dataclass
class InheritedPart:
    lang: str
    source: str  # the old period directory
    manifest: dict[str, Any]  # the old manifest
    items: list[dict[str, Any]]  # tagged with ``lang`` as a mixed build tags them
    human_ref: list[dict[str, Any]]  # id + strata (as saved) + lang
    whole: bool  # the old build held this language only: its Merkle root is recomputable from these
    tagged: bool  # the lang tags were added here (removed again to recompute the old root)
    secret_hex: str | None = None
    #: the source build inherited this language itself: its ``inherited.<lang>`` record and old secret
    via: dict[str, Any] | None = None
    via_secret_hex: str | None = None
    #: keep only this many items of the part (a subset drawn with the NEW seed, stratified by genre)
    take: int | None = None
    taken_from: int | None = None  # items in the source part before the subset

    def record(self) -> dict[str, Any]:
        """The manifest's public ``inherited.<lang>``."""
        m = self.manifest
        keep = ("period_id", "commitment", "block", "block_hash", "merkle_root", "n_items", "n_human_ref",
                "config_sha256", "created_at", "cost_usd")  # fmt: skip
        out = {**{k: m.get(k) for k in keep}, "lang_items": len(self.items),
               "lang_human_ref": len(self.human_ref), "whole": self.whole, "lang_tagged": self.tagged}  # fmt: skip
        if self.taken_from is not None:
            out["subset_of"] = self.taken_from  # items drawn by the new seed out of this many
        if self.via:
            out["via"] = self.via  # the source took this language from an earlier build in turn
        return out


def _lang_of(d: Mapping[str, Any]) -> str:
    return d.get("lang") or (d.get("slot") or {}).get("lang") or "en"


def _tag_item(it: dict[str, Any], lang: str) -> dict[str, Any]:
    it = json.loads(json.dumps(it))  # never the caller's dict
    if "lang" not in it:
        it["slot"]["lang"] = it["lang"] = lang  # as build_period sets them (the same key order)
    return it


def _untag_item(it: Mapping[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(it))
    out.pop("lang", None)
    out["slot"].pop("lang", None)
    return out


def load_inherited(src: Path | str, key: bytes, lang: str, *, period_id: str) -> InheritedPart:
    """The ``lang`` part of the built period in ``src``, checked against its own manifest."""
    lang = check_lang(lang)
    src = Path(src)
    m = json.loads((src / "manifest.json").read_text())
    if m.get("period_id") != period_id:
        # items of another period may have been revealed or evaluated: never reused
        raise ValueError(f"{src} holds period {m.get('period_id')!r}, not {period_id!r}")
    via = (m.get("inherited") or {}).get(lang)  # the source took this language from an earlier build
    data = json.loads(decrypt_at_rest(key, (src / "dataset.enc").read_bytes()))
    root = merkle_root([leaf_hash(it) for it in data["items"]]
                       + [leaf_hash({"human_id": h["id"]}) for h in data["human_ref"]])  # fmt: skip
    if root.hex() != m.get("merkle_root"):
        raise ValueError(f"{src}: the dataset does not match the manifest's Merkle root")
    secret_hex = None
    sp = src / "secret.hex"
    if sp.exists():
        secret_hex = sp.read_text().strip()
        if not verify_commitment(m["commitment"], bytes.fromhex(secret_hex)):
            raise ValueError(f"{src}: secret.hex does not match the manifest's commitment")
    tagged = "lang_counts" not in m  # an English-only build: no lang fields yet
    if tagged and lang != "en":
        raise ValueError(f"{src} is an English-only build; it has no {lang!r} part")
    items = [_tag_item(it, lang) for it in data["items"] if _lang_of(it) == lang]
    human = [{**h, "lang": lang} for h in data["human_ref"] if _lang_of(h) == lang]
    if not items:
        raise ValueError(f"{src} has no {lang!r} items")
    whole = len(items) == len(data["items"]) and len(human) == len(data["human_ref"]) and not via
    via_secret = None
    if via:
        vp = src / f"inherited.{lang}.secret.hex"
        via_secret = vp.read_text().strip() if vp.exists() else None
    return InheritedPart(lang, str(src), m, items, human, whole, tagged, secret_hex, via, via_secret)


def _genre(d: Mapping[str, Any]) -> str:
    return str((d.get("slot") or d).get("genre") or "")


def _strata(d: Mapping[str, Any]) -> tuple:
    x = d.get("slot") or d
    return (x.get("genre"), x.get("cluster_id"), x.get("length_bin"), x.get("register"))


def subset_part(part: InheritedPart, n: int, seed: int) -> InheritedPart:
    """``n`` items of ``part`` drawn with ``seed`` (the NEW period's seed: nobody chooses them), stratified by
    genre (largest remainder keeps the part's genre mix), and the human texts matching the kept items'
    strata (genre, cluster, length bin, register; the same genre when a stratum runs out), in the part's
    proportion of human texts to items."""
    import random

    if n >= len(part.items):
        return part
    rng = random.Random(seed)
    by: dict[str, list[dict[str, Any]]] = {}
    for it in part.items:
        by.setdefault(_genre(it), []).append(it)
    total = len(part.items)
    quota = {g: n * len(v) / total for g, v in by.items()}
    take = {g: int(q) for g, q in quota.items()}
    for g in sorted(by, key=lambda g: (-(quota[g] - take[g]), g))[: n - sum(take.values())]:
        take[g] += 1
    keep_ids: set[str] = set()
    for g in sorted(by):
        xs = sorted(by[g], key=lambda it: it["id"])
        rng.shuffle(xs)
        keep_ids |= {it["id"] for it in xs[: take[g]]}
    items = [it for it in part.items if it["id"] in keep_ids]  # the part's own order
    n_h = round(len(part.human_ref) * n / total)
    pool_h = sorted(part.human_ref, key=lambda h: h["id"])
    rng.shuffle(pool_h)
    used: set[str] = set()
    for exact in (True, False):
        for it in items:
            if len(used) >= n_h:
                break
            want = _strata(it) if exact else _genre(it)
            for h in pool_h:
                if h["id"] not in used and (_strata(h) if exact else _genre(h)) == want:
                    used.add(h["id"])
                    break
    human = [h for h in part.human_ref if h["id"] in used]
    return InheritedPart(part.lang, part.source, part.manifest, items, human, False, part.tagged,
                         part.secret_hex, part.via, part.via_secret_hex, n, len(part.items))  # fmt: skip


def fresh_slots(inherited: Mapping[str, int], shares: Mapping[str, float]) -> dict[str, int]:
    """Slots per fresh language (see the module docstring): the inherited counts stay as they are."""
    s_inh = sum(float(shares[lang]) for lang in inherited)
    fresh = {lang: float(s) for lang, s in shares.items() if lang not in inherited and s and s > 0}
    if s_inh <= 0:
        raise ValueError("an inherited language needs a positive share")
    if not fresh:
        return {}
    total = round(sum(inherited.values()) * sum(fresh.values()) / s_inh)
    return {lang: k for lang, k in split_by_share(total, fresh).items() if k}


def build_with_inherited(
    period_id: str,
    secret: bytes,
    block_hash: str,
    pool: Any,
    llm: Any,
    cfg: Any,
    inherit: Mapping[str, InheritedPart],
    **kw: Any,
):
    """``build_period`` with ``inherit``: the inherited parts plus the other languages drawn from this seed."""
    from humanizer_eval.period.build import _result, build_period

    langs = dict(getattr(pool, "languages", None) or {})
    if not langs or not hasattr(pool, "subset"):
        raise ValueError("inheriting a language needs a multi-language config (languages)")
    for lang, part in inherit.items():
        if lang not in langs or part.lang != lang:
            raise ValueError(f"inherited language {lang!r} is not a language of the config")
        if part.manifest.get("period_id") != period_id:
            raise ValueError(
                f"inherited {lang!r} comes from {part.manifest.get('period_id')}, not {period_id}"
            )
    from humanizer_eval.period.seed import derive_seed, subseed

    seed = derive_seed(secret, block_hash)
    inherit = {lang: subset_part(p, p.take, subseed(seed, f"inherit:{lang}")) if p.take else p
               for lang, p in inherit.items()}  # fmt: skip
    want = fresh_slots({lang: len(p.items) for lang, p in inherit.items()}, langs)
    fresh = None
    if want:
        fresh = build_period(period_id, secret, block_hash, pool.subset(want), llm, cfg, sum(want.values()),
                             **kw)  # fmt: skip
    items: list[dict[str, Any]] = []
    human: list[dict[str, Any]] = []
    requested: dict[str, int] = {}
    for lang in sorted(langs, key=LANGS.index):
        if lang in inherit:
            items += inherit[lang].items
            human += inherit[lang].human_ref
            requested[lang] = len(inherit[lang].items)
        elif fresh is not None:
            items += [it for it in fresh.items if it["lang"] == lang]
            human += [h for h in fresh.human_ref if h.get("lang") == lang]
            requested[lang] = int(fresh.manifest["lang_requested"].get(lang, 0))
    inh_items = {it["id"] for p in inherit.values() for it in p.items}
    inh_human = {h["id"] for p in inherit.values() for h in p.human_ref}
    if fresh is not None and (
        inh_items & {it["id"] for it in fresh.items} or inh_human & {h["id"] for h in fresh.human_ref}
    ):
        raise ValueError("an inherited item or human text id collides with a fresh one")
    cost = fresh.cost_usd if fresh is not None else 0.0
    res = _result(period_id, secret, block_hash, cfg, items, human, sum(requested.values()), cost, langs,
                  requested)  # fmt: skip
    res.manifest["inherited"] = {lang: p.record() for lang, p in sorted(inherit.items())}
    return res


def write_inherited_secrets(inherit: Mapping[str, InheritedPart], out_dir: Path | str) -> None:
    """The old secrets next to the new one (mode 600); the reveal publishes them (``inherited.<lang>...``)."""
    for lang, p in inherit.items():
        if p.secret_hex:
            write_private(Path(out_dir) / f"inherited.{lang}.secret.hex", p.secret_hex)
        if p.via_secret_hex:  # the secret of the build the source took this language from
            write_private(Path(out_dir) / f"inherited.{lang}.via.secret.hex", p.via_secret_hex)


def check_inherited(manifest: Mapping[str, Any], items: Sequence[Mapping[str, Any]],
                    human_ref: Sequence[Mapping[str, Any]], root: Path | None = None) -> tuple[list[str], list[str]]:  # fmt: skip
    """For a reveal: every inherited part is exactly what the old build committed to. Returns (ok, failed)."""
    ok: list[str] = []
    bad: list[str] = []
    for lang, rec in (manifest.get("inherited") or {}).items():
        its = [it for it in items if _lang_of(it) == lang]
        hs = [h for h in human_ref if _lang_of(h) == lang]
        if len(its) != rec.get("lang_items") or len(hs) != rec.get("lang_human_ref"):
            bad.append(f"inherited {lang}: counts differ from the manifest")
            continue
        if rec.get("whole"):
            leaves = [leaf_hash(_untag_item(it) if rec.get("lang_tagged") else it) for it in its]
            got = merkle_root(leaves + [leaf_hash({"human_id": h["id"]}) for h in hs]).hex()
            (ok if got == rec.get("merkle_root") else bad).append(
                f"inherited {lang}: the items and human ids recompute the old Merkle root of "
                f"{rec.get('period_id')} ({str(rec.get('merkle_root'))[:12]}...)"
            )
        else:
            ok.append(f"inherited {lang}: old build held other languages too, its root is not recomputed")
        sp = root / f"inherited.{lang}.secret.hex" if root is not None else None
        if sp is not None and sp.exists():
            good = verify_commitment(rec.get("commitment") or "", bytes.fromhex(sp.read_text().strip()))
            (ok if good else bad).append(f"inherited {lang}: H(old secret) equals the old commitment")
    return ok, bad


# --- the king's outputs on the inherited items ---------------------------------------------------------
def collect_king_outputs(state_dir: Path | str, key: bytes, tag: str, ids: Sequence[str]) -> dict[str, Any] | None:  # fmt: skip
    """The old period's king run (``<intake>/periods/<pid>/king_run.<tag>.enc`` and the run it names) cut to
    ``ids``; None when there is none to reuse (no run, or the fixed baseline king, which is never run)."""
    from humanizer_eval.evaluation.context import KingRun
    from humanizer_eval.evaluation.pipeline import SubmissionStore

    state_dir = Path(state_dir)
    kr = KingRun.load(state_dir / f"king_run.{tag}.enc", key)
    if kr is None or not kr.record_id:
        return None
    run = SubmissionStore(state_dir / "submissions", key).load_run(kr.record_id)
    if run is None or run.status != "ok":
        return None
    outs = {i: run.outputs[i] for i in ids if isinstance(run.outputs.get(i), str)}
    return {"submission_id": kr.submission_id, "record_id": kr.record_id, "outputs": outs} if outs else None


def save_king_outputs(period_dir: Path | str, key: bytes, data: Mapping[str, Any]) -> None:
    p = Path(period_dir) / KING_OUTPUTS
    p.write_bytes(encrypt_at_rest(key, json.dumps(dict(data)).encode()))


def load_king_outputs(period_dir: Path | str | None, key: bytes, submission_id: str) -> dict[str, str] | None:
    """The inherited outputs of this king, or None (another king now, or nothing inherited)."""
    if period_dir is None:
        return None
    p = Path(period_dir) / KING_OUTPUTS
    if not p.exists():
        return None
    d = json.loads(decrypt_at_rest(key, p.read_bytes()))
    return dict(d["outputs"]) if d.get("submission_id") == submission_id and d.get("outputs") else None


def inherit_file(periods_dir: Path | str, pid: str) -> Path:
    return Path(periods_dir) / INHERIT_FILE.format(pid=pid)


def read_inherit_file(periods_dir: Path | str, pid: str) -> dict[str, Any] | None:
    p = inherit_file(periods_dir, pid)
    return json.loads(p.read_text()) if p.exists() else None


def resolve_inherit(periods_dir: Path | str, pid: str, key: bytes) -> dict[str, InheritedPart] | None:
    """What the rotation's build of ``pid`` inherits: ``.<pid>.inherit.json`` (written by
    ``Lifecycle.abandon_built``) and the ``inherits`` published with the commitment must agree; neither:
    None (a normal build)."""
    periods_dir = Path(periods_dir)
    f = read_inherit_file(periods_dir, pid)
    sp = periods_dir / "schedule.json"
    rec = (json.loads(sp.read_text()).get("periods") or {}).get(pid) or {} if sp.exists() else {}
    pub = rec.get("inherits")
    if not f and not pub:
        return None
    if (
        not f
        or not pub
        or sorted(pub) != sorted(f["langs"])
        or any(v.get("commitment") != f.get("commitment") for v in pub.values())
    ):
        raise RuntimeError(
            f"{pid}: the inherit file and the 'inherits' published with the commitment disagree"
        )
    src = periods_dir / f["from"]
    parts = {lang: load_inherited(src, key, lang, period_id=pid) for lang in f["langs"]}
    for lang, k in (f.get("take") or {}).items():
        if lang in parts:
            parts[lang].take = int(k)
    for p in parts.values():
        if p.manifest.get("commitment") != f.get("commitment"):
            raise RuntimeError(f"{src} is not the abandoned build named in the inherit file")
    return parts
