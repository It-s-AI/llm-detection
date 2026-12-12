import itertools
from collections import Counter

import pytest

from humanizer_eval.pool.metadata import PUBLIC_FIELDS, text_id
from humanizer_eval.pool.store import (
    SLOT_FIELDS,
    PoolStore,
    ReferenceText,
    Slot,
    allocate,
    content_sha256,
    sample_reference,
    sample_slots,
    slot_of,
    with_defaults,
    write_pool,
)


def make_pool(per_stratum=6, genres=("essay", "news", "review")):
    rows = []
    for g, c, b, r in itertools.product(genres, range(3), ("150-199", "200-249"), ("formal", "informal")):
        for i in range(per_stratum + c):  # uneven strata sizes
            text = f"{g} cluster {c} bin {b} {r} text number {i}"
            rows.append(
                {
                    "text_id": text_id(text),
                    "text": text,
                    "genre": g,
                    "source_id": f"src_{g}",
                    "source_doc_id": str(i),
                    "word_count": 180 if b == "150-199" else 220,
                    "length_bin": b,
                    "register": r,
                    "register_score": 1.0 if r == "informal" else -1.0,
                    "date": "",
                    "date_evidence": "dataset",
                    "cluster_id": f"{g}.c{c:02d}",
                    "cluster_label": f"topic, words, {'abc'[c]}",
                }
            )
    return rows


PROPS = {"essay": 0.5, "news": 0.3, "review": 0.2}


# --------------------------------------------------------------------------- allocation
def test_allocate_largest_remainder():
    assert allocate(10, {"a": 0.5, "b": 0.3, "c": 0.2}, "abc") == {"a": 5, "b": 3, "c": 2}
    out = allocate(7, {"a": 1, "b": 1, "c": 1}, "abc")
    assert sum(out.values()) == 7 and out == {"a": 3, "b": 2, "c": 2}  # tie -> genre name order
    assert allocate(0, {"a": 1}, "a") == {"a": 0}


def test_allocate_missing_genre():
    with pytest.raises(ValueError, match="absent"):
        allocate(10, {"a": 0.5, "z": 0.5}, "a")
    assert allocate(10, {"a": 0.5, "z": 0.5}, "a", missing="renormalize") == {"a": 10}


# --------------------------------------------------------------------------- slots (D-51)
def test_sample_slots_never_returns_text_or_ids():
    pool = make_pool()
    meta = [{f: with_defaults(r)[f] for f in PUBLIC_FIELDS} for r in pool]
    slots = sample_slots(meta, 60, PROPS, seed=7)
    texts = {r["text"] for r in pool}
    ids = {r["text_id"] for r in pool}
    for s in slots:
        assert isinstance(s, Slot) and s._fields == SLOT_FIELDS
        assert not hasattr(s, "text") and not hasattr(s, "text_id")
        assert not (set(s) & texts) and not (set(s) & ids)
    # even when given full rows (with text), only the stratum tuple comes back
    assert sample_slots(pool, 60, PROPS, seed=7) == slots


def test_sample_slots_is_deterministic_and_seed_dependent():
    meta = make_pool()
    a = sample_slots(meta, 60, PROPS, seed="period-1")
    assert a == sample_slots(list(reversed(meta)), 60, PROPS, seed="period-1")  # order-independent
    assert a != sample_slots(meta, 60, PROPS, seed="period-2")
    assert sample_slots(meta, 60, PROPS, seed=5) == sample_slots(meta, 60, PROPS, seed="5")
    assert sample_slots(meta, 60, PROPS, seed=b"\x00\x01") == sample_slots(meta, 60, PROPS, seed=b"\x00\x01")


def test_sample_slots_genre_counts_and_strata_follow_pool():
    meta = make_pool()
    slots = sample_slots(meta, 60, PROPS, seed=1)
    assert Counter(s.genre for s in slots) == {"essay": 30, "news": 18, "review": 12}
    # asking for the whole genre returns exactly the pool's strata histogram
    n_news = sum(r["genre"] == "news" for r in meta)
    full = sample_slots(meta, n_news, {"news": 1.0}, seed=1)
    pool_hist = Counter(slot_of(r) for r in meta if r["genre"] == "news")
    assert Counter(full) == pool_hist


def test_sample_slots_errors():
    meta = make_pool()
    with pytest.raises(ValueError, match="absent"):
        sample_slots(meta, 10, {"essay": 0.5, "email_letter": 0.5})
    with pytest.raises(ValueError, match="slots requested"):
        sample_slots(meta, 10_000, {"essay": 1.0})


# --------------------------------------------------------------------------- reference (D-54)
def test_sample_reference_matches_stratum_counts_exactly():
    pool = make_pool()
    slots = sample_slots(pool, 60, PROPS, seed=3)
    refs = sample_reference(pool, slots, seed=3)
    assert all(isinstance(r, ReferenceText) for r in refs)
    assert Counter(r.slot for r in refs) == Counter(slots)
    assert all(r.match == "exact" and r.actual == r.slot for r in refs)
    assert len({r.text_id for r in refs}) == len(refs)  # no text twice
    by_id = {r["text_id"]: r for r in pool}
    assert all(by_id[r.text_id]["text"] == r.text for r in refs)


def test_sample_reference_is_deterministic_and_independent_of_slot_draw():
    pool = make_pool()
    slots = sample_slots(pool, 60, PROPS, seed=3)
    a = sample_reference(pool, slots, seed=3)
    assert a == sample_reference(list(reversed(pool)), Counter(slots), seed=3)
    assert [r.text_id for r in a] != [r.text_id for r in sample_reference(pool, slots, seed=4)]


def test_sample_reference_excludes_ids_and_relaxes_when_needed():
    pool = make_pool(per_stratum=2)
    slot = Slot("news", "news.c00", "topic, words, a", "150-199", "formal")
    exact = [r for r in pool if slot_of(r) == slot]
    assert len(exact) == 2
    refs = sample_reference(pool, {slot: 2}, seed=0, exclude_ids=[exact[0]["text_id"]])
    assert exact[0]["text_id"] not in {r.text_id for r in refs}
    assert [r.match for r in refs] == ["exact", "any_register"]
    assert refs[1].actual.length_bin == slot.length_bin and refs[1].actual.cluster_id == slot.cluster_id
    many = sample_reference(pool, {slot: 9}, seed=0)  # beyond the cluster -> genre x length (D-20 group)
    assert Counter(r.match for r in many)["genre_length"] > 0
    assert all(r.actual.genre == "news" and r.actual.length_bin == "150-199" for r in many)
    with pytest.raises(ValueError):
        sample_reference(pool, {slot: 3}, seed=0, relax=False)
    with pytest.raises(ValueError):
        sample_reference(pool, {slot: 10_000}, seed=0)


def test_exact_matches_are_served_before_any_relaxation():
    pool = make_pool(per_stratum=1)
    a = Slot("essay", "essay.c00", "topic, words, a", "150-199", "formal")
    b = Slot("essay", "essay.c00", "topic, words, a", "150-199", "informal")
    # a needs more than its stratum holds; b must still get its own exact text
    refs = sample_reference(pool, {a: 2, b: 1}, seed=0)
    assert [r.match for r in refs if r.slot == b] == ["exact"]


# --------------------------------------------------------------------------- storage
def test_write_and_load_roundtrip(tmp_path):
    import pyarrow.parquet as pq

    pool = make_pool()
    clusters = [{"id": "essay.c00", "genre": "essay", "label": "topic, words, a", "size": 6}]
    paths = write_pool(tmp_path / "p", pool, clusters, {"note": "test"})
    assert "text" not in pq.read_schema(paths["metadata"]).names
    store = PoolStore.load(tmp_path / "p")
    assert len(store) == len(pool) and store.clusters == clusters
    assert store.manifest["n_texts"] == len(pool) and store.manifest["note"] == "test"
    assert store.manifest["content_sha256"] == content_sha256(reversed(pool))
    assert all("text" not in m for m in store.metadata())
    assert store.genres() == ["essay", "news", "review"]
    assert sum(store.strata_counts().values()) == len(pool)
    slots = store.sample_slots(30, PROPS, seed=9)
    assert slots == sample_slots(pool, 30, PROPS, seed=9)
    assert Counter(r.slot for r in store.sample_reference(slots, seed=9)) == Counter(slots)


# --------------------------------------------------------------------------- languages (design 08)
# digest of sampling on ``make_pool()`` computed with the store of commit 66f8245 (before ``lang``): slots,
# reference draws incl. relaxation and exclusion, and the content hash. An English pool must sample
# byte-identically after the language field was added.
_PRE_LANG_DIGEST = "7f240acb8a18db6a683d03212219ac6ad40ebfc23f1d4ba6b6e013859e6dfed2"


def _sampling_digest(pool):
    import hashlib

    h = hashlib.sha256()
    for seed in ("period-1", 7):
        slots = sample_slots(pool, 60, PROPS, seed=seed)
        for s in slots:
            h.update(("|".join(tuple(s)[:5]) + "\n").encode())
        refs = sample_reference(pool, slots + slots[:20], seed=seed, exclude_ids=[pool[0]["text_id"]])
        for r in refs:
            h.update(
                f"{r.text_id}|{r.match}|{'|'.join(tuple(r.slot)[:5])}|{'|'.join(tuple(r.actual)[:5])}\n".encode()
            )
    h.update(content_sha256(pool).encode())
    return h.hexdigest()


def test_english_sampling_is_identical_to_the_pre_lang_store():
    pool = make_pool()
    assert _sampling_digest(pool) == _PRE_LANG_DIGEST  # old rows without ``lang``
    assert _sampling_digest([{**r, "lang": "en"} for r in pool]) == _PRE_LANG_DIGEST
    assert all(s.lang == "en" for s in sample_slots(pool, 60, PROPS, seed=1))


def test_slot_lang_is_last_with_default():
    assert SLOT_FIELDS[-1] == "lang"
    s = Slot("news", "news.c00", "a, b, c", "150-199", "formal")  # 5-field positional code still works
    assert s.lang == "en" and tuple(s)[:5] == ("news", "news.c00", "a, b, c", "150-199", "formal")
    assert slot_of({**dict(zip(SLOT_FIELDS[:5], s, strict=False))}).lang == "en"
    assert slot_of({**dict(zip(SLOT_FIELDS[:5], s, strict=False)), "lang": "ar"}).lang == "ar"


def _arabic(rows):
    return [{**r, "lang": "ar", "text_id": "ar" + r["text_id"][2:]} for r in rows]


def test_arabic_pool_samples_arabic_slots():
    pool = _arabic(make_pool())
    slots = sample_slots(pool, 60, PROPS, seed=1)
    assert all(s.lang == "ar" for s in slots)
    refs = sample_reference(pool, slots, seed=1)
    assert Counter(r.slot for r in refs) == Counter(slots) and all(r.actual.lang == "ar" for r in refs)


def test_sample_slots_refuses_a_mixed_language_pool():
    with pytest.raises(ValueError, match="single-language"):
        sample_slots(make_pool() + _arabic(make_pool()), 60, PROPS, seed=1)


def test_relaxation_never_crosses_languages():
    en = make_pool(per_stratum=2)
    ar = _arabic(make_pool(per_stratum=6))
    slot = Slot("news", "news.c00", "topic, words, a", "150-199", "formal", "en")
    # the English (genre, length) group has 2*2*(2+0..2) texts; Arabic has plenty, but must never be used
    n_en = sum(1 for r in en if r["genre"] == "news" and r["length_bin"] == "150-199")
    refs = sample_reference(en + ar, {slot: n_en}, seed=0)
    assert all(r.actual.lang == "en" for r in refs)
    with pytest.raises(ValueError):
        sample_reference(en + ar, {slot: n_en + 1}, seed=0)
    ar_slot = slot._replace(lang="ar")
    assert all(r.actual.lang == "ar" for r in sample_reference(en + ar, {ar_slot: 30}, seed=0))


def test_old_pool_files_read_as_english(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pool = make_pool()  # rows written before ``lang``: no column
    out = tmp_path / "old"
    out.mkdir()
    pq.write_table(pa.Table.from_pylist(pool), out / "pool.parquet")
    store = PoolStore.load(out)
    assert store.langs() == ["en"] and all(m["lang"] == "en" for m in store.metadata())
    assert store.sample_slots(30, PROPS, seed=9) == sample_slots(pool, 30, PROPS, seed=9)
    paths = write_pool(tmp_path / "ar", _arabic(pool), [])
    assert pq.read_table(paths["metadata"]).column("lang").to_pylist() == ["ar"] * len(pool)
    assert PoolStore.load(tmp_path / "ar").langs() == ["ar"]
    # the content hash ignores lang="en", so English pools keep their published hash
    assert content_sha256(pool) == content_sha256([{**r, "lang": "en"} for r in pool])
    assert content_sha256(pool) != content_sha256([{**r, "lang": "ar"} for r in pool])
