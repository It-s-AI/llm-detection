"""Periods with English and Arabic items (design 08): language split, per-language genre mix, strata,
the miner's ``lang``, canaries and the H-drop budget per language, Arabic generation and wrapper cleanup."""

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import pytest

from humanizer_eval.evaluation import conditions
from humanizer_eval.evaluation.context import (
    PeriodContext,
    _too_many_dropped,
    item_lang,
    load_period,
    stratum,
)
from humanizer_eval.lang import arabic_share
from humanizer_eval.llm.openrouter import ChatResult
from humanizer_eval.period.build import build_period, save_period
from humanizer_eval.period.crypto import decrypt_at_rest
from humanizer_eval.period.generate import (
    GENRE_TEMPLATES,
    GENRE_TEMPLATES_AR,
    LANG_RETRY,
    GenConfig,
    clean_generation,
    generate_input,
)
from humanizer_eval.period.pool_adapter import (
    MultiPool,
    PoolAdapter,
    lang_seed,
    load_pools,
    manifest_pool,
    reference_pool_names,
    split_by_share,
)
from humanizer_eval.pool.store import PoolStore, allocate

from .test_period import BLOCK, CFG, FakeLLM

AR_WORD = "كلمة"


def _rows(lang: str, genres=("essay", "news"), n_per: int = 40) -> list[dict]:
    out = []
    for g in genres:
        for i in range(n_per):
            out.append({"text_id": f"{lang}-{g}-{i}", "text": f"POOLTEXT {lang} {g} {i}", "source_id": "s",
                        "genre": g, "cluster_id": f"{g}-c{i % 3}", "cluster_label": f"label {i % 3}",
                        "length_bin": ["150-200", "200-250"][i % 2], "register": ["formal", "informal"][i % 2],
                        "source_doc_id": "d", "word_count": 200, "register_score": 0.0, "date": "",
                        "date_evidence": "dataset"})  # fmt: skip
    return out


def _ar_rows(**kw) -> list[dict]:  # an Arabic pool: same schema (its records name their language)
    return [{**r, "lang": "ar"} for r in _rows("ar", **kw)]


class BiLLM(FakeLLM):
    """FakeLLM plus Arabic: an Arabic request ("N كلمة") is answered by N Arabic words; ``english_ar`` Arabic
    generations are answered in English first (a model that ignored the language)."""

    def __init__(self, english_ar: int = 0):
        super().__init__()
        self.english_ar = english_ar
        self.systems = []

    def chat(self, model, messages, **kw):
        user = messages[-1]["content"]
        if kw.get("purpose") == "period:topics":
            self.systems.append(messages[0]["content"])
        if kw.get("purpose") == "period:generate":
            m = re.search(r"(\d+) " + AR_WORD, user)
            if m:
                self.prompts.append(user)
                if self.english_ar > 0:
                    self.english_ar -= 1
                    return ChatResult(
                        " ".join(["word"] * int(m.group(1))) + ".", model, "fake", 1, 1, 0.002, None
                    )
                text = "بالتأكيد! إليك المقال:\n\n" + " ".join(["نص"] * int(m.group(1))) + "."
                return ChatResult(text, model, "fake", 1, 1, 0.002, None)
        return super().chat(model, messages, **kw)


def _multi(shares=None, **kw) -> MultiPool:
    return MultiPool(
        {"en": PoolAdapter(PoolStore(_rows("en")), "en"), "ar": PoolAdapter(PoolStore(_ar_rows()), "ar")},
        shares or {"en": 0.5, "ar": 0.5},
        **kw,
    )


# --------------------------------------------------------------------------- the English-only period
def test_an_english_only_period_is_built_exactly_as_before():
    """Golden values from the builder before the Arabic track (commit 66f8245), same pool, seed and LLM."""
    r = build_period(
        "p1", b"s" * 32, BLOCK, PoolAdapter(PoolStore(_rows("en"))), FakeLLM(), CFG, n=20, workers=4
    )
    assert r.manifest["merkle_root"] == "a97a7525c084ef3f79dcb89a884255e8eaf00ba64294cbeb2f072ff0fad734e8"
    saved = [{"id": h["id"], **{k: h.get(k) for k in ("genre", "length_bin", "register", "cluster_id")}}
             for h in r.human_ref]  # fmt: skip
    digest = hashlib.sha256(json.dumps([r.items, saved], sort_keys=True).encode()).hexdigest()
    assert digest == "b4758871bd037844bfd1fa1d1df20588103c3519c4dc9a3587323595ab945471"
    assert not any("lang" in it or "lang" in it["slot"] for it in r.items)
    assert "lang_counts" not in r.manifest and "languages" not in r.manifest
    old = {k: v for k, v in CFG.__dict__.items() if k != "languages"}
    assert r.manifest["config_sha256"] == hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()


def test_an_english_only_period_saves_human_texts_without_lang(tmp_path):
    r = build_period(
        "p1", b"s" * 32, BLOCK, PoolAdapter(PoolStore(_rows("en"))), FakeLLM(), CFG, n=10, workers=2
    )
    save_period(r, tmp_path, b"k" * 32)
    data = json.loads(decrypt_at_rest(b"k" * 32, (tmp_path / "dataset.enc").read_bytes()))
    assert not any("lang" in h for h in data["human_ref"])


# --------------------------------------------------------------------------- the language split
@pytest.mark.parametrize(
    ("n", "shares", "want"),
    [
        (21, {"en": 0.5, "ar": 0.5}, {"en": 11, "ar": 10}),  # a tie goes to the language first in LANGS
        (500, {"en": 0.5, "ar": 0.5}, {"en": 250, "ar": 250}),
        (10, {"en": 0.7, "ar": 0.3}, {"en": 7, "ar": 3}),
        (7, {"ar": 2, "en": 1}, {"en": 2, "ar": 5}),
        (5, {"en": 1, "ar": 0}, {"en": 5}),
    ],
)
def test_split_by_share_is_largest_remainder(n, shares, want):
    got = split_by_share(n, shares)
    assert {k: v for k, v in got.items() if v} == want and sum(got.values()) == n


def test_english_keeps_the_period_seed_and_arabic_gets_its_own():
    assert (
        lang_seed(123, "en") == 123
        and lang_seed(123, "ar") != 123
        and lang_seed(123, "ar") == lang_seed(123, "ar")
    )


def test_a_mixed_period_has_the_exact_language_split_and_the_genre_mix_in_each(tmp_path):
    cfg = GenConfig(**{**CFG.__dict__, "genre_proportions": {"essay": 3, "news": 1}})
    llm = BiLLM()
    r = build_period("p1", b"s" * 32, BLOCK, _multi(), llm, cfg, n=21, workers=4)
    m = r.manifest
    assert m["n_items"] == 21 and m["lang_counts"] == {"en": 11, "ar": 10} == m["lang_requested"]
    assert m["languages"] == {"en": 0.5, "ar": 0.5}
    for lang, k in m["lang_counts"].items():
        assert m["genre_counts_by_lang"][lang] == {
            g: c for g, c in allocate(k, cfg.genre_proportions, ["essay", "news"]).items() if c
        }
    for it in r.items:
        assert it["lang"] == it["slot"]["lang"] in ("en", "ar")
        if it["lang"] == "ar":
            assert arabic_share(it["text"]) == 1.0 and not it["text"].startswith("بالتأكيد")  # wrapper gone
        else:
            assert arabic_share(it["text"]) == 0.0
    # Arabic topics were asked for in MSA; no pool text reached any prompt (D-51)
    assert sum("Modern Standard Arabic" in s for s in llm.systems) >= 1
    assert not any("POOLTEXT" in p for p in llm.prompts)
    # H: the same strata counts per language, drawn from that language's pool only
    assert Counter(h["lang"] for h in r.human_ref) == Counter(it["lang"] for it in r.items)
    assert all(h["id"].startswith(h["lang"] + "-") for h in r.human_ref)
    assert Counter(stratum(h) for h in r.human_ref) == Counter(stratum(it["slot"]) for it in r.items)
    # deterministic, and the English half is drawn with the English-only seed path
    r2 = build_period("p1", b"s" * 32, BLOCK, _multi(), BiLLM(), cfg, n=21, workers=4)
    assert r2.manifest["merkle_root"] == m["merkle_root"]
    # saved and loaded: items and human texts keep their language
    save_period(r, tmp_path, b"k" * 32)
    data = json.loads(decrypt_at_rest(b"k" * 32, (tmp_path / "dataset.enc").read_bytes()))
    assert Counter(h["lang"] for h in data["human_ref"]) == {"en": 11, "ar": 10}
    assert Counter(it["lang"] for it in data["items"]) == {"en": 11, "ar": 10}


def test_a_language_with_its_own_genre_mix():
    pool = _multi(genre_proportions={"ar": {"news": 1}})
    slots = pool.sample_slots(10, {"essay": 1, "news": 1}, 7)
    assert {s["genre"] for s in slots if s["lang"] == "ar"} == {"news"}
    assert {s["genre"] for s in slots if s["lang"] == "en"} == {"essay", "news"}


def test_genres_missing_from_the_arabic_pool_are_renormalized_within_arabic():
    """Arabic pool v1 has no academic/business/forum/homework/creative texts: the Arabic half is split over
    the genres it has, in their configured proportions; the English half keeps the full mix; the language
    split is unchanged."""
    full = {"academic": 39, "essay": 15, "news": 0.7, "forum_qa": 6}
    en = PoolAdapter(PoolStore(_rows("en", genres=("academic", "essay", "news", "forum_qa"))), "en")
    ar = PoolAdapter(PoolStore(_ar_rows(genres=("essay", "news"))), "ar")
    pool = MultiPool({"en": en, "ar": ar}, {"en": 0.5, "ar": 0.5})
    slots = pool.sample_slots(40, full, 3)
    by = {lang: Counter(s["genre"] for s in slots if s["lang"] == lang) for lang in ("en", "ar")}
    assert sum(by["en"].values()) == sum(by["ar"].values()) == 20
    assert by["ar"] == {
        g: c for g, c in allocate(20, {"essay": 15, "news": 0.7}, ["essay", "news"]).items() if c
    }
    assert by["en"] == {g: c for g, c in allocate(20, full, list(full)).items() if c}
    r = build_period("p1", b"s" * 32, BLOCK, pool, BiLLM(), GenConfig(**{**CFG.__dict__, "genre_proportions": full}),
                     n=40, workers=4)  # fmt: skip
    assert r.manifest["lang_counts"] == {"en": 20, "ar": 20}
    assert r.manifest["genre_counts_by_lang"]["ar"] == by["ar"]


def test_failed_generations_are_topped_up_so_the_share_holds():
    """Arabic generations answered in English fail; the same slots are generated again."""
    r = build_period("p1", b"s" * 32, BLOCK, _multi(), BiLLM(english_ar=12), CFG, n=20, workers=1)
    assert r.manifest["lang_counts"] == {"en": 10, "ar": 10}
    short = build_period("p1", b"s" * 32, BLOCK, _multi(), BiLLM(english_ar=12), CFG, n=20, workers=1,
                         topup_rounds=0)  # fmt: skip
    assert short.manifest["lang_counts"]["ar"] < 10 and short.manifest["lang_requested"]["ar"] == 10


def test_a_pool_of_another_language_is_refused():
    pool = MultiPool({"en": PoolAdapter(PoolStore(_rows("en")), "en"), "ar": PoolAdapter(PoolStore(_ar_rows()), "en")},
                     {"en": 1, "ar": 1})  # fmt: skip
    with pytest.raises(ValueError, match="language"):
        pool.sample_slots(4, {"essay": 1}, 1)


# --------------------------------------------------------------------------- config and pools
def _write_pool(path, rows):
    from humanizer_eval.pool.store import write_pool

    write_pool(path, rows, [])


def test_pools_come_from_the_period_config(tmp_path):
    _write_pool(tmp_path / "pool-full-v2", _rows("en"))
    assert isinstance(load_pools({}, tmp_path), PoolAdapter)  # no languages: English only, as before
    assert manifest_pool({}, None) == "pool-full-v2" and manifest_pool({}, "pool-x") == "pool-x"
    cfg = {
        "languages": {
            "en": {"share": 0.5, "pool": "pool-full-v2"},
            "ar": {"share": 0.5, "pool": "pool-ar-v1"},
        }
    }
    with pytest.raises(FileNotFoundError, match="pool-ar-v1"):
        load_pools(cfg, tmp_path)
    assert reference_pool_names(cfg, "pool-full-v2,pool-full", tmp_path) == ["pool-full-v2", "pool-full"]
    _write_pool(tmp_path / "pool-ar-v1", _ar_rows())
    pool = load_pools(cfg, tmp_path)
    assert isinstance(pool, MultiPool) and pool.languages == {"en": 0.5, "ar": 0.5}
    assert manifest_pool(cfg) == {"en": "pool-full-v2", "ar": "pool-ar-v1"}
    assert reference_pool_names(cfg, "pool-full-v2,pool-full", tmp_path) == [
        "pool-full-v2",
        "pool-full",
        "pool-ar-v1",
    ]
    with pytest.raises(ValueError, match="unknown language"):
        load_pools({"languages": {"fr": {"share": 1, "pool": "x"}}}, tmp_path)


def test_the_repo_config_names_both_languages():
    raw = json.loads(Path("configs/period.json").read_text())
    cfg = GenConfig.from_dict(raw)
    assert cfg.languages == {
        "en": {"share": 0.5, "pool": "pool-full-v2"},
        "ar": {"share": 0.5, "pool": "pool-ar-v8"},
    }
    # every genre of the mix has Arabic templates; the token budget covers ~350 Arabic words (~1.1k tokens)
    assert set(cfg.genre_proportions) <= set(GENRE_TEMPLATES_AR) and cfg.max_tokens >= 3000


# --------------------------------------------------------------------------- strata, the miner's items
def test_strata_keep_english_keys_and_add_the_language_for_arabic():
    assert stratum({"genre": "essay", "length_bin": "150-200"}) == "essay|150-200"  # old periods, records
    assert stratum({"genre": "essay", "length_bin": "150-200", "lang": "en"}) == "essay|150-200"
    assert stratum({"genre": "essay", "length_bin": "150-200", "lang": "ar"}) == "ar|essay|150-200"
    assert item_lang({"slot": {}}) == "en" and item_lang({"lang": "ar", "slot": {}}) == "ar"
    assert item_lang({"slot": {"lang": "ar"}}) == "ar"


def _ctx(items, human_langs=()):
    return PeriodContext("p", b"s" * 32, items, [f"h{i}" for i in range(len(human_langs))],
                         [f"{lang}|x" for lang in human_langs], {})  # fmt: skip


def test_harness_items_carry_the_language():
    items = [{"id": "a", "text": "t", "slot": {"genre": "essay", "length_bin": "x"}},
             {"id": "b", "text": "ن", "lang": "ar", "slot": {"genre": "news", "length_bin": "x", "lang": "ar"}}]  # fmt: skip
    ctx = _ctx(items)
    assert [h["lang"] for h in ctx.harness_items()] == ["en", "ar"]
    assert set(ctx.harness_items()[0]) == {"id", "text", "lang", "genre"}
    assert ctx.strata == ["essay|x", "ar|news|x"] and ctx.lang_counts() == {"en": 1, "ar": 1}


def _write_period(tmp_path, items, human):
    from humanizer_eval.period.crypto import encrypt_at_rest

    (tmp_path / "manifest.json").write_text(json.dumps({"period_id": "p-t", "block_hash": "00" * 32}))
    (tmp_path / "secret.hex").write_text("11" * 32)
    blob = json.dumps({"items": items, "human_ref": human}).encode()
    (tmp_path / "dataset.enc").write_bytes(encrypt_at_rest(b"k" * 32, blob))


class Const:
    name = "c"

    def score(self, texts):
        from humanizer_eval.detectors.base import DetectorScore

        return [DetectorScore("c", "x", 0.3) for _ in texts]


def test_a_mixed_period_loads_with_per_language_strata(tmp_path):
    items = [{"id": "i0", "text": "ai", "facts": None, "slot": {"genre": "essay", "length_bin": "m"}},
             {"id": "i1", "text": "نص", "facts": None, "lang": "ar",
              "slot": {"genre": "essay", "length_bin": "m", "lang": "ar"}}]  # fmt: skip
    human = [{"id": "h0", "genre": "essay", "length_bin": "m", "lang": "en"},
             {"id": "h1", "genre": "essay", "length_bin": "m", "lang": "ar"},
             {"id": "h2", "genre": "essay", "length_bin": "m"}]  # fmt: skip
    _write_period(tmp_path, items, human)
    texts = {"h0": "human en", "h1": "نص بشري", "h2": "human old"}  # h2: no lang, English
    ctx = load_period(tmp_path, b"k" * 32, human_texts=texts, detectors={"c": Const()})
    assert ctx.strata == ["essay|m", "ar|essay|m"]
    assert ctx.human_strata == ["essay|m", "ar|essay|m", "essay|m"]
    assert [h["lang"] for h in ctx.harness_items()] == ["en", "ar"]


# --------------------------------------------------------------------------- canaries and drops per language
class Watch:
    name = "w"

    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def score(self, texts):
        from humanizer_eval.detectors.base import DetectorScore

        self.calls.append(list(texts))
        return [DetectorScore("w", "x", self.scores[t]) for t in texts]


def test_canaries_are_picked_per_language():
    texts = [f"en {i}" for i in range(6)] + [f"ar {i}" for i in range(4)]
    hs = [0.5, 0.49, 0.51, 0.2, 0.9, 0.48, 0.1, 0.05, 0.95, 0.3]  # the Arabic texts (last 4) all far from 0.5
    langs = ["en"] * 6 + ["ar"] * 4
    w = Watch(dict(zip(texts, hs, strict=True)))
    b = conditions.take_baseline({"w": []}, {"w": w}, texts, {"w": hs}, human_langs=langs)
    picked = b["w"]["canary"]["texts"]
    assert len(picked) == 2 * conditions.CANARIES_PER_DETECTOR
    assert picked[:2] == ["en 0", "en 1"] and set(picked[2:]) == {"ar 3", "ar 0"}
    # an English-only H: exactly the canaries it got before (no human_langs)
    en = conditions.take_baseline({"w": []}, {"w": w}, texts[:6], {"w": hs[:6]})
    assert en == conditions.take_baseline(
        {"w": []}, {"w": w}, texts[:6], {"w": hs[:6]}, human_langs=["en"] * 6
    )
    assert en["w"]["canary"]["texts"] == ["en 0", "en 1"]


def test_the_h_drop_budget_holds_per_language():
    lang_of = {f"e{i}": "en" for i in range(300)} | {f"a{i}": "ar" for i in range(150)}
    assert not _too_many_dropped(["e1", "e2", "e3", "a1"], lang_of)  # 3 of 300, 1 of 150
    assert _too_many_dropped(["a1", "a2"], lang_of)  # 2 of 150 > 1%: Arabic H refused by a vendor
    assert _too_many_dropped([f"e{i}" for i in range(4)], lang_of)
    assert not _too_many_dropped(["x"], {"x": "en"})  # at least 1, as before


# --------------------------------------------------------------------------- Arabic generation
def test_arabic_templates_cover_every_genre_with_the_same_sub_types():
    assert set(GENRE_TEMPLATES_AR) == set(GENRE_TEMPLATES)
    for genre, templates in GENRE_TEMPLATES_AR.items():
        assert len(templates) == len(GENRE_TEMPLATES[genre]), genre
        for t in templates:
            out = t.format(words=200, topic="الطاقة الشمسية", audience="طلاب الجامعة", stance="مهمة")
            assert "200 " + AR_WORD in out and "الطاقة الشمسية" in out, (genre, t)
            assert arabic_share(out) == 1.0, (genre, t)  # no English in the request
    assert sum("ملخص" in t for t in GENRE_TEMPLATES_AR["academic"]) == 1  # 6 sections + 1 abstract
    assert len(GENRE_TEMPLATES_AR["academic"]) == 7


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("بالتأكيد! إليك مقالاً عن الطاقة:\n\nالطاقة مهمة. وهي متجددة.", "الطاقة مهمة. وهي متجددة."),
        ("بالطبع،\nالطاقة مهمة.", "الطاقة مهمة."),
        ("حسناً، إليك النص المطلوب:\n\nالطاقة مهمة.", "الطاقة مهمة."),
        ("العنوان: الطاقة الشمسية\n\nالطاقة مهمة.", "الطاقة مهمة."),
        ("## الطاقة الشمسية\n\nالطاقة مهمة.", "الطاقة مهمة."),
        ("Sure! Here is the essay in Arabic:\n\nالطاقة مهمة.", "الطاقة مهمة."),
        ("الطاقة مهمة.\n\nآمل أن يكون هذا مفيداً!", "الطاقة مهمة."),
        ("الطاقة مهمة.\n\nلا تتردد في طلب أي تعديل.", "الطاقة مهمة."),
        ("الطاقة مهمة.\n\nإذا كنت بحاجة إلى مزيد من التفاصيل، أخبرني.", "الطاقة مهمة."),
        ("الطاقة مهمة.\n\n---\n\nأتمنى أن يكون المقال مفيداً لك.", "الطاقة مهمة."),
        ("الطاقة مهمة.\n\nLet me know if you want changes.", "الطاقة مهمة."),
        ("الطاقة **مهمة** جداً.", "الطاقة مهمة جداً."),
        # the text itself is kept: a letter's closing wish, an opening that is not an assistant's
        (
            "عزيزي المدير،\nأكتب إليكم بخصوص المشروع.\n\nأتمنى أن تتحسن الأحوال قريباً.",
            "عزيزي المدير،\nأكتب إليكم بخصوص المشروع.\n\nأتمنى أن تتحسن الأحوال قريباً.",
        ),
        (
            "بالطبع يمكن للطاقة الشمسية أن تغير حياة الناس في القرى البعيدة عن الشبكة وتوفر لهم الكهرباء.\nثم ماذا؟",
            "بالطبع يمكن للطاقة الشمسية أن تغير حياة الناس في القرى البعيدة عن الشبكة وتوفر لهم الكهرباء.\nثم ماذا؟",
        ),
    ],
)
def test_arabic_wrappers_are_removed(raw, want):
    assert clean_generation(raw, "ar") == want


def test_english_cleanup_is_unchanged_by_arabic_rules():
    raw = "Sure! Here's your essay:\n\n# Why Cities Need Trees\n\nTrees cool streets. They help.\n\nLet me know!"
    assert clean_generation(raw) == clean_generation(raw, "en") == "Trees cool streets. They help."


def test_an_arabic_generation_must_be_arabic():
    slot = {"genre": "essay", "length_bin": "200-250", "register": "informal", "lang": "ar"}
    topic = {"topic": "الطاقة", "audience": "الطلاب", "stance": "مهمة"}
    llm = BiLLM(english_ar=1)
    g = generate_input(llm, random.Random(1), CFG, slot, topic)
    assert g.ok and arabic_share(g.text) == 1.0 and g.attempts == 2 and "not Arabic" in g.notes[0]
    assert (
        LANG_RETRY["ar"] in llm.prompts[-1] and "الفصحى المبسطة" in llm.prompts[-1]
    )  # informal = simple MSA
    bad = generate_input(BiLLM(english_ar=2), random.Random(1), CFG, slot, topic)
    assert not bad.ok


def test_the_reveal_check_uses_the_same_strata():
    from humanizer_eval.period.reveal import _stratum

    en, ar = {"genre": "essay", "length_bin": "m"}, {"genre": "essay", "length_bin": "m", "lang": "ar"}
    assert _stratum(en) == stratum(en) and _stratum(ar) == stratum(ar)
