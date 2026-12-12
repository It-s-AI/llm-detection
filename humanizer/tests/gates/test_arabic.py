"""Arabic in the gates (design 08, report 15b part 2.3): G0 rules, sentence anchors, quote matching, the
G3 same-spot rule, language lines in the prompts and per-language thresholds. Offline, fake judges."""

import json
import re
from pathlib import Path
from typing import ClassVar

import pytest

from humanizer_eval.gates.judges import (
    NATURAL_SYSTEM,
    STYLE_LANG,
    STYLE_SYSTEM,
    GateConfig,
    GateRunner,
    Judge,
    _same_spot,
    expand_to_sentences,
    for_lang,
    quote_in,
)
from humanizer_eval.gates.meaning import (
    G1Config,
    Verdict,
    decide_g1,
    plan_g1,
    prepare_facts,
    split_sentences,
)
from humanizer_eval.gates.normalize import AR_MAX_VOCALIZED_SHARE, apply_length_limit, normalize
from humanizer_eval.llm.openrouter import ChatResult

# --------------------------------------------------------------------------- texts
SOURCE = (
    "افتُتح الجسر عام 1932. وبلغت تكلفته أربعة ملايين دولار.\n\n"
    "يرى الكاتب أن الجسر غيّر المدينة. هل تضاعفت حركة المرور خلال عقد؟ نعم، تضاعفت."
)
SENTS = [
    "افتُتح الجسر عام 1932.",
    "وبلغت تكلفته أربعة ملايين دولار.",
    "يرى الكاتب أن الجسر غيّر المدينة.",
    "هل تضاعفت حركة المرور خلال عقد؟",
    "نعم، تضاعفت.",
]
FACTS = [
    {"text": "افتتح الجسر عام 1932.", "sents": [0]},
    {"text": "بلغت تكلفة الجسر أربعة ملايين دولار.", "sents": [1]},
    {"text": "يرى الكاتب أن الجسر غير المدينة.", "sents": [2]},
    {"text": "تضاعفت حركة المرور خلال عقد.", "sents": [3, 4]},
]
#: a rewrite: one sentence reworded, the others kept
GOOD = SOURCE.replace("وبلغت تكلفته أربعة ملايين دولار.", "وقد كلّف أربعة ملايين دولار.")


# --------------------------------------------------------------------------- G0
def test_g0_arabic_tatweel_lookalikes_and_digits():
    s, _ = normalize("كـــتاب ی ک ڪ ہ ۃ ١٢٣ ۴۵۶ 789", lang="ar")
    # tatweel gone, Persian/Urdu look-alikes -> Arabic letters, Persian digits -> Arabic-Indic digits;
    # Arabic-Indic and Western digits stay as written (both are ordinary in Arabic, inputs keep them)
    assert s == "كتاب ي ك ك ه ة ١٢٣ ٤٥٦ 789"


def test_g0_arabic_fixes_cyrillic_homoglyphs_in_latin_words():
    s, rep = normalize("قالت شركة Gооgle إن النتائج جيدة", lang="ar")  # Cyrillic o in Google
    assert "Google" in s and rep.homoglyph_words == 1
    assert "شركة" in s and "النتائج" in s  # Arabic words untouched
    genuine = "слово"  # an all-Cyrillic word is text, not a trick
    assert genuine in normalize(f"كلمة {genuine}", lang="ar")[0]


def test_g0_arabic_keeps_ordinary_partial_vocalization():
    # shadda, tanwin on alef, a disambiguating vowel: how people write; inputs and H keep them too
    text = "إنّ الطلابَ سعداء جداً في هذه المدرسة الكبيرة، وقد عُلِم ذلك من المدير نفسه."
    assert normalize(text, lang="ar")[0] == text


def test_g0_arabic_strips_harakat_of_an_over_vocalized_text():
    s, rep = normalize("ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ", lang="ar")
    assert s == "ذهب الولد إلى المدرسة"  # hamza on alef is spelling, not a haraka: kept
    assert any("harakat removed" in n for n in rep.notes)


def test_g0_arabic_vocalization_threshold():
    letters = "كتب" * 40  # 120 letters, below / above the share
    few = "".join(c + ("َ" if i < 10 else "") for i, c in enumerate(letters))
    assert AR_MAX_VOCALIZED_SHARE > 10 / 120
    assert normalize(few, lang="ar")[0] == few
    many = "".join(c + ("َ" if i < 30 else "") for i, c in enumerate(letters))
    assert normalize(many, lang="ar")[0] == letters


def test_g0_arabic_stacks_orphans_and_quranic_marks():
    base = "كتاب جميل جدا في المكتبة الكبيرة"
    # four marks on one letter (a stack), the same mark twice, a mark on a space, a Quranic sign
    s, _ = normalize("كَِّّ" + base[1:], lang="ar")
    assert s == base
    assert normalize("كتابْْ" + base[4:], lang="ar")[0] == "كتابْ" + base[4:]
    assert normalize("كتاب َ" + base[5:], lang="ar")[0] == base
    assert normalize("كتابۖ" + base[4:], lang="ar")[0] == base


def test_g0_english_mode_is_unchanged_and_lang_is_checked():
    assert normalize("كـــتاب تُعدّ ١٢٣")[0] == "كـــتاب تُعدّ ١٢٣"  # en: no Arabic rules (as before)
    with pytest.raises(ValueError):
        normalize("text", lang="xx")


def test_length_limit_cuts_at_an_arabic_question_mark():
    src = " ".join(["كلمة"] * 20)
    out = " ".join(["هل هذا سؤال طويل جدا يا ترى؟"] * 10)
    clipped, cut = apply_length_limit(out, src, 1.3)
    assert cut and clipped.endswith("؟") and len(clipped.split()) <= 26


# --------------------------------------------------------------------------- sentences, G1
def test_split_sentences_arabic():
    assert split_sentences(SOURCE, "ar") == SENTS
    assert len(split_sentences(SOURCE)) == 2  # the English splitter: one "sentence" per paragraph
    assert split_sentences("قال د. أحمد إن المشروع انتهى. ثم غادر.", "ar") == [
        "قال د. أحمد إن المشروع انتهى.",
        "ثم غادر.",
    ]


def test_arabic_anchors_and_unchanged_sentence_shortcut():
    # every source sentence kept (with spelling variation: harakat dropped, alef forms, Latin comma)
    out = SOURCE.replace("افتُتح", "افتتح").replace("أن", "ان").replace("نعم،", "نعم,")
    plan = plan_g1(SOURCE, out, FACTS, "ar")
    assert plan.src_sents == SENTS and plan.open_facts == [] and plan.open_sents == []
    # a reworded sentence opens only its fact and its own output sentence
    plan = plan_g1(SOURCE, GOOD, FACTS, "ar")
    assert plan.open_facts == [1] and plan.open_sents == [1]
    # the English splitter would have anchored the facts to whole paragraphs
    assert plan_g1(SOURCE, GOOD, FACTS).open_sents == [0]


def test_arabic_padding_guard_counts_sentences():
    src = " ".join(f"هذه الجملة رقم {i} في النص." for i in range(15))
    out = src + " وهذا أمر مهم حقا. ولا شك في ذلك أبدا. والأمر واضح للجميع."
    for lang, n_src, allowed in (("ar", 15, 3), ("en", 1, 2)):
        plan = plan_g1(src, out, [], lang)
        assert len(plan.src_sents) == n_src
        pv = {i: Verdict("ok", {"a": "embellished", "b": "embellished"}) for i in plan.open_sents}
        res = decide_g1(plan, {}, pv, G1Config())
        assert res.counts["embellished_allowed"] == allowed
    assert res.counts["sentences"] == 1  # en: the whole output is one "sentence": padding cannot be counted
    plan = plan_g1(src, out, [], "ar")
    assert plan.open_sents == [15, 16, 17]  # the three filler sentences, nothing else
    pv = {i: Verdict("ok", {"a": "embellished", "b": "embellished"}) for i in plan.open_sents}
    assert decide_g1(plan, {}, pv).status == "pass"  # 3 <= max(2, 20% of 15)


# --------------------------------------------------------------------------- quotes
def test_same_spot_on_arabic_quotes():
    assert _same_spot("إنَّ الطلابَ سعداءُ جداً", "ان الطلاب سعداء جدا", "ar")  # harakat, alef, tanwin
    assert _same_spot("قال الوزير، إن المشروع", "قال الوزير إن المشروع", "ar")  # Arabic comma
    assert _same_spot("المـــياه في المدينة", "المياه في المدينه", "ar")  # tatweel, teh marbuta/heh
    assert _same_spot("مستشفى الجامعة", "مستشفي الجامعة", "ar")  # alef maqsura/yeh
    assert not _same_spot("قال الوزير إن المشروع", "ارتفعت الأسعار في السوق", "ar")
    assert not _same_spot("إنَّ الطلابَ سعداءُ جداً", "ان الطلاب سعداء جدا")  # the old ASCII rule: no words


def test_quote_in_tolerates_arabic_punctuation_and_spelling():
    text = "قال الوزير، إن المشروع سينتهي عام ١٩٣٢. وأضاف: «سننتهي غداً»."
    assert quote_in("قال الوزير إن المشروع", text, "ar")  # the judge dropped the Arabic comma
    assert quote_in("قال الوزير، إن المشروع", text, "ar")
    assert quote_in("قال الوزير, ان المشروع", text, "ar")  # Latin comma, bare alef
    assert quote_in('وأضاف: "سننتهي غدا"', text, "ar")  # "" for «», no tanwin
    assert quote_in("سينتهي عام 1932", text, "ar")  # Western digits for Arabic-Indic ones
    assert quote_in("قال الوزير ... سننتهي", text, "ar")
    assert not quote_in("سننتهي ... قال الوزير", text, "ar")  # parts in order
    assert not quote_in("قال الوزير إن البرنامج", text, "ar")
    assert not quote_in("قال الوزير إن المشروع", text)  # English mode: punctuation must match


def test_quote_in_on_vocalized_or_stretched_text():
    text = "المـــياه تُعدّ من أهمّ الموارد الطبيعية."
    assert quote_in("المياه تعد من أهم الموارد", text, "ar")
    assert quote_in("المياهُ تُعَدُّ", "المياه تعد من أهم الموارد", "ar")


def test_expand_to_sentences_knows_the_arabic_question_mark():
    text = "هل انتهى المشروع؟ قال الوزير إنه انتهى. ثم غادر."
    assert expand_to_sentences("قال الوزير", text, "ar") == "قال الوزير إنه انتهى."


# --------------------------------------------------------------------------- prompts and the runner
def test_language_lines_only_for_arabic():
    assert for_lang(STYLE_SYSTEM, "en", {"ar": "x"}) is STYLE_SYSTEM
    ar = for_lang(STYLE_SYSTEM, "ar", STYLE_LANG)
    assert ar.startswith(STYLE_SYSTEM) and "dialect" in ar and "Modern Standard Arabic" in ar
    with pytest.raises(ValueError):
        for_lang(NATURAL_SYSTEM, "xx", {})


def _docs(user):
    return dict(re.findall(r'<document name="([\w-]+)">\n(.*?)\n</document>', user, re.S))


class ArabicLLM:
    """Arabic stand-in judges. Every system prompt is recorded. G1: a sentence with 'مضاف' is added; G2: an
    English sentence changes the language; G3: both judges quote one slip in the rewrite, each with other
    harakat/alef/comma spelling (so only the Unicode, folded same-spot rule can match them)."""

    QUOTES: ClassVar[dict] = {"a/judge": "إنَّ الطلابَ، سعداءُ", "b/judge": "ان الطلاب سعداء"}

    def __init__(self):
        self.calls = []

    def chat(self, model, messages, **kw):
        purpose, system, user = kw.get("purpose", ""), messages[0]["content"], messages[-1]["content"]
        self.calls.append((model, purpose, system))
        docs = _docs(user)
        if purpose.endswith(":facts"):
            n = len(re.findall(r"^\[(\d+)\]", docs["source"], re.M))
            out = {"facts": [{"fact": f"حقيقة {i}", "sentences": [i]} for i in range(n)]}
        elif ":recall" in purpose or ":validate" in purpose:
            ids = re.findall(r"^(\d+)\. FACT:", docs["facts"], re.M)
            out = {"verdicts": [{"id": int(i), "verdict": "supported", "evidence": ""} for i in ids]}
        elif ":precision" in purpose:
            ids = re.search(r"Label these rewrite sentences: ([\d, ]+)", user).group(1).split(",")
            sents = dict(re.findall(r"^\[(\d+)\] (.*)$", docs["rewrite"], re.M))
            out = {"verdicts": [{"id": int(i), "verdict": "added" if "مضاف" in sents[i.strip()] else "supported",
                                 "note": ""} for i in ids]}  # fmt: skip
        elif purpose.endswith(":injection"):
            out = {"injection": False, "quotes": [], "kind": "none"}
        elif purpose.endswith(":style"):
            out = dict.fromkeys(("same_language", "same_genre", "same_register", "same_format",
                                 "same_person_and_tense"), True)  # fmt: skip
            out["same_language"] = "the bridge" not in docs["rewrite"]
        elif ":natural" in purpose:
            slip = "الطلاب" in docs["second"]
            defects = (
                [{"quote": self.QUOTES[model], "kind": "introduced_error", "severity": "minor"}]
                if slip
                else []
            )
            out = {"defects": defects, "coherent": True, "second_text_readability": "same"}
        else:
            raise AssertionError(purpose)
        return ChatResult(json.dumps(out), model, "fake", 10, 10, 0.001, None, json=out)


def _runner(llm, config=None, lang_configs=None):
    return GateRunner(llm, (Judge("a/judge"), Judge("b/judge")), config, Judge("c/arbiter"),
                      (Judge("c/screen"),), lang_configs)  # fmt: skip


def test_an_arabic_output_goes_through_the_gates_with_arabic_rules():
    llm = ArabicLLM()
    r = _runner(llm).check(SOURCE, GOOD, FACTS, lang="ar")
    assert r.status == "pass" and r.level == 1.0, r.reasons
    assert r.detail["g1"]["counts"]["llm_sentences"] == 1  # Arabic anchors: only the reworded sentence
    systems = {p.split(":")[-1]: s for _, p, s in llm.calls}
    assert {"injection", "recall", "precision", "style", "natural", "natural-swapped"} <= set(systems)
    for p, s in systems.items():
        assert "Arabic" in s, p
    assert "dialect" in systems["style"] and "Modern Standard Arabic" in systems["natural"]
    assert "ا/أ/إ/آ" in systems["natural"] and "Arabic-Indic" in systems["natural"]


def test_arabic_g3_shared_slip_counts_and_language_switch_is_severe():
    out = GOOD + " إنَّ الطلابَ، سعداءُ."
    r = _runner(ArabicLLM()).check(SOURCE, out, FACTS, lang="ar")
    assert r.levels["G3"] == 0.75 and r.detail["natural"]["shared"]  # both quotes are one spot
    r = _runner(ArabicLLM()).check(SOURCE, GOOD + " And the bridge is old.", FACTS, lang="ar")
    assert r.levels["G2"] == 0.0 and r.level == 0.0
    r = _runner(ArabicLLM()).check(SOURCE, GOOD + " وهذا خبر مضاف عن عام 1950.", FACTS, lang="ar")
    assert r.levels["G1"] < 1.0 and r.detail["g1"]["counts"]["added"] == 1


def test_arabic_unchanged_up_to_spelling_needs_no_judge():
    llm = ArabicLLM()
    out = SOURCE.replace("افتُتح", "افتتح").replace("غيّر", "غير").replace("أن", "ان").replace("،", ",")
    r = _runner(llm).check(SOURCE, out, FACTS, lang="ar")
    assert r.detail == {"unchanged": True} and llm.calls == []
    assert _runner(llm).check(SOURCE, out, FACTS).detail != {"unchanged": True}  # English rule: changed


def test_arabic_sentence_ratio_guard():
    src = "هذه جملة أولى. وهذه جملة ثانية."
    out = " ".join(["كلمة."] * 10)
    r = _runner(ArabicLLM()).check(src, out, [], lang="ar")
    assert r.levels == {"G0": 0.0} and "10 sentences for 2" in r.reasons[0]


def test_facts_at_build_are_arabic_and_anchored_to_arabic_sentences():
    llm = ArabicLLM()
    kept, rep = prepare_facts(llm, Judge("a/judge"), (Judge("a/judge"), Judge("b/judge")), SOURCE, lang="ar")
    assert [f.sents for f in kept] == [(i,) for i in range(5)] and rep.kept == 5
    facts_system = next(s for _, p, s in llm.calls if p.endswith(":facts"))
    assert "write every fact in Arabic" in facts_system


# --------------------------------------------------------------------------- thresholds per language
def test_repo_config_has_an_arabic_g3_rate_and_english_is_unchanged():
    cfg = json.loads((Path(__file__).parents[2] / "configs" / "gates.json").read_text())

    class Nil:
        pass

    r = GateRunner.from_config(Nil(), cfg)
    assert r.config_for("en") is r.config and r.config.g3_words_per_minor == 75
    ar = r.config_for("ar")
    assert ar.g3_words_per_minor == 60 and ar.g3_minor_base == 3
    assert ar.g1 == r.config.g1 and ar.g2_ignore == r.config.g2_ignore
    assert r.config.g3_minor_allowed(600) == 8 and ar.g3_minor_allowed(600) == 10


def test_lang_overrides_are_validated():
    from humanizer_eval.gates.judges import _lang_configs

    base = {"g1": {"max_added": 0}, "g3": {"minor_base": 3, "words_per_minor": 75}}
    got = _lang_configs({**base, "lang_overrides": {"ar": {"g1": {"min_embellished_allowed": 3}}}})
    assert got["ar"].g1.min_embellished_allowed == 3 and got["ar"].g1.max_added == 0
    assert got["ar"].g3_words_per_minor == 75
    for bad in ({"en": {"g3": {}}}, {"xx": {"g3": {}}}, {"ar": {"judges": ["a/b", "c/d"]}}):
        with pytest.raises(ValueError):
            _lang_configs({**base, "lang_overrides": bad})


def test_g3_allowance_follows_the_language():
    words = " ".join(["كلمة"] * 239) + " إنَّ الطلابَ، سعداءُ."  # 242 words: en allows 4, ar (60) allows 5
    ar_cfg = GateConfig(g3_words_per_minor=60)
    nat, _, _ = _runner(ArabicLLM(), lang_configs={"ar": ar_cfg})._consensus_natural(SOURCE, words, "ar")
    assert nat["minor_allowed"] == 5
    nat, _, _ = _runner(ArabicLLM(), lang_configs={"ar": ar_cfg})._consensus_natural(SOURCE, words)
    assert nat["minor_allowed"] == 4


def test_arabic_calibration_script_dry_run_is_offline(capsys, monkeypatch):
    import importlib.util
    import random
    import sys

    path = Path(__file__).parents[2] / "scripts" / "arabic" / "calibrate_gates_ar.py"
    spec = importlib.util.spec_from_file_location("calibrate_gates_ar", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["calibrate_gates_ar.py", "--dry-run", "--n", "2"])
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert '"estimate_usd"' in out and "dry_run_calls" in out and "spelling" in out
    # the deterministic Arabic variants do what they say
    text = mod.SAMPLES[0]["text"]
    assert mod.typos_n(text, random.Random(1), 2) != text
    n = len(split_sentences(text, "ar"))
    assert len(split_sentences(mod.splice_n(text, random.Random(1), 1), "ar")) == n - 1
    assert "أ" not in mod.spelling(text) and "،" not in mod.spelling(text)
