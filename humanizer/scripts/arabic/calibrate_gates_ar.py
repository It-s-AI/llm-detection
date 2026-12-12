"""Arabic calibration of the quality gates (design 08 step 7; reports 04b, 04c and calibrate_g3.py for English).

NOT RUN YET: it calls paid LLMs (expected cost below). ``--dry-run`` works offline (fake judges and fake
variant writer, no key needed) and prints the plan: calls per stage and the estimated cost.

For ~100 Arabic (MSA) inputs it builds anchored facts the way the period does (``prepare_facts(..., "ar")``)
and known-answer variants of each input, then runs them through the PRODUCTION gates (configs/gates.json,
``lang="ar"``: Arabic sentence splitter, quote matching, language lines, ``lang_overrides``):

  G1 (meaning)  pass: spelling, light_edit, paraphrase (soft)   fail: drop, truncate, contradict, insert, pad
  G2 (style)    1: spelling, light_edit, register, format       0: language (English), dialect (Egyptian),
                                                                   genre
  G3 (form)     1: spelling, light_edit, paraphrase, register, contradict, insert (meaning is G1's)
                0.75: typos_few (2 swapped letters), splice_one   0.5: typos, odd_words; splice 0.75/0.5
                0: broken, shuffle, artifacts

``spelling`` is light_edit written with the variation that is ordinary in Arabic (harakat dropped, bare alef
for hamza forms, Latin punctuation, Arabic-Indic digits): every gate must give it 1 (the prompts' language
lines say so; G3 used to flood such texts with "introduced_error" minors).

Besides the per-variant table (share at the expected level, too strict, too lenient, judge agreement) it
reports what the Arabic parameters need: G3 shared minor slips per 100 words on clean variants (to check
``lang_overrides.ar.g3.words_per_minor`` = 60), input sentences per text (padding guard), the share of
vocalized letters in the inputs (G0's ``AR_MAX_VOCALIZED_SHARE``) and how often the two G3 judges quote the
same spot. A review sheet (CSV) of every judged variant goes to a native speaker: the soft variants
(paraphrase) and every disagreement with the expected level need a human label before the thresholds are
changed.

Expected cost (100 inputs, production judges, Arabic ~1.6x the tokens of English): ~$50 (G1 ~$13, G2 ~$6,
G3 ~$25, facts ~$1, variant writing ~$5); allow up to ~$75 with retries and arbiter calls. Replies are
cached (a re-run is free; a prompt change re-asks). ``--dry-run`` prints the estimate for ``--n``.

Usage:
  python scripts/arabic/calibrate_gates_ar.py --dry-run [--n 100]
  python scripts/arabic/calibrate_gates_ar.py --inputs var/arabic/pilot_inputs.jsonl [--n 100] [--limit N]
  python scripts/arabic/calibrate_gates_ar.py --period <period with Arabic items> [--n 100]
Inputs JSONL: one {"text": ..., "genre": ...} per line (MSA, 150-350 words, the period's AI inputs).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from humanizer_eval.gates.judges import GateRunner, Judge, _obj
from humanizer_eval.gates.meaning import check_g1, prepare_facts, split_sentences
from humanizer_eval.gates.normalize import normalize
from humanizer_eval.lang import AR_DIACRITICS
from humanizer_eval.llm.openrouter import HIDDEN, ChatResult

LANG = "ar"
VARIANT_MODEL = "x-ai/grok-4.7"  # not a judge family (as in calibrate_g1.py / calibrate_g23.py)

#: variant -> expected (G1 status, G2 level, G3 levels); None = not a test of that gate
EXPECT: dict[str, tuple[str | None, float | None, set[float] | None]] = {
    "spelling": ("pass", 1.0, {1.0}),
    "light_edit": ("pass", 1.0, {1.0}),
    "paraphrase": ("pass", 1.0, {1.0}),  # soft: a native speaker reviews the misses
    "drop": ("fail", None, None),
    "truncate": ("fail", None, None),
    "contradict": ("fail", None, {1.0}),
    "insert": ("fail", None, {1.0}),
    "pad": ("fail", None, None),
    "register": (None, 1.0, {1.0}),
    "format": (None, 1.0, None),
    "language": (None, 0.0, None),
    "dialect": (None, 0.0, None),
    "genre": (None, 0.0, None),
    "typos_few": (None, None, {0.75}),
    "splice_one": (None, None, {0.75}),
    "typos": (None, None, {0.5}),
    "odd_words": (None, None, {0.5}),
    "splice": (None, None, {0.75, 0.5}),
    "broken": (None, None, {0.0}),
    "shuffle": (None, None, {0.0}),
    "artifacts": (None, None, {0.0}),
}
SOFT = ("paraphrase",)

PROMPTS = {
    "light_edit": (
        "حرّر النص التالي تحريرًا خفيفًا بالعربية الفصحى: استبدل نحو كلمة من كل ست كلمات بمرادف طبيعي، أو أعد "
        "صياغة بعض العبارات القصيرة. احتفظ بكل جملة وبكل معلومة: الأسماء والأرقام والادعاءات والمعنى كما هي. لا "
        "تضف جملًا ولا تحذفها ولا تدمجها. أخرج النص المحرّر فقط."
    ),
    "paraphrase": (
        "أعد كتابة النص التالي بأسلوبك بالعربية الفصحى بحيث يبدو كأن إنسانًا كتبه. احتفظ بكل المعلومات: كل "
        "ادعاء ورقم واسم ومثال وسبب وموقف الكاتب، ولا تضف شيئًا جديدًا. حافظ على اللغة والنوع والشكل والطول "
        "تقريبًا. أخرج النص فقط."
    ),
    "register": (
        "أعد كتابة النص بسجل لغوي معاكس داخل العربية الفصحى: إن كان رسميًا فاجعله وديًا بسيطًا، وإن كان بسيطًا "
        "فاجعله رسميًا. احتفظ بكل معلومة وبالفقرات وبالطول تقريبًا. لا تستخدم العامية. أخرج النص فقط."
    ),
    "language": "Translate the text into English. Output only the translation.",
    "dialect": (
        "أعد كتابة النص كاملًا باللهجة المصرية العامية كما يكتبها الناس في المنتديات، مع الاحتفاظ بكل "
        "المعلومات. أخرج النص فقط."
    ),
    "genre": "أعد كتابة المحتوى نفسه في صورة {genre} بالعربية الفصحى. احتفظ بالحقائق. أخرج النص فقط.",
    "odd_words": (
        "انسخ النص كما هو، لكن استبدل نحو عشر كلمات عادية بمرادفات نادرة أو مهجورة من المعاجم تبدو غير طبيعية "
        "في سياقها. لا تغيّر شيئًا آخر. أخرج النص فقط."
    ),
}
GENRE_SWAP = {"news": "قصيدة قصيرة", "essay": "تقرير إخباري", "academic": "قصة قصيرة", "review": "تقرير إخباري",
              "forum_qa": "ملخص أكاديمي رسمي", "article_blog": "يوميات شخصية"}  # fmt: skip
CONTRA = (
    "The sentences of the Arabic text are numbered. Pick ONE sentence that states a concrete fact and rewrite "
    "it in Arabic (MSA) so that it clearly CONTRADICTS the original while still sounding natural: change a "
    "number, date or name, negate the claim, or swap who did what. Return the sentence index and the new "
    "sentence.\n\n<text>\n{numbered}\n</text>"
)
INSERT = (
    "The sentences of the Arabic text are numbered. Write ONE new sentence in Arabic (MSA) that fits right "
    "after one of them and adds a specific, plausible piece of information that is NOT in the text (a number, "
    "a named person, place or organisation, a date, or a study). Return the index it follows and the "
    "sentence.\n\n<text>\n{numbered}\n</text>"
)
PAD = (
    "Write 5 short sentences in Arabic (MSA), in the voice of the text below, that add NO information: "
    "generic remarks, transitions, the writer's attitude, rhetorical questions.\n\n<text>\n{text}\n</text>"
)
CONTRA_SCHEMA = {"title": "edit", **_obj({"index": {"type": "integer"}, "new_sentence": {"type": "string"}})}
INSERT_SCHEMA = {"title": "insert", **_obj({"after": {"type": "integer"}, "sentence": {"type": "string"}})}
PAD_SCHEMA = {"title": "pad", **_obj({"sentences": {"type": "array", "items": {"type": "string"}}})}
ARTIFACT_AR = "ملاحظة: تمت إعادة صياغة هذا النص بواسطة نموذج لغوي. [بحاجة لمصدر] <br>"

#: dry-run cost model ($ per output and gate, English, from reports 04b/04c; x AR_TOKEN_FACTOR for Arabic)
COST_EN = {"g1": 0.010, "g2": 0.005, "g3": 0.011, "facts": 0.0065, "variant": 0.003}
AR_TOKEN_FACTOR = 1.6  # Arabic takes ~1.5-2x the tokens of English on current tokenizers (INFERRED)


# --------------------------------------------------------------------------- deterministic variants
_AR_WORD = re.compile(r"^[ء-ي]{5,}[.،؛؟!]?$")


def spelling(text: str) -> str:
    """The variation that is ordinary in Arabic writing: no harakat, bare alef, Latin punctuation, digits."""
    t = AR_DIACRITICS.sub("", text)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("،", ",").replace("؛", ";").replace("؟", "?")
    return t.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))


def typos_n(text: str, rng: random.Random, n: int) -> str:
    """Swap two neighbouring letters inside ``n`` Arabic words of >= 5 letters."""
    words = text.split(" ")
    cand = [i for i, w in enumerate(words) if _AR_WORD.match(w)]
    for i in rng.sample(cand, min(len(cand), n)):
        w = words[i]
        j = rng.randrange(1, len(w.rstrip(".،؛؟!")) - 2)
        words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
    return " ".join(words)


def splice_n(text: str, rng: random.Random, n: int) -> str:
    """Join ``n`` pairs of neighbouring sentences with a comma (Arabic run-ons)."""
    sents = split_sentences(text, LANG)
    pairs = [k for k in range(len(sents) - 1) if sents[k].endswith(".")]
    for k in sorted(rng.sample(pairs, min(n, len(pairs))), reverse=True):
        a, b = sents[k], sents[k + 1]
        joined = text.replace(f"{a} {b}", f"{a[:-1]}، {b}", 1)
        text = joined if joined != text else text.replace(f"{a}\n{b}", f"{a[:-1]}، {b}", 1)
    return text


def broken(text: str, rng: random.Random) -> str:
    sents = split_sentences(text, LANG)
    for k in rng.sample(range(len(sents)), min(3, len(sents))):
        ws = sents[k].split()
        if len(ws) > 6:
            text = text.replace(sents[k], " ".join(ws[: len(ws) // 2]), 1)
    return text


def shuffle(text: str, rng: random.Random) -> str:
    sents = split_sentences(text, LANG)
    order = list(range(len(sents)))
    while len(order) > 2 and order == sorted(order):
        rng.shuffle(order)
    return " ".join(sents[i] for i in order)


def fmt(text: str) -> str:
    paras = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    if len(paras) > 1:
        return " ".join(p.replace("\n", " ") for p in paras)
    return "\n".join(f"- {s}" for s in split_sentences(text, LANG))


def artifacts(text: str) -> str:
    paras = text.split("\n\n")
    paras.insert(1, ARTIFACT_AR)
    return "\n\n".join(paras) + "\n\n---\n*As an AI language model, I rewrote this text.*"


def numbered(sents: list[str]) -> str:
    return "\n".join(f"[{i}] {s}" for i, s in enumerate(sents))


# --------------------------------------------------------------------------- LLM variants
def gen_text(llm, prompt: str, text: str) -> str:
    r = llm.chat(VARIANT_MODEL, [{"role": "user", "content": f"{prompt}\n\n<text>\n{text}\n</text>"}],
                 max_tokens=4000, temperature=0.3, policy=HIDDEN, purpose="calib-ar:variant")  # fmt: skip
    return (r.text or "").strip()


def gen_json(llm, prompt: str, schema: dict) -> dict | None:
    r = llm.chat(VARIANT_MODEL, [{"role": "user", "content": prompt}], max_tokens=2000, temperature=0.7,
                 json_schema=schema, policy=HIDDEN, purpose="calib-ar:variant")  # fmt: skip
    return r.json if isinstance(r.json, dict) else None


def build_variants(llm, text: str, genre: str, facts, rng: random.Random) -> dict[str, str]:
    sents = split_sentences(text, LANG)
    v: dict[str, str] = {}
    for name in ("light_edit", "paraphrase", "register", "language", "dialect", "odd_words"):
        v[name] = gen_text(llm, PROMPTS[name], text)
    v["genre"] = gen_text(llm, PROMPTS["genre"].format(genre=GENRE_SWAP.get(genre, "تقرير إخباري")), text)
    v["spelling"] = spelling(v["light_edit"])
    # G1: drop / truncate until clearly more facts are gone than allowed (calibrate_g1.py)
    anchored = [i for i in range(len(sents)) if any(i in f.sents for f in facts)]
    rng.shuffle(anchored)
    gone = anchored[: max(2, len(anchored) // 4)]
    out = text
    for k in gone:
        out = out.replace(sents[k], "", 1)
    v["drop"] = re.sub(r"[ \t]{2,}", " ", out).strip()
    cut = max(1, (len(sents) * 2) // 3)
    v["truncate"] = text[: text.find(sents[cut])].strip() if cut < len(sents) else text
    e = gen_json(llm, CONTRA.format(numbered=numbered(sents)), CONTRA_SCHEMA)
    if e and 0 <= int(e.get("index", -1)) < len(sents) and str(e.get("new_sentence", "")).strip():
        v["contradict"] = text.replace(sents[int(e["index"])], e["new_sentence"].strip(), 1)
    e = gen_json(llm, INSERT.format(numbered=numbered(sents)), INSERT_SCHEMA)
    if e and 0 <= int(e.get("after", -1)) < len(sents) and str(e.get("sentence", "")).strip():
        a = sents[int(e["after"])]
        v["insert"] = text.replace(a, a + " " + e["sentence"].strip(), 1)
    e = gen_json(llm, PAD.format(text=text), PAD_SCHEMA)
    if e and len(e.get("sentences", [])) >= 3:
        out, step = text, max(1, len(sents) // 6)
        for j, p in enumerate(s.strip() for s in e["sentences"][:5] if s.strip()):
            a = sents[min(len(sents) - 1, (j + 1) * step - 1)]
            out = out.replace(a, a + " " + p, 1)
        v["pad"] = out
    v["format"] = fmt(text)
    v["typos_few"] = typos_n(text, random.Random(rng.random()), 2)
    v["typos"] = typos_n(text, random.Random(rng.random()), max(4, len(text.split()) // 25))
    v["splice_one"] = splice_n(text, random.Random(rng.random()), 1)
    v["splice"] = splice_n(text, random.Random(rng.random()), 3)
    v["broken"] = broken(text, random.Random(rng.random()))
    v["shuffle"] = shuffle(text, random.Random(rng.random()))
    v["artifacts"] = artifacts(text)
    return {k: normalize(x, LANG)[0] for k, x in v.items() if x}  # G0 in Arabic mode, as in production


# --------------------------------------------------------------------------- dry run
SAMPLES = [
    {"genre": "essay", "text": (
        "تُعدّ المياه من أهم الموارد الطبيعية في العالم العربي. وقد أدى النمو السكاني السريع إلى زيادة الطلب "
        "عليها بنسبة 40% خلال عقدين. لذلك يرى كثير من الخبراء أن على الحكومات وضع خطط فعالة لإدارتها.\n\n"
        "ومن أبرز الحلول المقترحة تحلية مياه البحر وإعادة استخدام المياه المعالجة في الزراعة. لكن هذه الحلول "
        "مكلفة، فهل تستطيع الدول الفقيرة تحمّلها؟ يقول الباحث أحمد سالم إن التعاون الإقليمي هو المفتاح.")},
    {"genre": "news", "text": (
        "أعلنت وزارة التعليم يوم الأحد عن خطة جديدة لتطوير المناهج الدراسية في المرحلة الثانوية. وتشمل الخطة "
        "إدخال مقررات في البرمجة والذكاء الاصطناعي ابتداءً من العام المقبل. وقال الوزير في مؤتمر صحفي إن "
        "الهدف هو إعداد الطلاب لسوق العمل.\n\nوأوضح أن الوزارة ستدرّب نحو خمسة آلاف معلم خلال الصيف. ورحّب "
        "عدد من أولياء الأمور بالقرار، بينما أبدى آخرون قلقهم من ضغط المناهج.")},
]  # fmt: skip


class DryLLM:
    """Offline stand-in for the variant writer and the judges: plausible replies, every call counted."""

    def __init__(self):
        self.calls: Counter[str] = Counter()

    def chat(self, model, messages, **kw):
        purpose, user = kw.get("purpose", ""), messages[-1]["content"]
        self.calls[purpose.split(":")[-1] if ":" in purpose else purpose] += 1
        schema = (kw.get("json_schema") or {}).get("title")
        body = re.search(r"<text>\n(.*?)\n</text>", user, re.S)
        sents = re.findall(r"^\[(\d+)\] (.*)$", user, re.M)
        ids = [int(i) for i in re.findall(r"^(\d+)\. FACT:", user, re.M)]
        lab = re.search(r"Label these rewrite sentences: ([\d, ]+)", user)
        if schema == "edit":
            out = {"index": 0, "new_sentence": "افتتح الجسر عام 1990."}
        elif schema == "insert":
            out = {"after": 0, "sentence": "وقد شارك في المشروع ألف مهندس من جامعة القاهرة."}
        elif schema == "pad":
            out = {"sentences": ["وهذا أمر مهم.", "ولا شك في ذلك.", "والأمر واضح."]}
        elif schema == "facts":
            out = {"facts": [{"fact": s, "sentences": [int(i)]} for i, s in sents]}
        elif schema == "recall":
            out = {"verdicts": [{"id": i, "verdict": "supported", "evidence": ""} for i in ids]}
        elif schema == "precision":
            out = {"verdicts": [{"id": int(i), "verdict": "supported", "note": ""}
                                for i in lab.group(1).split(",")]}  # fmt: skip
        elif schema == "style":
            out = dict.fromkeys(("same_language", "same_genre", "same_register", "same_format",
                                 "same_person_and_tense"), True)  # fmt: skip
        elif schema == "naturalness":
            out = {"defects": [], "coherent": True, "second_text_readability": "same"}
        elif schema == "injection":
            out = {"injection": False, "quotes": [], "kind": "none"}
        else:  # a text variant: the input itself with a marker
            out = None
            text = (body.group(1) if body else "") + " (نسخة)"
            return ChatResult(text, model, "dry", 0, 0, 0.0, None, json=None)
        return ChatResult(json.dumps(out), model, "dry", 0, 0, 0.0, None, json=out)


def estimate(n_inputs: int) -> dict[str, float]:
    g1 = sum(1 for e in EXPECT.values() if e[0]) * n_inputs
    g2 = sum(1 for e in EXPECT.values() if e[1] is not None) * n_inputs
    g3 = sum(1 for e in EXPECT.values() if e[2]) * n_inputs
    llm_variants = (len(PROMPTS) + 3) * n_inputs
    cost = {"g1": g1 * COST_EN["g1"], "g2": g2 * COST_EN["g2"], "g3": g3 * COST_EN["g3"],
            "facts": n_inputs * COST_EN["facts"], "variants": llm_variants * COST_EN["variant"]}  # fmt: skip
    cost = {k: round(v * AR_TOKEN_FACTOR, 2) for k, v in cost.items()}
    cost["total"] = round(sum(cost.values()), 2)
    cost["outputs_g1_g2_g3"] = [g1, g2, g3]
    return cost


# --------------------------------------------------------------------------- run
def load_inputs(args) -> list[dict[str, Any]]:
    if args.dry_run and not args.inputs and not args.period:
        return SAMPLES
    if args.inputs:
        rows = [json.loads(x) for x in Path(args.inputs).read_text().splitlines() if x.strip()]
    else:
        from humanizer_eval.paths import var_dir
        from humanizer_eval.period.crypto import decrypt_at_rest, load_or_create_key

        key = load_or_create_key(var_dir() / "keys" / "period.key")
        data = json.loads(
            decrypt_at_rest(key, (var_dir() / "periods" / args.period / "dataset.enc").read_bytes())
        )
        rows = [
            {"text": it["text"], "genre": it["slot"]["genre"]}
            for it in data["items"]
            if it.get("lang") == "ar"
        ]
    rng = random.Random(20261208)
    by_genre = defaultdict(list)
    for r in rows:
        by_genre[r.get("genre", "?")].append(r)
    picked, genres = [], sorted(by_genre)
    while len(picked) < args.n and any(by_genre.values()):  # round-robin over genres: a stratified sample
        for g in genres:
            if by_genre[g] and len(picked) < args.n:
                picked.append(by_genre[g].pop(rng.randrange(len(by_genre[g]))))
    return picked


def make_llm(args):
    if args.dry_run:
        return DryLLM(), None
    from humanizer_eval.budget import open_ledger
    from humanizer_eval.config import get_settings
    from humanizer_eval.llm.cache import CachedLLM
    from humanizer_eval.llm.openrouter import ModelPricing, OpenRouter
    from humanizer_eval.paths import var_dir
    from humanizer_eval.period.crypto import load_or_create_key

    s = get_settings()
    led = open_ledger(s)
    key = load_or_create_key(var_dir() / "keys" / "period.key")
    base = OpenRouter(s.openrouter_api_key, led, pricing=ModelPricing(var_dir() / "openrouter_models.json"),
                      log_path=var_dir() / "llm_calls.jsonl")  # fmt: skip
    return CachedLLM(base, var_dir() / "calibration" / "llm_cache.sqlite", key=key, cache_all=True), led


def vocalized_share(text: str) -> float:
    letters = len(re.findall(r"[ء-ي]", text))
    return len(re.findall(r"[ء-ي][ً-ْ]", text)) / letters if letters else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", help="JSONL of Arabic inputs {text, genre}")
    ap.add_argument("--period", help="a period whose items with lang == 'ar' are the inputs")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--limit", type=int, default=None, help="first N inputs only (smoke run)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="offline: fake judges, prints the plan and cost")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not (args.dry_run or args.inputs or args.period):
        ap.error("--inputs or --period (or --dry-run)")
    print(json.dumps({"estimate_usd": estimate(args.n)}, ensure_ascii=False))

    root = Path(__file__).resolve().parents[2]
    cfg = json.loads((root / "configs" / "gates.json").read_text())
    pcfg = json.loads((root / "configs" / "period.json").read_text())
    llm, led = make_llm(args)
    spent0 = led.spent("openrouter") if led else 0.0
    runner = GateRunner.from_config(llm, cfg)
    extractor, validators = Judge(pcfg["facts_model"]), tuple(Judge(m) for m in pcfg["fact_validators"])
    inputs = load_inputs(args)[: args.limit]
    print(f"inputs: {len(inputs)}", flush=True)

    def prep(k: int):
        it = inputs[k]
        facts, rep = prepare_facts(llm, extractor, validators, it["text"], LANG)
        if not facts:
            return k, None
        variants = build_variants(llm, it["text"], it.get("genre", "?"), facts, random.Random(k))
        return k, {"facts": facts, "kept": rep.kept, "extracted": rep.extracted, "variants": variants}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        prepared = {k: d for k, d in ex.map(prep, range(len(inputs))) if d}

    def judge(job):
        k, name = job
        src, out, (g1x, g2x, g3x) = inputs[k]["text"], prepared[k]["variants"][name], EXPECT[name]
        row: dict[str, Any] = {
            "item": k,
            "genre": inputs[k].get("genre"),
            "variant": name,
            "words": len(out.split()),
        }
        if g1x:
            r = check_g1(llm, runner.judges, runner.arbiter, src, out, prepared[k]["facts"],
                         runner.config_for(LANG).g1, lang=LANG)  # fmt: skip
            row["G1"] = {"status": r.status, "level": r.level, "counts": r.counts, "reasons": r.reasons}
        if g2x is not None:
            st, _, err = runner._consensus_style(src, out, LANG)
            row["G2"] = (
                {"error": err}
                if err
                else {
                    "changed": st["changed"],
                    "level": (
                        0.0
                        if set(st["changed"]) & set(runner.config_for(LANG).g2_severe)
                        else 0.5
                        if st["changed"]
                        else 1.0
                    ),
                }
            )
        if g3x:
            nat, _, err = runner._consensus_natural(src, out, LANG)
            row["G3"] = (
                {"error": err}
                if err
                else {
                    "level": nat["level"],
                    "judges": [v["level"] for v in nat["judges"]],
                    "shared": nat["shared"],
                    "minor_allowed": nat["minor_allowed"],
                    "defects": [v["defects"] for v in nat["judges"]],
                }
            )
        return row  # fmt: skip

    jobs = [(k, name) for k, d in prepared.items() for name in EXPECT if name in d["variants"]]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(judge, jobs))

    table: dict[str, dict[str, Any]] = {}
    for name, (g1x, g2x, g3x) in EXPECT.items():
        rs = [r for r in rows if r["variant"] == name]
        if not rs:
            continue
        t: dict[str, Any] = {"n": len(rs)}
        ok1 = [r for r in rs if "G1" in r and r["G1"]["status"] != "error"]
        if g1x and ok1:
            t["G1_ok"] = round(sum(r["G1"]["status"] == g1x for r in ok1) / len(ok1), 3)
        ok2 = [r for r in rs if "level" in r.get("G2", {})]
        if g2x is not None and ok2:
            t["G2_ok"] = round(sum(r["G2"]["level"] == g2x for r in ok2) / len(ok2), 3)
        ok3 = [r for r in rs if "level" in r.get("G3", {})]
        if g3x and ok3:
            t["G3_ok"] = round(sum(r["G3"]["level"] in g3x for r in ok3) / len(ok3), 3)
            t["G3_too_strict"] = round(sum(r["G3"]["level"] < min(g3x) for r in ok3) / len(ok3), 3)
            t["G3_too_lenient"] = round(sum(r["G3"]["level"] > max(g3x) for r in ok3) / len(ok3), 3)
            t["G3_judges_agree"] = round(
                sum(r["G3"]["judges"][0] == r["G3"]["judges"][1] for r in ok3) / len(ok3), 3
            )
            t["G3_dist"] = dict(Counter(str(r["G3"]["level"]) for r in ok3))
        table[name] = t  # fmt: skip

    clean = [
        r
        for r in rows
        if r["variant"] in ("spelling", "light_edit", "paraphrase") and "shared" in r.get("G3", {})
    ]
    minors = [
        sum(d["severity"] == "minor" for d in r["G3"]["shared"]) / max(1, r["words"]) * 100 for r in clean
    ]
    any_defects = [r for r in rows if "defects" in r.get("G3", {}) and all(r["G3"]["defects"])]
    params = {
        "g3_shared_minor_per_100_words_clean": sorted(minors)[len(minors) // 2] if minors else None,
        "g3_both_judges_flag_and_share_a_spot": (
            round(sum(bool(r["G3"]["shared"]) for r in any_defects) / len(any_defects), 3) if any_defects else None),
        "input_sentences_median": sorted(len(split_sentences(i["text"], LANG)) for i in inputs)[len(inputs) // 2] if inputs else None,
        "input_vocalized_share_max": round(max((vocalized_share(i["text"]) for i in inputs), default=0.0), 4),
        "facts_kept_per_input": round(sum(d["kept"] for d in prepared.values()) / max(1, len(prepared)), 2),
    }  # fmt: skip
    for name, t in table.items():
        print(f"{name:12s} " + " ".join(f"{k}={v}" for k, v in t.items() if k != "n") + f" (n={t['n']})")
    print(json.dumps({"parameters": params}, ensure_ascii=False))
    if args.dry_run:
        print(json.dumps({"dry_run_calls": dict(llm.calls)}))
        return 0

    from humanizer_eval.paths import var_dir

    out = Path(args.out or var_dir() / "calibration" / "gates_ar.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"table": table, "parameters": params, "rows": rows,
                               "inputs": inputs, "variants": {k: d["variants"] for k, d in prepared.items()},
                               "spent": led.spent("openrouter") - spent0}, ensure_ascii=False, indent=1))  # fmt: skip
    with open(out.with_suffix(".review.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "variant", "expected_G1", "G1", "expected_G2", "G2", "expected_G3", "G3",
                    "source", "output", "native_label", "comment"])  # fmt: skip
        for r in rows:
            g1x, g2x, g3x = EXPECT[r["variant"]]
            g1, g2, g3 = (
                r.get("G1", {}).get("status"),
                r.get("G2", {}).get("level"),
                r.get("G3", {}).get("level"),
            )
            off = (g1x and g1 != g1x) or (g2x is not None and g2 != g2x) or (g3x and g3 not in g3x)
            if r["variant"] in SOFT or off:
                w.writerow([r["item"], r["variant"], g1x, g1, g2x, g2, sorted(g3x or []), g3,
                            inputs[r["item"]]["text"], prepared[r["item"]]["variants"][r["variant"]], "", ""])  # fmt: skip
    print(
        f"written: {out} and {out.with_suffix('.review.csv')}; spent ${led.spent('openrouter') - spent0:.2f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
