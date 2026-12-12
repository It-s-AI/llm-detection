"""AI-input generation for a period (D-51..D-53).

Inputs depend on the human pool ONLY via public slot metadata (genre, topic-cluster
label, length bin, register). Concrete topics are invented by a topic model that
never sees pool texts. Prompts imitate how real users ask chat assistants.
All calls touch hidden period data -> HIDDEN routing.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any

from humanizer_eval.lang import arabic_share
from humanizer_eval.llm.openrouter import HIDDEN, ChatResult

TOPIC_SCHEMA = {
    "title": "topics",
    "type": "object",
    "additionalProperties": False,
    "required": ["topics"],
    "properties": {
        "topics": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["topic", "audience", "stance"],
                "properties": {
                    "topic": {"type": "string"},
                    "audience": {"type": "string"},
                    "stance": {"type": "string"},
                },
            },
        }
    },
}

TOPIC_SYSTEM = (
    "You propose writing topics. Each topic must be concrete and specific, different from the others, "
    "plausible for the given genre and subject area, and must not name real private individuals. "
    "Reply with JSON only."
)
#: Arabic slots (design 08, report 15b G1): the topic, audience and stance are spliced into an Arabic request
TOPIC_SYSTEM_AR = (
    " The texts will be written in Modern Standard Arabic for Arabic-speaking readers: write every topic, "
    "audience and stance in Modern Standard Arabic (no dialect, no English words), with contexts natural for "
    "readers in the Arab world."
)
TOPIC_USER_AR = "\nLanguage: Modern Standard Arabic (topic, audience and stance in Arabic)."

#: User-like requests per genre. Template counts follow the production mix inside a genre (Q-2, owner's
#: measurement 2026-11-09): a template is drawn uniformly, so e.g. 6 of 7 academic templates ask for a
#: section of a paper (prod: 85% sections, 12% abstracts) and essays are ~50% expository, ~20%
#: argumentative, ~20% narrative/personal, ~10% literary analysis.
GENRE_TEMPLATES: dict[str, list[str]] = {
    "essay": [
        # expository
        "Write a {words}-word essay explaining {topic}. Main idea: {stance}.",
        "I need a {words} word essay for school that explains {topic} to {audience}.",
        "write an informative essay (about {words} words) on {topic}, focus on causes and effects",
        "Write a compare-and-contrast essay of about {words} words on {topic}.",
        "Can you write a {words}-word expository essay about {topic}? Key point: {stance}.",
        # argumentative
        "Write a {words}-word essay on this topic: {topic}. My position: {stance}.",
        "write an essay about {topic} for {audience}, around {words} words, arguing that {stance}",
        # narrative / personal
        "Write a personal narrative essay (~{words} words) about my own experience: {topic}.",
        "write a {words} word reflective essay about my experience with {topic}",
        # literary analysis
        "Write a literary analysis essay of about {words} words on {topic}. Thesis: {stance}.",
    ],
    "article_blog": [
        "Write a blog post of about {words} words about {topic} for {audience}. Angle: {stance}.",
        "Can you write a short article (~{words} words) on {topic}? Readers: {audience}. Main point: {stance}.",
    ],
    "academic": [
        "Write the introduction section of my research paper on {topic}, about {words} words. Key claim: {stance}.",
        "write a literature review paragraph (~{words} words) on {topic} for my thesis",
        "Draft the methods section (about {words} words) for a study on {topic}.",
        "Write the discussion section of a paper on {topic}, ~{words} words. Main finding: {stance}.",
        "Write 2-3 paragraphs (about {words} words) for the background section of my dissertation on {topic}.",
        "write the results and discussion part (~{words} words) of a report on {topic} for {audience}",
        "Write an academic abstract of about {words} words for a paper on {topic}. Key claim: {stance}.",
    ],
    "news": [
        "Write a news article of about {words} words reporting on: {topic}. Include an angle: {stance}.",
        "write a short local news story (~{words} words) about {topic}",
    ],
    "email_letter": [
        "Write an email of about {words} words to {audience} about {topic}. Point to make: {stance}.",
        "Help me write a letter (~{words} words) to {audience} regarding {topic}. I want to say {stance}.",
    ],
    "review": [
        "Write a {words}-word customer review about {topic}. Overall opinion: {stance}.",
        "write a review (about {words} words) of {topic} from the point of view of {audience}",
    ],
    "forum_qa": [
        "Write a forum reply of about {words} words answering someone who asked about {topic}. Advice: {stance}.",
        "Answer this question like on a Q&A site, ~{words} words: {topic}",
    ],
    "creative": [
        "Write a short story of about {words} words about {topic}.",
        "write a {words} word flash fiction piece: {topic}",
    ],
    "application": [
        "Write my personal statement (~{words} words) for {audience}. It should be about {topic}. Key message: {stance}.",
        "help me write a {words}-word college application essay about {topic}",
        "Write a cover letter of about {words} words for a position related to {topic}. Emphasize: {stance}.",
        "Write a scholarship essay (~{words} words) on {topic} for {audience}.",
    ],
    "business_marketing": [
        "Write a product description of about {words} words for {topic}, aimed at {audience}.",
        "write website copy (~{words} words) for a business offering {topic}. Selling point: {stance}.",
        "Draft a short internal memo (about {words} words) about {topic}. Key point: {stance}.",
        "Write a {words}-word section of a business report on {topic} for {audience}.",
    ],
    "homework_answer": [
        "Answer this homework question in about {words} words: {topic}",
        "explain {topic} in ~{words} words for my class assignment",
        "Q: {topic}. Write a clear answer of about {words} words for {audience}.",
    ],
}
REGISTER_HINT = {"formal": " Use a formal tone.", "informal": " Keep it casual."}

#: Arabic requests (Modern Standard Arabic), written the way Arabic-speaking users ask a chat assistant, with
#: the same sub-types and counts per genre as the English ones above (a template is drawn uniformly, so the
#: in-genre mix is the same: 6 of 7 academic templates ask for a section of a paper, 1 for an abstract; essays
#: 5 expository, 2 argumentative, 2 narrative/personal, 1 literary analysis). Numbers stay in Western digits,
#: as most users type them.
GENRE_TEMPLATES_AR: dict[str, list[str]] = {
    "essay": [
        # expository
        "اكتب مقالاً من {words} كلمة يشرح {topic}. الفكرة الرئيسية: {stance}.",
        "أحتاج مقالاً للمدرسة في حدود {words} كلمة يشرح {topic} موجهاً إلى {audience}.",
        "اكتب مقالاً معلوماتياً (حوالي {words} كلمة) عن {topic}، مع التركيز على الأسباب والنتائج",
        "اكتب مقال مقارنة في حدود {words} كلمة حول {topic}.",
        "هل يمكنك كتابة مقال تفسيري من {words} كلمة عن {topic}؟ النقطة الأساسية: {stance}.",
        # argumentative
        "اكتب مقالاً من {words} كلمة في هذا الموضوع: {topic}. رأيي: {stance}.",
        "اكتب مقالاً عن {topic} موجهاً إلى {audience}، في حدود {words} كلمة، تدافع فيه عن فكرة أن {stance}",
        # narrative / personal
        "اكتب مقالاً سردياً شخصياً (حوالي {words} كلمة) عن تجربتي: {topic}.",
        "اكتب مقالاً تأملياً من {words} كلمة عن تجربتي مع {topic}",
        # literary analysis
        "اكتب مقالاً في التحليل الأدبي من حوالي {words} كلمة عن {topic}. الأطروحة: {stance}.",
    ],
    "article_blog": [
        "اكتب تدوينة من حوالي {words} كلمة عن {topic} موجهة إلى {audience}. زاوية الطرح: {stance}.",
        "هل يمكنك كتابة مقال قصير (حوالي {words} كلمة) عن {topic}؟ القراء: {audience}. الفكرة الأساسية: {stance}.",
    ],
    "academic": [
        "اكتب مقدمة بحثي العلمي عن {topic}، في حدود {words} كلمة. الفكرة الأساسية: {stance}.",
        "اكتب فقرة في الدراسات السابقة (حوالي {words} كلمة) عن {topic} لرسالة الماجستير الخاصة بي",
        "صغ قسم منهجية الدراسة (حوالي {words} كلمة) لدراسة عن {topic}.",
        "اكتب قسم المناقشة لبحث عن {topic}، حوالي {words} كلمة. النتيجة الرئيسية: {stance}.",
        "اكتب فقرتين أو ثلاثاً (حوالي {words} كلمة) للإطار النظري في أطروحة الدكتوراه الخاصة بي عن {topic}.",
        "اكتب جزء النتائج والمناقشة (حوالي {words} كلمة) من تقرير عن {topic} موجه إلى {audience}",
        "اكتب ملخصاً أكاديمياً من حوالي {words} كلمة لبحث عن {topic}. الفكرة الأساسية: {stance}.",
    ],
    "news": [
        "اكتب خبراً صحفياً من حوالي {words} كلمة عن: {topic}. أضف زاوية: {stance}.",
        "اكتب خبراً محلياً قصيراً (حوالي {words} كلمة) عن {topic}",
    ],
    "email_letter": [
        "اكتب رسالة بريد إلكتروني من حوالي {words} كلمة إلى {audience} بخصوص {topic}. النقطة التي أريد إيصالها: {stance}.",
        "ساعدني في كتابة خطاب (حوالي {words} كلمة) إلى {audience} بشأن {topic}. أريد أن أقول إن {stance}.",
    ],
    "review": [
        "اكتب تقييم عميل من {words} كلمة عن {topic}. الانطباع العام: {stance}.",
        "اكتب مراجعة (حوالي {words} كلمة) عن {topic} من وجهة نظر {audience}",
    ],
    "forum_qa": [
        "اكتب رداً في منتدى من حوالي {words} كلمة على شخص سأل عن {topic}. النصيحة: {stance}.",
        "أجب عن هذا السؤال كما في مواقع الأسئلة والأجوبة، في حوالي {words} كلمة: {topic}",
    ],
    "creative": [
        "اكتب قصة قصيرة من حوالي {words} كلمة عن {topic}.",
        "اكتب قصة قصيرة جداً من {words} كلمة: {topic}",
    ],
    "application": [
        "اكتب خطاب الدوافع الخاص بي (حوالي {words} كلمة) موجهاً إلى {audience}. الموضوع: {topic}. الرسالة الأساسية: {stance}.",
        "ساعدني في كتابة مقال التقديم للجامعة من {words} كلمة عن {topic}",
        "اكتب خطاب تقديم من حوالي {words} كلمة لوظيفة مرتبطة بـ{topic}. ركّز على: {stance}.",
        "اكتب مقال التقديم على منحة دراسية (حوالي {words} كلمة) عن {topic} موجهاً إلى {audience}.",
    ],
    "business_marketing": [
        "اكتب وصف منتج من حوالي {words} كلمة عن {topic}، موجهاً إلى {audience}.",
        "اكتب نصاً تسويقياً لموقع إلكتروني (حوالي {words} كلمة) لشركة تقدم {topic}. الميزة الأساسية: {stance}.",
        "صغ مذكرة داخلية قصيرة (حوالي {words} كلمة) بخصوص {topic}. النقطة الأساسية: {stance}.",
        "اكتب جزءاً من تقرير أعمال من {words} كلمة عن {topic} موجهاً إلى {audience}.",
    ],
    "homework_answer": [
        "أجب عن سؤال الواجب هذا في حوالي {words} كلمة: {topic}",
        "اشرح {topic} في حوالي {words} كلمة لواجب المدرسة",
        "س: {topic}. اكتب إجابة واضحة من حوالي {words} كلمة موجهة إلى {audience}.",
    ],
}
#: informal Arabic = simple MSA, never a dialect (the detectors and the gates are MSA-centric; design 08)
REGISTER_HINT_AR = {
    "formal": " استخدم اللغة العربية الفصحى بأسلوب رسمي.",
    "informal": " اكتب بأسلوب بسيط وسهل بالفصحى المبسطة، من دون لهجة عامية.",
}
#: per language: request templates, register hints, the length-retry and wrong-language-retry suffixes
TEMPLATES = {"en": GENRE_TEMPLATES, "ar": GENRE_TEMPLATES_AR}
REGISTER_HINTS = {"en": REGISTER_HINT, "ar": REGISTER_HINT_AR}
LENGTH_RETRY = {"en": " Keep it to about {words} words.", "ar": " اجعله في حدود {words} كلمة تقريباً."}
LANG_RETRY = {"ar": " اكتب النص كاملاً باللغة العربية الفصحى."}
DEFAULT_AUDIENCE = {"en": "a general audience", "ar": "عامة القراء"}
#: an Arabic generation must be Arabic: at least this share of its letters (lang.arabic_share)
MIN_ARABIC_SHARE = 0.9

_PREAMBLE = re.compile(r"^(sure|certainly|of course|here(?:'s| is| are)|absolutely)\b[^\n]*[:!.]\s*\n+", re.I)
_TITLE = re.compile(r"^(#{1,6}\s+[^\n]+|\*\*[^\n]{1,120}\*\*|title:[^\n]+)\s*\n+", re.I)
_OUTRO = re.compile(r"\n+[^\n]*(let me know|hope this helps|feel free to|i hope you)[^\n]*$", re.I)
# Arabic wrappers: "بالتأكيد! إليك مقالاً عن ...:", "بالطبع، ...", "حسناً، ...", "العنوان: ...", and the closing
# "آمل أن يكون هذا مفيداً" / "لا تتردد في ..." / "إذا كنت بحاجة إلى ..." / "أتمنى أن يكون ... مفيداً"
_PREAMBLE_AR = re.compile(
    r"^[\"'«]?(?:بالتأكيد|بالطبع|طبعاً|طبعا|حسناً|حسنا|بكل سرور|إليك|إليكم|اليك|فيما يلي)([^\n]*[:：!.،])\s*\n+"
)
#: a first line that is only the assistant talking: it announces the text, or it is short ("بالطبع!")
_ANNOUNCES = re.compile(r"(?:إليك|إليكم|اليك|فيما يلي)|[:：]\s*$")


def _strip_ar_preamble(s: str) -> str:
    m = _PREAMBLE_AR.match(s)
    if m and (_ANNOUNCES.search(m.group(0).strip()) or len(m.group(0).split()) <= 8):
        return s[m.end() :]
    return s


_TITLE_AR = re.compile(r"^(?:\*\*)?(?:العنوان|عنوان المقال|عنوان|الموضوع)\s*[:：][^\n]*\n+")
_OUTRO_AR = re.compile(
    r"\n+[^\n]*(?:آمل أن يكون|آمل أن تكون|لا تتردد|لا تترددي|إذا كنت بحاجة|إذا كنتِ بحاجة|إذا احتجت|"
    r"إذا أردت|إذا كنت ترغب|هل تريد|هل ترغب|يسعدني مساعدتك|"
    r"أتمنى أن[^\n]*(?:مفيد|يناسب|تناسب|يلبي|يلبّي|يفي|ينال|المقال|النص|الرد|الإجابة|ساعد))[^\n]*$"
)
_SEPARATOR = re.compile(r"\n+\s*(?:---+|\*\*\*+|___+)\s*$")
_LATIN = re.compile(r"[A-Za-z]")


def _strip_latin_lines(s: str, *, head: bool) -> str:
    """An Arabic text: drop leading (``head``) or trailing lines with Latin letters and no Arabic letter (an
    English "Sure! Here is your essay in Arabic:" before the text, an English note after it)."""
    lines = s.split("\n")
    for _ in range(3):
        idx = 0 if head else len(lines) - 1
        while lines and not lines[idx].strip():
            lines.pop(idx)
            idx = 0 if head else len(lines) - 1
        if len(lines) < 2:
            break
        line = lines[idx]
        if _LATIN.search(line) and arabic_share(line) == 0.0:
            lines.pop(idx)
        else:
            break
    return "\n".join(lines).strip()


def clean_generation(text: str, lang: str = "en") -> str:
    """Remove chat-assistant wrappers that users typically delete before using a text."""
    s = text.strip()
    ar = lang == "ar"
    for _ in range(2):
        if ar:
            s = _strip_latin_lines(s, head=True)
            s = _strip_ar_preamble(s).strip()
            s = _TITLE_AR.sub("", s).strip()
        s = _PREAMBLE.sub("", s).strip()
        s = _TITLE.sub("", s).strip()
    if ar:
        for _ in range(2):
            s = _SEPARATOR.sub("", s).strip()
            s = _OUTRO_AR.sub("", s).strip()
            s = _OUTRO.sub("", s).strip()
            s = _strip_latin_lines(s, head=False)
    s = _OUTRO.sub("", s).strip()
    s = s.replace("**", "")
    return s


@dataclass
class GenConfig:
    generators: list[dict[str, Any]]
    genre_proportions: dict[str, float]
    length_words: dict[str, int]
    topic_model: str
    facts_model: str
    max_tokens: int = 1200
    #: two judge families that must both confirm every extracted fact on the input (G1 v2)
    fact_validators: list[str] = field(default_factory=list)
    #: {lang: {"share", "pool", optional "genre_proportions"}} (period/pool_adapter.py); None: English only
    languages: dict[str, dict[str, Any]] | None = None

    def fingerprint_dict(self) -> dict[str, Any]:
        """What the manifest's ``config_sha256`` hashes: an English-only config hashes as it did before the
        Arabic track (no ``languages`` key)."""
        d = dict(self.__dict__)
        if d.get("languages") is None:
            d.pop("languages", None)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GenConfig:
        return cls(
            **{
                k: d[k]
                for k in (
                    "generators",
                    "genre_proportions",
                    "length_words",
                    "topic_model",
                    "facts_model",
                    "max_tokens",
                    "fact_validators",
                    "languages",
                )
                if k in d
            }
        )


@dataclass
class Generated:
    text: str
    model: str
    provider: str | None
    template: str
    target_words: int
    cost_usd: float
    attempts: int
    ok: bool
    notes: list[str] = field(default_factory=list)


def target_length(rng: random.Random, length_bin: str | None, cfg: GenConfig) -> int:
    if length_bin and "-" in length_bin:
        lo, hi = (int(x) for x in length_bin.split("-")[:2])
        return rng.randint(lo, hi)
    lw = cfg.length_words
    return max(lw["min"], min(lw["max"], int(rng.gauss(lw["mean"], 40))))


def pick_generator(rng: random.Random, cfg: GenConfig) -> str:
    models = [g["model"] for g in cfg.generators]
    weights = [g["weight"] for g in cfg.generators]
    return rng.choices(models, weights=weights, k=1)[0]


_DEFAULT_REASONING = {"effort": "low"}


def generator_settings(cfg: GenConfig, model: str) -> tuple[int, dict[str, Any] | None]:
    """Per-model overrides from the config: `max_tokens` and `reasoning` ("none" -> omit the parameter).
    Reasoning tokens count toward max_tokens, and providers differ in which settings they accept."""
    entry = next((g for g in cfg.generators if g["model"] == model), {})
    reasoning = entry.get("reasoning", _DEFAULT_REASONING)
    return int(entry.get("max_tokens", cfg.max_tokens)), (None if reasoning == "none" else reasoning)


def propose_topics(
    llm, model: str, genre: str, cluster_label: str, n: int, seed: int, lang: str = "en"
) -> tuple[list[dict], float]:
    """``lang="ar"``: topic, audience and stance in Modern Standard Arabic, for Arabic-speaking readers (the
    subject area is the Arabic pool's cluster label); the English prompt is unchanged."""
    user = (
        f"Genre: {genre}\nSubject area: {cluster_label}\nVariation seed: {seed}\n"
        f"Propose {n} topics. For each give: topic (one line), audience, stance (the author's position/angle)."
    )
    system = TOPIC_SYSTEM
    if lang == "ar":
        user += TOPIC_USER_AR
        system += TOPIC_SYSTEM_AR
    r: ChatResult = llm.chat(
        model,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=4000,
        temperature=1.0,
        json_schema=TOPIC_SCHEMA,
        policy=HIDDEN,
        purpose="period:topics",
        reasoning={"effort": "low"},
    )
    topics = (r.json or {}).get("topics", []) if isinstance(r.json, dict) else []
    return [t for t in topics if isinstance(t, dict) and t.get("topic")][:n], r.cost_usd


def generate_input(
    llm, rng: random.Random, cfg: GenConfig, slot: dict[str, Any], topic: dict[str, Any]
) -> Generated:
    """One AI input for a slot, in the slot's language (``slot["lang"]``, default English): a user-like
    request in that language, the wrappers removed; an Arabic text must be Arabic (``MIN_ARABIC_SHARE`` of
    its letters), else it is asked again."""
    lang = slot.get("lang") or "en"
    templates = TEMPLATES[lang]
    genre = slot["genre"]
    template = rng.choice(templates.get(genre, templates["article_blog"]))
    words = target_length(rng, slot.get("length_bin"), cfg)
    prompt = template.format(
        words=words,
        topic=topic["topic"].rstrip("."),
        audience=topic.get("audience", DEFAULT_AUDIENCE[lang]),
        stance=topic.get("stance", "").rstrip("."),
    )
    prompt += REGISTER_HINTS[lang].get(slot.get("register", ""), "")
    model = pick_generator(rng, cfg)
    cost, notes = 0.0, []
    for attempt in range(1, 3):
        max_tokens, reasoning = generator_settings(cfg, model)
        try:
            r = llm.chat(
                model,
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=rng.choice([0.7, 1.0, 1.0]),
                policy=HIDDEN,
                purpose="period:generate",
                reasoning=reasoning,
            )
        except Exception as e:  # provider unavailable for this model -> try another generator once
            notes.append(f"{model}: {str(e)[:120]}")
            model = pick_generator(rng, cfg)
            continue
        cost += r.cost_usd
        text = clean_generation(r.text, lang)
        n = len(text.split())
        if lang == "ar" and arabic_share(text) < MIN_ARABIC_SHARE:
            notes.append(f"not Arabic (Arabic letters {arabic_share(text):.2f})")
            if LANG_RETRY["ar"] not in prompt:
                prompt += LANG_RETRY["ar"]
            continue
        if 0.7 * words <= n <= 1.4 * words:
            return Generated(text, r.model, r.provider, template, words, cost, attempt, True, notes)
        notes.append(f"length {n} vs target {words}")
        prompt += LENGTH_RETRY[lang].format(words=words)
    return Generated("", model, None, template, words, cost, 2, False, notes)
