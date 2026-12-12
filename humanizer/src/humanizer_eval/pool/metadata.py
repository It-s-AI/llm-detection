"""Per-text public metadata: stable id, length bin, register; genre proportions (spec Q-2).

Register heuristic (dev, deterministic, documented in docs/design/02-pool.md):

    informal = 1.5*contractions + 0.5*first/second-person pronouns + 2*'!' + 0.5*'?' + 1*'...'
             + 3*colloquial words + 3*lowercase 'i' + 3*emoticons            (all per 100 words)
    formal   = 1*nominalizations (-tion, -ment, -ity, -ness, -ance, -ence, -ism, -ology)
             + 2*academic connectors (however, therefore, moreover, ...) + 0.3*words of >= 9 letters
    score    = informal - formal;   register = "informal" if score > REGISTER_THRESHOLD else "formal"

It is a cheap proxy (e.g. polite business email lands near the threshold); the raw ``register_score`` is
stored so the threshold can be changed without a rebuild.

Arabic (design 08; computed on ``lang.fold``-ed text, Arabic has no contractions or case):

    informal = 3*dialect markers (مش، ايش، شو، هيك، عشان، دلوقتي، كده، بدي، ليش، يعني, ...)
             + 0.5*first/second-person pronouns + 2*'!' + 0.5*'?' + 1*'...' + 3*emoji/laughter
             + 2*letter elongation ("جمييييل")                                 (all per 100 words)
    formal   = 2*bookish connectives (وبالتالي، علاوة على ذلك، فضلا عن، إلا أن، من ناحية أخرى، حيث إن, ...)
             + 1*masdar-pattern words (استفعال، افتعال، انفعال، تفعيل، مفاعلة)
    score    = informal - formal;   informal if score > REGISTER_THRESHOLD_AR
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass

from humanizer_eval.lang import fold, words

LengthBins = tuple[tuple[int, int, str], ...]

#: default pool length window (D-55, Q-9); a build can choose another one (``BuildConfig.min_words``)
DEFAULT_MIN_WORDS = 150
DEFAULT_MAX_WORDS = 350
LENGTH_BIN_WIDTH = 50


def make_length_bins(min_words: int, max_words: int, width: int = LENGTH_BIN_WIDTH) -> LengthBins:
    """Bins of ``width`` words from ``min_words``; the last bin is closed at ``max_words``
    (150-350 -> 150-199, 200-249, 250-299, 300-350)."""
    if not 0 < min_words < max_words or width <= 0:
        raise ValueError(f"bad length window {min_words}-{max_words} (bin width {width})")
    starts = list(range(min_words, max_words, width))
    if len(starts) > 1 and max_words - starts[-1] < width // 2:
        starts.pop()  # a stub shorter than half a bin joins the previous bin
    ends = [s - 1 for s in starts[1:]] + [max_words]
    return tuple((lo, hi, f"{lo}-{hi}") for lo, hi in zip(starts, ends, strict=True))


LENGTH_BINS: LengthBins = make_length_bins(DEFAULT_MIN_WORDS, DEFAULT_MAX_WORDS)
LENGTH_BIN_LABELS: tuple[str, ...] = tuple(b[2] for b in LENGTH_BINS)

#: Q-2: shares of the production distribution measured by the owner (2026-11, 2000 English texts submitted to
#: the humanizer; the "other" bucket ignored). email_letter (Q-11) and application (owner decision 2026-11-10)
#: stay in the pool but are out of the mix.
#: Weights are relative (they sum to 0.813); ``configs/period.json`` holds the same numbers in percent.
DEFAULT_GENRE_PROPORTIONS: dict[str, float] = {
    "academic": 0.39,
    "essay": 0.15,
    "business_marketing": 0.07,
    "forum_qa": 0.06,
    "homework_answer": 0.06,
    "article_blog": 0.045,
    "creative": 0.022,
    "review": 0.009,
    "news": 0.007,
}

REGISTERS: tuple[str, ...] = ("formal", "informal")
REGISTER_THRESHOLD = 0.0


def word_count(text: str) -> int:
    return len(text.split())


def length_bin(n_words: int, bins: LengthBins = LENGTH_BINS) -> str:
    for lo, hi, label in bins:
        if lo <= n_words <= hi:
            return label
    raise ValueError(f"{n_words} words is outside the pool length range {bins[0][0]}-{bins[-1][1]}")


def text_id(text: str) -> str:
    """Stable content id: first 20 hex chars of sha256 over the UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


# --------------------------------------------------------------------------- register
_CONTRACTION = re.compile(
    r"\b\w+(?:n't|'m|'re|'ve|'ll|'d)\b|\b(?:it|that|there|what|let|here|he|she|who)'s\b", re.IGNORECASE
)
_FIRST_SECOND = re.compile(r"\b(?:i|me|my|mine|myself|you|your|yours|yourself|yourselves)\b", re.IGNORECASE)
_LOWER_I = re.compile(r"(?:^|\s)i(?:\s|'|$)")
_EMOTICON = re.compile(r"(?::|;|=)-?[()DPp]|\^_\^|<3|\bxD\b")
_COLLOQUIAL = frozenset(
    """
    lol lmao omg btw imo imho tbh gonna wanna gotta kinda sorta yeah yep yup nope nah ok okay hey
    dude guys stuff awesome cool totally haha hahaha wow ugh meh cuz coz ya y'all
    """.split()
)
_CONNECTORS = frozenset(
    """
    however therefore moreover furthermore thus hence whereas consequently nevertheless nonetheless
    additionally accordingly respectively notably whereby regarding
    """.split()
)
_NOMINAL = re.compile(r"\b[a-z]{3,}(?:tion|sion|ment|ity|ness|ance|ence|ism|ology)s?\b")


def register_score(text: str, lang: str = "en") -> float:
    if lang == "ar":
        return register_score_ar(text)
    t = text.replace("’", "'")
    words = re.findall(r"[A-Za-z']+", t)
    n = max(len(words), 1)
    lower = [w.lower() for w in words]
    per100 = 100.0 / n
    informal = (
        1.5 * len(_CONTRACTION.findall(t))
        + 0.5 * len(_FIRST_SECOND.findall(t))
        + 2.0 * t.count("!")
        + 0.5 * t.count("?")
        + 1.0 * t.count("...")
        + 3.0 * sum(w in _COLLOQUIAL for w in lower)
        + 3.0 * len(_LOWER_I.findall(t))
        + 3.0 * len(_EMOTICON.findall(t))
    ) * per100
    formal = (
        1.0 * len(_NOMINAL.findall(t.lower()))
        + 2.0 * sum(w in _CONNECTORS for w in lower)
        + 0.3 * sum(len(w) >= 9 for w in words)
    ) * per100
    return round(informal - formal, 4)


def register_threshold(lang: str = "en") -> float:
    return REGISTER_THRESHOLD_AR if lang == "ar" else REGISTER_THRESHOLD


def register(text: str, threshold: float | None = None, lang: str = "en") -> str:
    t = register_threshold(lang) if threshold is None else threshold
    return "informal" if register_score(text, lang) > t else "formal"


# --------------------------------------------------------------------------- register (Arabic)
#: calibrated on pool-ar-v1 (docs/reports/16-arabic-pool.md): forum/review mostly informal, academic/news
#: almost all formal
REGISTER_THRESHOLD_AR = 0.0

# dialect function words (folded spelling); only words that are not also common MSA words
_AR_DIALECT = frozenset(
    fold(w, "ar")
    for w in """
    مش مو موش ايش إيش شو شنو وش ليش ليه هيك هيكي كده كدا كدة دلوقتي دلوقت عشان علشان عشانك بدي بدك بدنا
    يعني اللي إللي ازاي إزاي إزيك ازيك عايز عايزة عاوز عاوزة هلق هلأ هلا منيح كتير كتيرة هاد هادا هادي
    هاي احنا إحنا انتو إنتو انتوا خلاص زي زيي اوي أوي بس مافي مفيش مفيش ماكو اكو هسه هسع ياريت
    والله ولله بجد بردو برضو برضه برده طيب ايوه أيوه ايوة اه آه لسه لسا لسة كمان حاجات ماعرفش مابعرف
    بعرف بعرفش هيدا هيدي شوي شوية شويه تبع تبعي تبعك مشان منشان يلا يالله ياخي ههه هههه ههههه
    اوكي اوكى سوري ياجماعة ياشباب
    """.split()
)
_AR_PRONOUN = frozenset(
    fold(w, "ar")
    for w in "أنا انا أنت انت أنتِ انتي أنتم انتم أنتما أنتن نحن احنا إحنا لي لك عندي عندك معي معك".split()
)
_AR_CONNECTIVES = tuple(
    fold(p, "ar")
    for p in (
        "وبالتالي",
        "بالتالي",
        "علاوة على ذلك",
        "فضلا عن",
        "إلا أن",
        "الا ان",
        "من ناحية أخرى",
        "من جهة أخرى",
        "حيث إن",
        "حيث أن",
        "إذ إن",
        "كما أن",
        "بالإضافة إلى",
        "إضافة إلى",
        "ومن ثم",
        "ومن ثمّ",
        "في حين",
        "وفقا ل",
        "نظرا ل",
        "بناء على",
        "على الرغم من",
        "فيما يتعلق",
        "تجدر الإشارة",
        "وعليه",
        "لذا فإن",
        "مما يؤدي",
        "ولا سيما",
        "لا سيما",
        "بيد أن",
    )
)
_AR_CONNECTIVE_RE = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(p) for p in _AR_CONNECTIVES) + r")(?!\w)")
# masdar (verbal noun) patterns of derived forms, on a word stripped of proclitics و/ف/ب/ل/ك + ال
_AR_MASDAR = re.compile(r"^(?:است..ا.|ا.ت.ا.|ان..ا.|ت..ي.|م.ا..ه|ت.ا..)(?:ه|ات)?$")
_AR_PROCLITIC = re.compile(r"^(?:[وف]?(?:[بلك])?ال|[وف]?[بلك]|[وف])(?=...)")
_AR_ELONGATION = re.compile(r"([ء-ي])\1{2,}")
_EMOJI = re.compile("[\U0001f300-\U0001faff\u2600-\u27bf]")
_AR_LAUGH = re.compile(r"(?:ه){3,}|(?:خخخ)")


def register_score_ar(text: str) -> float:
    """Arabic register score (formula in the module docstring); positive leans informal."""
    f = fold(text, "ar")
    toks = words(text, "ar")
    n = max(len(toks), 1)
    per100 = 100.0 / n
    informal = (
        3.0 * sum(t in _AR_DIALECT for t in toks)
        + 0.5 * sum(t in _AR_PRONOUN for t in toks)
        + 2.0 * f.count("!")
        + 0.5 * f.count("?")
        + 1.0 * (f.count("...") + f.count("…"))
        + 3.0 * (len(_EMOJI.findall(text)) + len(_AR_LAUGH.findall(f)))
        + 2.0 * len(_AR_ELONGATION.findall(f))
    ) * per100
    formal = (
        2.0 * len(_AR_CONNECTIVE_RE.findall(f))
        + 1.0 * sum(bool(_AR_MASDAR.match(_AR_PROCLITIC.sub("", t))) for t in toks)
    ) * per100
    return round(informal - formal, 4)


DIALECT_MIN_MARKERS = 3
DIALECT_MIN_PER100 = 1.5


def dialect_tag(text: str) -> bool:
    """Cheap dialect tag of an Arabic text (statistics only, not a filter): >= 3 dialect function words and
    >= 1.5 per 100 words. MSA texts with a quoted colloquial phrase stay untagged."""
    toks = words(text, "ar")
    n = sum(t in _AR_DIALECT for t in toks)
    return n >= DIALECT_MIN_MARKERS and n * 100.0 / max(len(toks), 1) >= DIALECT_MIN_PER100


# --------------------------------------------------------------------------- record
@dataclass
class TextRecord:
    text_id: str
    text: str
    genre: str
    source_id: str
    source_doc_id: str
    word_count: int
    length_bin: str
    register: str
    register_score: float
    date: str  # ISO date if the source has row-level dates, else ""
    date_evidence: str  # "row" | "dataset"
    cluster_id: str = ""
    cluster_label: str = ""
    lang: str = "en"  # design 08; pools written before the field read as English

    @classmethod
    def from_text(
        cls,
        text: str,
        *,
        genre: str,
        source_id: str,
        source_doc_id: str,
        date: str = "",
        date_evidence: str,
        bins: LengthBins = LENGTH_BINS,
        lang: str = "en",
    ) -> TextRecord:
        n = word_count(text)
        score = register_score(text, lang)
        return cls(
            text_id=text_id(text),
            text=text,
            genre=genre,
            source_id=source_id,
            source_doc_id=source_doc_id,
            word_count=n,
            length_bin=length_bin(n, bins),
            register="informal" if score > register_threshold(lang) else "formal",
            register_score=score,
            date=date,
            date_evidence=date_evidence,
            lang=lang,
        )

    def to_row(self) -> dict:
        return asdict(self)


RECORD_FIELDS: tuple[str, ...] = tuple(TextRecord.__dataclass_fields__)
PUBLIC_FIELDS: tuple[str, ...] = tuple(f for f in RECORD_FIELDS if f != "text")
