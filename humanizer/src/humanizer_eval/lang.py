"""Languages of the competition and the language-aware text primitives shared by the pool, the period
builder and the gates (design 08).

English is the default everywhere, so data written before the Arabic track (no ``lang`` field) reads as
English. Arabic has no letter case, its own punctuation (``، ؛ ؟``) and spelling variation that is not an
error (hamza on alef, final yeh/alef maqsura, teh marbuta/heh, optional diacritics, tatweel, Arabic-Indic
digits): ``fold`` erases all of it, for *comparing* texts only (dedup keys, quote matching, token sets).
"""

from __future__ import annotations

import re

LANGS: tuple[str, ...] = ("en", "ar")
DEFAULT_LANG = "en"
LANG_NAMES = {"en": "English", "ar": "Arabic"}


def check_lang(lang: str | None) -> str:
    """``None``/empty -> the default; an unknown code raises (a typo must not silently become English)."""
    if not lang:
        return DEFAULT_LANG
    if lang not in LANGS:
        raise ValueError(f"unknown language {lang!r}; known: {', '.join(LANGS)}")
    return lang


# --------------------------------------------------------------------------- Arabic folding
AR_TATWEEL = "ـ"
#: harakat, Quranic marks, superscript alef, small high signs
AR_DIACRITICS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭ]")
_AR_FOLD = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ة": "ه",
        "ؤ": "و",
        "ئ": "ي",
        "ی": "ي",  # Persian yeh
        "ک": "ك",  # keheh
        "ھ": "ه",
        "ۀ": "ه",
        "ە": "ه",
        "،": ",",
        "؛": ";",
        "؟": "?",
        "«": '"',
        "»": '"',
        "٪": "%",
        **{chr(0x0660 + i): str(i) for i in range(10)},  # Arabic-Indic digits
        **{chr(0x06F0 + i): str(i) for i in range(10)},  # Extended Arabic-Indic digits
    }
)
_ARABIC_LETTER = re.compile("[ء-يٱ-ۓ]")


def ar_fold(text: str) -> str:
    """Erase Arabic spelling variation that is not an error: tatweel, diacritics, hamza/alef forms,
    final yeh, teh marbuta, Persian look-alikes, Arabic punctuation and digits."""
    return AR_DIACRITICS.sub("", text.replace(AR_TATWEEL, "")).translate(_AR_FOLD)


def fold(text: str, lang: str = DEFAULT_LANG) -> str:
    """Comparison form of a text: lower case, plus ``ar_fold`` for Arabic (also harmless on English)."""
    s = text.lower()
    return ar_fold(s) if lang == "ar" else s


_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def words(text: str, lang: str = DEFAULT_LANG) -> list[str]:
    """Word tokens of the folded text (Unicode letters and digits; English keeps ``don't`` whole)."""
    return _WORD.findall(fold(text, lang))


def arabic_share(text: str) -> float:
    """Share of letters that are Arabic (0 for a text without letters)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if _ARABIC_LETTER.match(c)) / len(letters)


# --------------------------------------------------------------------------- sentences
#: sentence-final punctuation of both languages (Arabic question mark included)
SENT_END_CHARS = ".!?…؟"
#: Arabic abbreviations that end in a period but do not end a sentence: د. (Dr), أ.د. (Prof), م. (AD /
#: engineer), هـ. (AH), ق.م. (BC), ص. (page), ج. (part), ت. (died / phone)
AR_ABBREV = frozenset({"د", "ا.د", "أ.د", "م", "هـ", "ه", "ق.م", "ص", "ج", "ت", "س", "ع"})
_AR_END = re.compile(r"[.!?…؟]+[\"'»”)\]]*(?=\s)")
_AR_LAST_TOKEN = re.compile(r"(\S+)$")


def split_sentences_ar(text: str) -> list[str]:
    """Deterministic Arabic sentence split: lines first, then after ``. ! ? … ؟`` followed by a space
    (Arabic has no capital letters to confirm a sentence start). A period after a known abbreviation or a
    single letter (an initial) does not end a sentence."""
    out: list[str] = []
    for line in re.split(r"\n+", text.strip()):
        line = line.strip()
        if not line:
            continue
        start = 0
        for m in _AR_END.finditer(line):
            head = line[start : m.start()].rstrip()
            last = _AR_LAST_TOKEN.search(head)
            token = last.group(1) if last else ""
            if line[m.start()] == "." and m.end() - m.start() == 1:
                bare = token.lstrip("(«\"'")
                if bare in AR_ABBREV or (len(bare) == 1 and bare.isalpha()):
                    continue
            seg = line[start : m.end()].strip()
            if seg:
                out.append(seg)
            start = m.end()
        tail = line[start:].strip()
        if tail:
            out.append(tail)
    return out
