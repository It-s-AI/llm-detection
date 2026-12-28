"""G0: text normalization as a *transformation* (D-40) + length limit.

Everything downstream (detectors, judges, the product) sees the normalized text,
so invisible-character / homoglyph tricks simply stop having any effect.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from humanizer_eval.lang import check_lang


# Character classes are built from explicit code points so that no formatter or
# editor can silently turn escapes into invisible literal characters in this file.
def _cls(*items: int | range) -> str:
    cps: list[int] = []
    for it in items:
        cps.extend(it if isinstance(it, range) else [it])
    return "[" + "".join(re.escape(chr(c)) for c in cps) + "]"


# zero-width, joiners, word joiner, invisible operators, BOM, soft hyphen, bidi controls
_INVISIBLE = re.compile(
    _cls(
        0x00AD,
        0x034F,
        0x061C,
        0x115F,
        0x1160,
        0x17B4,
        0x17B5,
        0x180E,
        range(0x200B, 0x2010),
        range(0x202A, 0x202F),
        range(0x2060, 0x2065),
        range(0x2066, 0x2070),
        0x3164,
        0xFEFF,
        0xFFA0,
    )
)
_SPACES = re.compile(_cls(0x20, 0x09, 0x00A0, 0x1680, range(0x2000, 0x200B), 0x202F, 0x205F, 0x3000) + "+")
_MANY_NEWLINES = re.compile(r"\n{3,}")

# Cyrillic / Greek letters that render like Latin ones (applied only to Latin-script words).
_HOMOGLYPHS = str.maketrans(
    {
        "\u0430": "a",  # Cyrillic Small A
        "\u0435": "e",  # Cyrillic Small Ie
        "\u043e": "o",  # Cyrillic Small O
        "\u0440": "p",  # Cyrillic Small Er
        "\u0441": "c",  # Cyrillic Small Es
        "\u0443": "y",  # Cyrillic Small U
        "\u0445": "x",  # Cyrillic Small Ha
        "\u0456": "i",  # Cyrillic Small Byelorussian-Ukrainian I
        "\u0458": "j",  # Cyrillic Small Je
        "\u0455": "s",  # Cyrillic Small Dze
        "\u0501": "d",  # Cyrillic Small Komi De
        "\u0261": "g",  # Latin Small Script G
        "\u04bb": "h",  # Cyrillic Small Shha
        "\u04cf": "l",  # Cyrillic Small Palochka
        "\u051b": "q",  # Cyrillic Small Qa
        "\u051d": "w",  # Cyrillic Small We
        "\u0410": "A",  # Cyrillic Capital A
        "\u0412": "B",  # Cyrillic Capital Ve
        "\u0415": "E",  # Cyrillic Capital Ie
        "\u041a": "K",  # Cyrillic Capital Ka
        "\u041c": "M",  # Cyrillic Capital Em
        "\u041d": "H",  # Cyrillic Capital En
        "\u041e": "O",  # Cyrillic Capital O
        "\u0420": "P",  # Cyrillic Capital Er
        "\u0421": "C",  # Cyrillic Capital Es
        "\u0422": "T",  # Cyrillic Capital Te
        "\u0425": "X",  # Cyrillic Capital Ha
        "\u0423": "Y",  # Cyrillic Capital U
        "\u0406": "I",  # Cyrillic Capital Byelorussian-Ukrainian I
        "\u0408": "J",  # Cyrillic Capital Je
        "\u0405": "S",  # Cyrillic Capital Dze
        "\u03bf": "o",  # Greek Small Omicron
        "\u03b1": "a",  # Greek Small Alpha
        "\u03bd": "v",  # Greek Small Nu
        "\u03c1": "p",  # Greek Small Rho
        "\u03c4": "t",  # Greek Small Tau
        "\u03b9": "i",  # Greek Small Iota
        "\u03ba": "k",  # Greek Small Kappa
        "\u03c5": "u",  # Greek Small Upsilon
        "\u0391": "A",  # Greek Capital Alpha
        "\u0392": "B",  # Greek Capital Beta
        "\u0395": "E",  # Greek Capital Epsilon
        "\u0396": "Z",  # Greek Capital Zeta
        "\u0397": "H",  # Greek Capital Eta
        "\u0399": "I",  # Greek Capital Iota
        "\u039a": "K",  # Greek Capital Kappa
        "\u039c": "M",  # Greek Capital Mu
        "\u039d": "N",  # Greek Capital Nu
        "\u039f": "O",  # Greek Capital Omicron
        "\u03a1": "P",  # Greek Capital Rho
        "\u03a4": "T",  # Greek Capital Tau
        "\u03a5": "Y",  # Greek Capital Upsilon
        "\u03a7": "X",  # Greek Capital Chi
        "\u03f2": "c",  # Greek Lunate Sigma
        "\u03f9": "C",  # Greek Capital Lunate Sigma
        "\u03f3": "j",  # Greek Letter Yot
        "\u04af": "y",  # Cyrillic Small Straight U
        "\u04ae": "Y",  # Cyrillic Capital Straight U
        "\u0475": "v",  # Cyrillic Small Izhitsa
        "\u0585": "o",  # Armenian Small Oh
        "\u0555": "O",  # Armenian Capital Oh
        "\u057d": "u",  # Armenian Small Seh
        "\u054d": "U",  # Armenian Capital Seh
        "\u0578": "n",  # Armenian Small Vo
        "\u0570": "h",  # Armenian Small Ho
        "\u0581": "g",  # Armenian Small Co
        "\u0566": "q",  # Armenian Small Za
        "\u0131": "i",  # Latin Small Dotless I
        "\u0237": "j",  # Latin Small Dotless J
        "\u0251": "a",  # Latin Small Alpha
        "\u0269": "i",  # Latin Small Iota
    }
)
# Latin small capitals (NFKC keeps them): rendered like the lowercase letter
_SMALL_CAPS = {
    "\u1d00": "a", "\u0299": "b", "\u1d04": "c", "\u1d05": "d", "\u1d07": "e", "\ua730": "f",
    "\u0262": "g", "\u029c": "h", "\u026a": "i", "\u1d0a": "j", "\u1d0b": "k", "\u029f": "l",
    "\u1d0d": "m", "\u0274": "n", "\u1d0f": "o", "\u1d18": "p", "\ua7af": "q", "\u0280": "r",
    "\ua731": "s", "\u1d1b": "t", "\u1d1c": "u", "\u1d20": "v", "\u1d21": "w", "\u028f": "y",
    "\u1d22": "z",
}  # fmt: skip
# Lisu letters that render like Latin capitals
_LISU = {
    "\ua4d0": "B", "\ua4d1": "P", "\ua4d2": "d", "\ua4d3": "D", "\ua4d4": "T", "\ua4d6": "G", "\ua4d7": "K",
    "\ua4d9": "J", "\ua4da": "C", "\ua4dc": "Z", "\ua4dd": "F", "\ua4df": "M", "\ua4e0": "N", "\ua4e1": "L",
    "\ua4e2": "S", "\ua4e3": "R", "\ua4e6": "V", "\ua4e7": "H", "\ua4ea": "W", "\ua4eb": "X", "\ua4ec": "Y",
    "\ua4ee": "A", "\ua4f0": "E", "\ua4f2": "I", "\ua4f3": "O", "\ua4f4": "U",
}  # fmt: skip
# Cherokee capitals that render like Latin letters; the Cherokee small letters (U+AB70..U+ABBF, which NFKC
# keeps) render like small capitals of the same letters: mapped to the lowercase letter
_CHEROKEE = {
    "\u13a0": "D", "\u13a1": "R", "\u13a2": "T", "\u13a5": "i", "\u13a9": "Y", "\u13aa": "A", "\u13ab": "J",
    "\u13ac": "E", "\u13b3": "W", "\u13b7": "M", "\u13bb": "H", "\u13bd": "Y", "\u13c0": "G", "\u13c2": "h",
    "\u13c3": "Z", "\u13cf": "b", "\u13d2": "R", "\u13d4": "W", "\u13d5": "S", "\u13da": "S", "\u13de": "L",
    "\u13df": "C", "\u13e2": "P", "\u13e6": "K", "\u13e7": "d", "\u13f4": "B",
}  # fmt: skip
_HOMOGLYPHS.update({ord(k): v for k, v in {**_SMALL_CAPS, **_LISU, **_CHEROKEE}.items()})
_HOMOGLYPHS.update({ord(k) - 0x13A0 + 0xAB70: v.lower() for k, v in _CHEROKEE.items() if ord(k) < 0x13F0})
_LATIN = re.compile(r"[A-Za-z]")
_NONLATIN_LETTER = re.compile(
    _cls(0x0131, 0x0237, range(0x0250, 0x02B0), range(0x0370, 0x0590), range(0x13A0, 0x1400),
         range(0x1D00, 0x1D2C), range(0xA4D0, 0xA500), range(0xA730, 0xA732), 0xA7AF, range(0xAB70, 0xABC0))
)  # fmt: skip
#: letters of a word written only with look-alikes of Latin letters (and ASCII letters)
_LOOKALIKE_OR_LATIN = frozenset(chr(c) for c in _HOMOGLYPHS) | frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
)

# Arabic (design 08, docs/design/04-gates.md "Arabic"): G0 removes only what is an evasion trick, never the
# ordinary variation of human Arabic writing (inputs and the human reference are not normalized this way, so
# erasing that variation from outputs alone would make "no harakat, ASCII digits" a signal of an output).
_AR_TATWEEL = chr(0x0640)
#: harakat proper: tanwin, fatha/damma/kasra, shadda, sukun, maddah, small marks, superscript alef (hamza
#: above/below U+0654/U+0655 are spelling, not vocalization: kept)
_AR_HARAKAT = re.compile(_cls(range(0x064B, 0x0654), range(0x0656, 0x0660), 0x0670))
_AR_MARK_RUN = re.compile(_AR_HARAKAT.pattern + "+")
#: Quranic annotation marks and honorific signs: not part of MSA prose
_AR_QURANIC = re.compile(_cls(range(0x0610, 0x061B), range(0x06D6, 0x06EE)))
#: Persian/Urdu/Kurdish letters that look like Arabic ones (an Arabic text does not use them)
_AR_LOOKALIKES = str.maketrans(
    {
        "\u06cc": "\u064a",  # Farsi yeh -> yeh
        "\u06a9": "\u0643",  # keheh -> kaf
        "\u06aa": "\u0643",  # swash kaf -> kaf
        "\u06c0": "\u0647",  # heh with yeh above -> heh
        "\u06c1": "\u0647",  # heh goal -> heh
        "\u06d5": "\u0647",  # ae -> heh
        "\u06be": "\u0647",  # heh doachashmee -> heh
        "\u06c3": "\u0629",  # teh marbuta goal -> teh marbuta
    }
)
#: Extended (Persian/Urdu) digits look like the Arabic-Indic ones (some identical, 4/5/6 differ): mapped
#: to the Arabic-Indic digits. Arabic-Indic and Western digits are both ordinary in Arabic: kept as written.
_AR_EXT_DIGITS = str.maketrans({chr(0x06F0 + i): chr(0x0660 + i) for i in range(10)})
_AR_LETTER = re.compile(_cls(range(0x0621, 0x064B), range(0x0671, 0x06D4)))
#: harakat that sit on no Arabic letter (on a space, a Latin letter, a digit): invisible junk
_AR_ORPHAN_MARKS = re.compile(
    "(?<!"
    + _cls(range(0x0621, 0x064B), range(0x0671, 0x06D4), range(0x064B, 0x0660), 0x0670)
    + ")"
    + _AR_MARK_RUN.pattern
)
#: share of Arabic letters carrying harakat above which ALL harakat are removed. Ordinary MSA prose marks
#: a few letters (shadda, tanwin on alef, a vowel that disambiguates): a few percent; fully vocalized
#: text: 60-90%.
#: Vocalizing an output beyond what people write changes how detectors tokenize it (an evasion trick).
AR_MAX_VOCALIZED_SHARE = 0.15
#: harakat on one letter: shadda + a vowel or tanwin at most; a longer stack is stacked junk, removed
AR_MAX_MARKS_PER_LETTER = 2


def _ar_marks(s: str, rep: NormalizationReport) -> str:
    """Arabic diacritics policy of G0 (see the comment above): Quranic marks, marks on no letter and stacks of
    more than two marks removed, repeated marks collapsed; ordinary partial vocalization kept; a text with
    more than ``AR_MAX_VOCALIZED_SHARE`` of its letters vocalized loses all its harakat."""
    s, n_q = _AR_QURANIC.subn("", s)
    s, n_orphan = _AR_ORPHAN_MARKS.subn("", s)

    def run(m: re.Match[str]) -> str:
        marks = "".join(dict.fromkeys(m.group()))  # the same mark twice on a letter -> once
        return marks if len(marks) <= AR_MAX_MARKS_PER_LETTER else ""

    s = _AR_MARK_RUN.sub(run, s)
    letters = len(_AR_LETTER.findall(s))
    marked = len(_AR_MARK_RUN.findall(s))
    if letters and marked / letters > AR_MAX_VOCALIZED_SHARE:
        s = _AR_HARAKAT.sub("", s)
        rep.notes.append(f"ar: {marked} of {letters} letters vocalized: harakat removed")
    if n_q or n_orphan:
        rep.notes.append(f"ar: {n_q} Quranic marks, {n_orphan} marks on no letter removed")
    return s


@dataclass
class NormalizationReport:
    changed_chars: int = 0
    removed_invisible: int = 0
    homoglyph_words: int = 0
    notes: list[str] = field(default_factory=list)


def _fix_homoglyph_word(word: str) -> str:
    """Look-alikes mapped in a Latin word that mixes in other scripts, and in a word whose every letter is a
    look-alike of a Latin one (a word with a letter that has no Latin look-alike is kept as written)."""
    if not _NONLATIN_LETTER.search(word):
        return word
    if _LATIN.search(word) or all(ch in _LOOKALIKE_OR_LATIN for ch in word if ch.isalpha()):
        return word.translate(_HOMOGLYPHS)
    return word


#: variation selectors, Mongolian free variation selectors, the braille blank: invisible to a reader
_SELECTORS = re.compile("[\ufe00-\ufe0f\U000e0100-\U000e01ef\u180b-\u180f\u2800]")


#: control characters (category Cc) other than tab and newline
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def normalize(text: str, lang: str = "en") -> tuple[str, NormalizationReport]:
    """G0 of one output; ``lang`` is the item's language ("en"/"ar"; an unknown code raises)."""
    lang = check_lang(lang)
    rep = NormalizationReport()
    original = text
    s = unicodedata.normalize("NFKC", text)
    s, rep.removed_invisible = _INVISIBLE.subn("", s)
    s, n_sel = _SELECTORS.subn("", s)  # invisible, category Mn/So: not caught by the Cf filter below
    rep.removed_invisible += n_sel
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n").replace("\u2029", "\n\n")
    s, n_ctl = _CONTROL.subn("", s)  # C0/C1 controls other than tab and newline (as pool/clean.py)
    rep.removed_invisible += n_ctl
    # remaining format characters (category Cf) other than newlines/tabs
    s = "".join(ch for ch in s if unicodedata.category(ch) not in ("Cf", "Cs"))  # Cs: lone surrogates
    if lang == "ar":
        s = s.replace(_AR_TATWEEL, "")
        s = _ar_marks(s, rep)
        s = s.translate(_AR_LOOKALIKES).translate(_AR_EXT_DIGITS)
    # Latin words with Cyrillic/Greek look-alikes, in either language (Arabic texts quote Latin names too)
    words = re.split(r"(\s+)", s)
    fixed = [_fix_homoglyph_word(w) for w in words]
    rep.homoglyph_words = sum(1 for a, b in zip(words, fixed, strict=True) if a != b)
    s = "".join(fixed)
    lines = [_SPACES.sub(" ", ln).strip() for ln in s.split("\n")]
    s = _MANY_NEWLINES.sub("\n\n", "\n".join(lines)).strip()
    rep.changed_chars = sum(1 for a, b in zip(original, s, strict=False) if a != b) + abs(
        len(original) - len(s)
    )
    return s, rep


_SENT_END = re.compile(r"(?<=[.!?…؟])\s+")  # ؟: the Arabic question mark


#: characters per output relative to the input's (on top of the word cap): long "words" (joined by
#: non-space characters) would otherwise make the judges' cost per output unbounded
CHAR_RATIO_OVER_WORDS = 1.25
#: lines per output relative to the input's: one word per line made hundreds of "sentences", more than a
#: judge reply can hold, and the judge failure counted as our outage
LINE_RATIO = 2


def _limit_lines(output: str, input_text: str) -> tuple[str, bool]:
    n_in = len([ln for ln in input_text.split("\n") if ln.strip()])
    cap = LINE_RATIO * n_in + 2
    if len([ln for ln in output.split("\n") if ln.strip()]) <= cap:
        return output, False
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", output) if p.strip()]  # single newlines joined
    if len(paras) > cap:
        paras = [" ".join(paras)]
    return "\n\n".join(paras), True


def apply_length_limit(output: str, input_text: str, max_ratio: float = 1.3) -> tuple[str, bool]:
    """Truncate `output` to at most `max_ratio` x the input's word count (and characters), preferring a
    sentence end; more lines than ``LINE_RATIO`` x the input's are joined. Returns (text, truncated)."""
    output, relined = _limit_lines(output, input_text)
    limit = max(1, int(len(input_text.split()) * max_ratio))
    char_limit = max(200, int(len(input_text) * max_ratio * CHAR_RATIO_OVER_WORDS))
    words = output.split()
    if len(words) <= limit and len(output) <= char_limit:
        return output, relined
    clipped = " ".join(words[:limit])[:char_limit]
    parts = _SENT_END.split(clipped)
    if len(parts) > 1 and len(" ".join(parts[:-1])) >= 0.8 * len(clipped):
        clipped = " ".join(parts[:-1])
    return clipped, True
