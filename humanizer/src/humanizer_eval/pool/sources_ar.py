"""Arabic sources of the human pool (design 08; research: docs/reports/15-arabic-sources.md; build report:
docs/reports/16-arabic-pool.md). Imported into ``sources.SOURCES`` / ``sources.REJECTED``.

Date evidence follows the English rules (D-50): a per-row date filtered ``< 2022-01-01`` (FineWeb-2 crawl
time, Abu El-Khair publication date, Al Jazeera ``published``, ASJP ``publication_date``) or the release /
collection date of the whole corpus. On top of the date, Arabic needs a **translation guard** (report 15,
section 0: before 2022 the Arabic web already held many machine- and human-translated pages): the URL
blocklist of ``fineweb_ar`` (TripAdvisor & co, UN/NGO/multinational sites, ``/translation/`` sections,
``/ar/`` editions of foreign company sites), the translator-marker rule ``translation_marker`` below, the
Latin-word cap of ``clean.check_quality`` and, for Hindawi books, the ``translator`` attribution field plus
an allowlist of native authors who died before 2000. Wikipedia is not used.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

from humanizer_eval.lang import AR_DIACRITICS, AR_TATWEEL, fold, words
from humanizer_eval.pool.clean import adult_or_spam
from humanizer_eval.pool.fineweb_ar import FINEWEB_CONFIG, FINEWEB_ID
from humanizer_eval.pool.sources import RejectedSource, Source, parse_date

# --------------------------------------------------------------------------- dates
_AR_MONTHS = {
    fold(m, "ar"): i
    for names, i in (
        ("يناير جانفي", 1),
        ("فبراير شباط فيفري", 2),
        ("مارس آذار اذار", 3),
        ("أبريل ابريل إبريل نيسان أفريل افريل", 4),
        ("مايو أيار ايار ماي", 5),
        ("يونيو يونيه حزيران جوان", 6),
        ("يوليو يوليه تموز جويلية", 7),
        ("أغسطس اغسطس آب أوت اوت", 8),
        ("سبتمبر أيلول ايلول", 9),
        ("أكتوبر اكتوبر", 10),
        ("نوفمبر", 11),
        ("ديسمبر", 12),
    )
    for m in names.split()
}
# two-word Levantine month names
_AR_MONTH_PAIRS = {
    fold("كانون الثاني", "ar"): 1,
    fold("تشرين الأول", "ar"): 10,
    fold("تشرين الثاني", "ar"): 11,
    fold("كانون الأول", "ar"): 12,
}
_ISO_DATE = re.compile(r"(?<!\d)((?:19|20)\d\d)[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
_DMY_DATE = re.compile(r"(?<!\d)(\d{1,2})[-/.](\d{1,2})[-/.]((?:19|20)\d\d)(?!\d)")
_NAMED_DATE = re.compile(r"(?<!\d)(\d{1,2})\s*([^\d\s]+(?:\s[^\d\s]+)?)\s*((?:19|20)\d\d)")


def _mk(y: int, m: int, d: int) -> datetime | None:
    try:
        return datetime(y, m, d, tzinfo=UTC)
    except ValueError:
        return None


def parse_arabic_date(value: object) -> datetime | None:
    """Gregorian date in an Arabic date string (Hijri years 13xx-14xx are ignored by construction):
    ``تاريخ النشر: الثلاثاء 01 يناير 2008``, ``الخميس 1424-11-16 هـ الموافق 2004-01-08 م``,
    ``18/04/2005``, ``الخميس 27 كانون الثاني 2005 - العدد 1816``; None if there is none."""
    if value is None:
        return None
    s = fold(str(value), "ar")
    for m in _ISO_DATE.finditer(s):
        if dt := _mk(int(m.group(1)), int(m.group(2)), int(m.group(3))):
            return dt
    for m in _NAMED_DATE.finditer(s):
        name = m.group(2).strip()
        month = _AR_MONTH_PAIRS.get(name) or _AR_MONTHS.get(name.split(" ")[-1]) or _AR_MONTHS.get(name)
        if month and (dt := _mk(int(m.group(3)), month, int(m.group(1)))):
            return dt
    for m in _DMY_DATE.finditer(s):
        if dt := _mk(int(m.group(3)), int(m.group(2)), int(m.group(1))):
            return dt
    return None


def rfc2822_date(value: object) -> datetime | None:
    try:
        dt = parsedate_to_datetime(str(value))
    except (TypeError, ValueError, IndexError):
        return parse_date(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


# --------------------------------------------------------------------------- text rules
#: a line that credits a translator / names a foreign original (the page is a translation)
_TRANSLATION_LINE = re.compile(
    r"^[\s\-–—•*:(«]*(?:ترجم[ةه](?:\s|:|$)|ترجم[ةه] و\s?تحرير|المترجم|مترجم(?:\s|:|$)|ترجمها"
    r"|ترجمه\s*:|نقل[هت]? [إا]لى العربي[ةه]"
    r"|عن الإنجليزي[ةه]|عن الانجليزي[ةه]|عن الفرنسي[ةه]|translated by|translation)",
    re.IGNORECASE,
)
#: a piece that retells a foreign outlet's article ("in a report published by the American magazine X")
_FOREIGN_REPORT = re.compile(
    r"(?:تقرير|تقريرها|تقريره|مقال|مقالها|مقاله|مقابلة"
    r"|دراسة)\s(?:لها\s|له\s)?(?:الذي\s|التي\s)?(?:نشره|نشرته|نشرها)"
    r"\s(?:موقع|مجلة|صحيفة|وكالة|شبكة)\s[^.،]{0,40}?(?:الأمريكي"
    r"|الأميركي|البريطاني|الفرنسي|الروسي|الألماني|الإسباني"
    r"|الإيطالي|الكندي|الأسترالي|الهندي|الياباني|الصيني|الإسرائيلي|التركي)"
)
_TRANSLATION_PHRASE = re.compile(
    r"مقال مترجم|ترجم[ةه] خاص[ةه]|ترجم[ةه] (?:موقع|فريق)|ترجمة:|ترجمه:|مترجم عن|مترجمة عن"
)


def translation_marker(text: str) -> bool:
    """A credited translation: a translator line, or a phrase like ``مقال مترجم`` / ``ترجمة:``."""
    if _TRANSLATION_PHRASE.search(text) or _FOREIGN_REPORT.search(text):
        return True
    lines = [ln for ln in text.split("\n") if ln.strip()]
    return any(_TRANSLATION_LINE.search(ln) for ln in lines[:4] + lines[-4:])


# ----------------------------------------------------------------- translation guard (owner, 2026-12-11)
# A translation in the human pool is the one error that makes the benchmark's target wrong (translated
# prose reads like AI text), so it is ruled out harder than any other defect. The blind reviews of v3-v5
# (report 16) found translations without any marker: retold foreign wire stories (a NASA launch, a Chinese
# rate cut), syndicated foreign op-eds (India's economy, NATO), press reviews of foreign papers, fatwa
# questions of converts abroad. A native text about events abroad is fine (owner, 2026-12-11); the rules
# below drop the signs of a translation: a foreign outlet or agency named as the source, a question asked
# from abroad, a host or section that publishes translations.
#: a question asked from abroad by a convert or a non-Arabic speaker: the site translated it
_ASKER_ABROAD = re.compile(
    r"لا (?:[أا]تكلم|[أا]تحدث|[أا]فهم|[أا]جيد|[أا]عرف) (?:اللغ[ةه] )?العربي[ةه]"
    r"|اعتنقت الإسلام|حديث(?:[ةه])? الإسلام|مسلم(?:[ةه])? جديد(?:[ةه])?"
    r"|[أا]سلمت (?:منذ|قبل|حديث)|بلاد الغرب|بلد (?:[أا]جنبي|غربي|كافر)"
    r"|دول[ةه] (?:[أا]جنبي[ةه]|غربي[ةه]|كافر[ةه])|[أا]وروبي[ةه]? مسلم|مسلم(?:[ةه])? [أا]وروبي"
)


def translation_guard(text: str, genre: str) -> str | None:
    """The translation guard of every Arabic source but reviews (a reader on a translated novel writes
    native Arabic) and Hindawi fiction (``hindawi_creative`` has its own): see the section comment."""
    if genre == "review":
        return None
    head = text[:8000]
    if genre in ("news", "business_marketing", "essay", "article_blog", "academic") and (
        _FOREIGN_OUTLET.search(head) or _FOREIGN_WIRE.search(head)
    ):
        return "foreign_outlet"
    if genre == "forum_qa" and _ASKER_ABROAD.search(head):
        return "asker_abroad"
    return None


#: opinion/magazine hosts that run translated syndicated columns (Washington Post / Bloomberg / Project
#: Syndicate services) or whole translation sections (blind review 2026-12-11: alittihad.ae carried 2 of 6
#: translated opinion texts; aljazeera.net's knowledgegate and press-review pages 2 more)
TRANSLATION_HOSTS: tuple[str, ...] = (
    "alittihad.ae",
    "aljarida.com",
    "alkhaleej.ae",
    "almodon.com",
    "ngmisr.com",
    "trtarabi.com",
    "sasapost.com",
)
_TRANSLATION_PATH = re.compile(
    r"aljazeera\.net/(?:knowledgegate|news/(?:politics|presstour|reportsandinterviews|international))"
    r"|/(?:translations?|tarjama|ترجمات|مترجم|ترجمة|world-press|presstour)(?:/|$)",
    re.I,
)


def translation_url(url: str) -> str | None:
    from humanizer_eval.pool.fineweb_ar import decode_url

    if host_in(url, TRANSLATION_HOSTS):
        return "translation_host"
    if _TRANSLATION_PATH.search(decode_url(url)):
        return "translation_path"
    return None


#: news-wire markers: a forum/blog post that is a copied news item
_NEWS_WIRE = re.compile(
    r"\((?:[أا] ?ف ?ب|واس|رويترز|قنا|وام|بنا|كونا|سانا|وفا|[أا] ?ش ?[أا]|د ?ب ?[أا]|يو ?بي ?[أا]ي|[أا]ب)\)"
    r"|وكال[ةه] (?:الأنباء|الانباء|[أا]نباء|رويترز|فرانس برس|الصحافة الفرنسية)|فرانس برس|[أا]سوشيتد برس"
    r"|^[^\n]{2,25}\s[-–—]\s(?:[أا]كد|قال|[أا]علن|كشف|[أا]فاد|ذكر)"
    r"|(?:[أا]فادت|ذكرت|نقلت) (?:صحيف[ةه]|وكال[ةه]|مصادر)|حسب ما [أا]فاد|بحسب ما ذكر|مراسل",
    re.MULTILINE,
)


def news_repost(text: str) -> bool:
    """Two or more news-wire markers in a non-news text: a copied news item (forum/blog reposts)."""
    return len(_NEWS_WIRE.findall(text[:4000])) >= 2


_RELIGIOUS = re.compile(
    "|".join(
        re.escape(fold(p, "ar"))
        for p in (
            "صلى الله عليه وسلم",
            "عليه السلام",
            "رضي الله عنه",
            "رضي الله عنها",
            "رضي الله عنهم",
            "رحمه الله",
            "سبحانه وتعالى",
            "عز وجل",
            "جل جلاله",
            "بسم الله الرحمن الرحيم",
            "قال تعالى",
            "قال الله",
            "قال رسول الله",
            "رواه",
            "حديث",
            "القرآن",
            "الآية",
            "ﷺ",
        )
    )
)
RELIGIOUS_MAX_PER100 = 1.2


def religious_density(text: str) -> float:
    """Religious formulas per 100 words (``صلى الله عليه وسلم``, ``رضي الله عنه``, ``رواه``,
    ``قال تعالى`` ...)."""
    n = max(len(text.split()), 1)
    return len(_RELIGIOUS.findall(fold(text, "ar"))) * 100.0 / n


_PRON_12 = frozenset(
    fold(w, "ar")
    for w in "أنا انا أنت انت انتي أنتم انتم نحن احنا عندي عندك لي لك معي معك رأيي رايي رأيك".split()
)


def conversational(text: str) -> bool:
    """A forum post that talks to people: a question, or first/second person words."""
    if "؟" in text or "?" in text:
        return True
    return sum(t in _PRON_12 for t in words(text, "ar")) >= 2


_ACADEMIC = frozenset(
    fold(w, "ar")
    for w in """
    الدراسة الدراسه البحث الباحث الباحثة الباحثون الباحثين النتائج نتائج الفرضية الفرضيات المنهج منهج العينة
    عينة الإحصائية الاحصائية إحصائية احصائية المتغيرات متغيرات الإطار النظري الدراسات السابقة المفاهيم مفهوم
    التحليل تحليل الإشكالية الاشكالية فرضيات توصلت توصل يهدف تهدف هدفت أهداف اهداف الأدبيات المصادر المراجع
    الظاهرة المقاربة النظرية نظرية دلالة الدلالة ارتباطية الارتباط المعرفي التجريبية الميدانية
    """.split()
)


def academic_markers(text: str) -> int:
    """Distinct research-vocabulary words (الدراسة، الباحث، النتائج، الفرضية، العينة ...)."""
    return len(set(words(text, "ar")) & _ACADEMIC)


def text_reject(text: str, genre: str, source: str = "") -> str | None:
    """Content rules of FineWeb-2 rows (before cleaning): translation, reposted news, religious share,
    forum conversation, academic vocabulary."""
    if translation_marker(text):
        return "translated"
    if why := translation_guard(text, genre):
        return why
    if genre not in ("news",) and news_repost(text):
        return "news_repost"
    if source != "fatwa" and religious_density(text[:6000]) > RELIGIOUS_MAX_PER100:
        return "religious"
    if genre == "forum_qa" and not conversational(text[:6000]):
        return "not_conversational"
    if genre == "academic" and academic_markers(text[:8000]) < 3:
        return "not_academic"
    return None


# --------------------------------------------------------------------------- preclean
_EN_DATE_LINE = re.compile(
    r"^\s*(?:(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day,?\s+)?(?:January|February|March|April|May|June|July"
    r"|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\s*$"
    r"|^\s*\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}"
    r"(?:\s+\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM|ص|م)?)?\s*$",
    re.IGNORECASE,
)
_AR_DATE_LINE = re.compile(
    r"^\s*(?:(?:ال)?(?:[أا]حد|[إا]ثنين|ثلاثاء|[أا]ربعاء|خميس|جمعة"
    r"|سبت)[،,]?\s*)?\d{1,2}\s+\S+\s+\d{4}\s*(?:[-–]\s*\d{1,2}:\d{2}.*)?$"
)
_MAWDOO3_BANNER = re.compile(
    r"موضوع قابل للتعديل|ساهم معنا|موضوع تعبير للاستفادة|[إا]ذا كان لديك [أا]ي ملاحظة|شارك بتعديل"
    r"|قم بتعديل الموضوع"
)
_SENT_END_AR = re.compile(r"[.!?؟…:»\"”)]\s*$")


_JOINED = re.compile(r"(?<=[ء-ي)»\"][.؟!])(?=[ء-ي«(])")
_HASHTAG = re.compile(r"#([^\s#]+)")


def fix_spacing_ar(text: str) -> str:
    """Crawl/scrape artifacts: a sentence glued to the next one (``فنيش).فقد``) gets its space back;
    hashtags (``#حزب_الله``) become plain words."""
    t = _JOINED.sub(" ", text)
    return _HASHTAG.sub(lambda m: m.group(1).replace("_", " "), t)


def hard_wrapped(text: str) -> bool:
    """A page whose lines were wrapped at a fixed width: >= 4 lines, >= 40% of them of >= 5 words that do
    not end a sentence."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    cut = sum(1 for ln in lines if len(ln.split()) >= 5 and not _SENT_END_AR.search(ln))
    return len(lines) >= 4 and cut >= 0.4 * len(lines)


def unwrap_ar(text: str) -> str:
    """Join hard-wrapped lines: a long line (>= 8 words) not ending a sentence continues on the next line;
    on a hard-wrapped page (``hard_wrapped``) every line that does not end a sentence does, however short
    (``سنوات عديدة من سوء`` / ``التخطيط والفساد ...``)."""
    out: list[str] = []
    min_words = 1 if hard_wrapped(text) else 8
    for line in text.split("\n"):
        s = line.strip()
        if out and out[-1] and s and len(out[-1].split()) >= min_words and not _SENT_END_AR.search(out[-1]):
            out[-1] = out[-1] + " " + s
        else:
            out.append(s)
    return fix_spacing_ar("\n".join(out))


def clean_web_ar(text: str) -> str:
    """FineWeb-2 page text: drop date header lines (English and Arabic), mawdoo3 banners and a leading
    title line (a short line without sentence punctuation), then unwrap hard-wrapped lines."""
    lines = [
        ln
        for ln in (text or "").split("\n")
        if not (_EN_DATE_LINE.search(ln) or _AR_DATE_LINE.search(ln) or _MAWDOO3_BANNER.search(ln))
    ]
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and len(lines[0].split()) <= 12 and not _SENT_END_AR.search(lines[0]):
        lines = lines[1:]
    return unwrap_ar("\n".join(lines))


_CITE_MARK = re.compile(r"\s?\[[0-9٠-٩]{1,3}\]")


_ITEM_LINE = re.compile(r"^\s*(?:[-–•*·]|[0-9٠-٩]{1,2}\s*[-.)]?\s)")


def _drop_items_and_headings(text: str) -> str:
    """Drop list items / table-of-contents entries / poem hemistichs (lines starting with a dash, bullet or
    a number) and section headings (short lines without sentence punctuation), *before* unwrapping."""
    lines = [
        ln
        for ln in (text or "").split("\n")
        if not _ITEM_LINE.match(ln)
        and not (ln.strip() and len(ln.split()) <= 8 and not _SENT_END_AR.search(ln))
    ]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


#: self-promotion and video chrome of informational sites (``طالع مقالة ...``, ``تابع الفيديو:``)
_PROMO_LINE = re.compile(
    r"طالع (?:مقال|[أا]يض|المزيد)|موقع وظا[يئ]ف|(?:تابع|شاهد)(?:وا)? (?:الفيديو|الفديو|المقطع)"
    r"|هل لديك [أا]ي سؤال|الفيديو التالي|[اإ]ضغط هنا"
)
#: a paragraph that is the tail of a removed heading: an English/Latin gloss (``(بالإنجليزية: Scurvy)، هو
#: مرض ...``) or a bare pronoun opening (``هي مجموعة من ...``)
_HEADING_TAIL = re.compile(
    r"^\s*(?:\(|(?:هي|هو|هم|هما|هن)\s|(?:[بف]|تعرف |يعرف )?(?:ب?اللغ[ةه] )?ال[إا]نجليزي[ةه]|بال[إا]نجليزي[ةه]"
    # ``تحتاج هذه النفايات``، ``وتعتبر هذه الطريقة``: a demonstrative pointing at the removed heading
    r"|و?[ء-ي]+ (?:هذه|هذا) "
    # the heading carried the subject: ``ولدت في ...``، ``اسم يطلق على ...``، ``نوع من النبات ...``
    r"|(?:وُ?لِ?دت?|وُلِد|اسم يُ?طلق|نوع من) )"
)


def trim_list_intros(text: str) -> str:
    """A paragraph ending in a colon announces a list or a quotation that the cleaning removed (``... ما
    يأتي:``، ``قال الشاعر:``، ``تابع الفيديو:``): it is cut back to its last full sentence, or dropped."""
    out = []
    for para in (text or "").split("\n"):
        s = para.rstrip()
        if re.search(r"[:：]\s*[-–—.]*$", s):
            s = re.sub(r"\s*[-–—.]*$", "", s)
            ends = [m.end() for m in re.finditer(r"[.!?؟…]", s[:-1])]
            s = s[: ends[-1]] if ends else ""
        out.append(s)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def drop_heading_tails(text: str) -> str:
    """Leading paragraphs that begin as the tail of a removed heading (``_HEADING_TAIL``) go."""
    paras = [re.sub(r"^\s*[_\-–—]+\s+", "", p) for p in (text or "").split("\n")]
    while paras and (
        not paras[0].strip() or _HEADING_TAIL.match(paras[0]) or _DANGLING_START.match(paras[0])
    ):
        paras.pop(0)
    return "\n".join(paras)


def clean_mawdoo3(text: str) -> str:
    """mawdoo3.com: banners, citation marks ``[١]``, promo/video lines, table-of-contents/list lines and
    section headings go, so the sections read as one text; then list intros left without their list are
    trimmed (``trim_list_intros``) and an opening that is the tail of a removed heading goes."""
    t = _MAWDOO3_BANNER.sub("", _CITE_MARK.sub("", text or ""))
    t = "\n".join(
        ln
        for ln in t.split("\n")
        if not _MAWDOO3_BANNER.search(ln) and not (len(ln.split()) <= 30 and _PROMO_LINE.search(ln))
    )
    return drop_heading_tails(trim_list_intros(clean_web_ar(_drop_items_and_headings(t))))


#: subscription chrome inside a column page (``يمكنكم الآن متابعة آخر الأخبار ... تلغرام إضغط هنا``)
_COLUMN_PROMO = re.compile(
    r"[^.!?؟\n]*(?:تلغرام|تيليجرام|[إا]ضغط هنا للا?[إا]شتراك|للاشتراك في)[^.!?؟\n]*[.!?؟]?\s*"
)
#: a title glued to its date at the start (``رياح وأوتاد: ...23-10-2017 كتبت ...``)
_TITLE_DATE = re.compile(r"^[^\n]{0,160}?[^\s\d]\d{1,2}-\d{1,2}-\d{4}\s*", re.M)


def clean_column_ar(text: str) -> str:
    """Op-ed pages: column section headers (``الرشفة الأولى``) and list lines go, then ``clean_web_ar``.
    The excerpt must start at a real paragraph start: unless the page starts with a title line (a short line
    without sentence punctuation, removed by ``clean_web_ar``), its first paragraph goes -- in the crawl it
    is often a truncated teaser or the lead of another column."""
    # HTML entities left by the crawl (``حدث quot;فيضان الأربعاءquot;``)
    text = re.sub(r"&?quot;", '"', re.sub(r"&amp;", "&", text or ""))
    text = _COLUMN_PROMO.sub("", unwrap_ar(text))
    text = re.sub(r"^\s*>\s*", "", _TITLE_DATE.sub("", text.lstrip(), count=1), flags=re.M)
    first = next((ln.strip() for ln in text.split("\n") if ln.strip()), "")
    titled = len(first.split()) <= 12 and not _SENT_END_AR.search(first)
    t = trim_list_intros(clean_web_ar(_drop_items_and_headings(text)))
    paras = [p for p in re.split(r"\n\s*\n|\n", t) if p.strip()]
    # blind review of pool-ar-v3/v4 (report 16): starting at a later paragraph gave excerpts that open
    # mid-argument (``بيد أن …``، ``سموه أشار …``) in ~1/3 of the columns. The page's own first
    # paragraph is kept (dropped only when it is a teaser repeated in the body); a page whose first paragraph
    # continues something removed is dropped. Pull-quotes (``|…``, or a paragraph repeated later) go.
    if not titled and len(paras) > 1:
        head = " ".join(paras[0].split()[:8])
        if head and head in " ".join(" ".join(paras[1:]).split()):
            paras = paras[1:]  # a teaser that repeats the body's opening
    if not paras or _DANGLING_START.match(paras[0]) or re.match(r"^\s*[أا]ما\s", paras[0]):
        return ""
    seen: set[str] = set()
    kept = []
    for p in paras:
        k = " ".join(p.split())
        if k.startswith("|") or k in seen or any(k in q for q in paras if q is not p and len(q) > len(k)):
            continue
        seen.add(k)
        kept.append(p)
    paras = kept
    while paras and len(paras[-1].split()) <= 10 and not re.search(r"[.!?؟…»\"”]\s*$", paras[-1]):
        paras.pop()
    return "\n\n".join(paras)


#: an opinion *section* page (``/آراء``, ``/folder/3/اراء``, ``/آراء?page=2``): a collage of teasers of
#: different columns, which the unwrapping glues into headline run-ons
_OPINION_SECTION = re.compile(
    r"(?:^|/)(?:آراء|اراء|مقالات|الرأي|الراي|كتاب-و-آراء|opinions?|views|columns?|columnists?|writers?|kottab"
    r"|maqalat|articles?)/?$",
    re.IGNORECASE,
)


def opinion_listing(url: str) -> str | None:
    """``ar_fw_opinion`` URL rule: a section/listing page (path ends in a section name with no article slug
    or id before it, or a ``page=`` query without an article id) is no column."""
    from urllib.parse import urlsplit

    from humanizer_eval.pool.fineweb_ar import decode_url

    parts = urlsplit(decode_url(url))
    article = re.search(r"/\d{4,}|[^/]*-[^/]*-[^/]*", parts.path)
    if _OPINION_SECTION.search(parts.path) and not article:
        return "listing_page"
    if re.search(r"(?:^|&)page=\d", parts.query) and not article:
        return "listing_page"
    return None


def clean_review_ar(text: str) -> str:
    """Reviews: sentences glued after punctuation and words glued without a space (``الروايةرائعة``) get
    their space back."""
    return fix_glued_ar(fix_spacing_ar(text or ""))


_ANSWER_START = re.compile(
    r"^\s*(?:الجواب|الإجابة|الاجابة|الإجابات|الاجابات|الفتوى)\s*[:：]?\s*$|^\s*الحمد لله", re.M
)


def clean_answer_ar(text: str) -> str:
    """Q&A pages (fatwa, ejabat, altibbi): keep the answer -- the text after a ``الجواب`` / ``الإجابة``
    line or from ``الحمد لله`` on; the whole page when there is no such marker."""
    m = _ANSWER_START.search(text or "")
    if m:
        start = m.end() if not m.group(0).strip().startswith("الحمد") else m.start()
        text = text[start:]
    return clean_web_ar(text)


# --------------------------------------------------------------------------- forums and Q&A pages
# forum_qa / homework_answer from FineWeb-2 (manual read of the raw buckets, docs/reports/16-arabic-pool.md,
# section "forum_qa and homework_answer"): a forum page is mostly a *repost* (news items, articles,
# encyclopedia text, sermons, scripture) and only a minority are a member's own words; Q&A pages put the
# question, the answer, salutations with the asker's name and site chrome on one page. So the page is cut
# into posts / question / answer and only a part written in a person's own voice is kept.


def strip_diacritics_ar(text: str) -> str:
    """Harakat and tatweel removed (Quran/Bible quotes are fully vocalized; no other pool text is)."""
    return AR_DIACRITICS.sub("", (text or "").replace(AR_TATWEEL, ""))


def _fold_set(s: str) -> frozenset[str]:
    return frozenset(fold(w, "ar") for w in s.split())


#: the writer speaking for themselves (first person singular, opinion, own experience)
_FIRST_PERSON = _fold_set(
    """
    انا أنا عندي لدي اريد أريد ابي ابغى ابغي ودي احب أحب اعتقد أعتقد ارى أرى اظن أظن رايي رأيي برأيي بصراحة
    صراحة شخصيا شخصياً اتمنى أتمنى ارجو أرجو جربت سؤالي مشكلتي تجربتي حاولت كنت لاحظت عرفت قرأت شفت سمعت
    استفسار استفساري لي معي نفسي بالنسبة لي اعرف أعرف ادري أدري احس أحس اشعر أشعر
    """
)
#: addressing the other members, and colloquial particles of forum talk
_MEMBERS = _fold_set(
    """
    اخواني إخواني اخوتي إخوتي اخواتي أخواتي الاعضاء الأعضاء جماعة ياجماعة شباب يا بنات تحياتي مشكور مشكورة
    العافية ساعدوني افيدوني أفيدوني رأيكم رايكم منكم معكم عليكم لكم انتم أنتم يعني مش مو شو ايش كده دلوقتي
    عشان
    علشان بدي هيك ليش وايد حيل كتير اللي ياريت ياخي يااخوان
    """
)
#: words of forum talk itself: the members, the thread, replies, asking for help (a copied tale, article or
#: poem does not speak to the forum)
_FORUM_TALK = _fold_set(
    """
    اخواني إخواني اخوتي إخوتي اخواتي أخواتي الاعضاء الأعضاء الاخوة الإخوة الاخوه الأخوة الأخوه ياجماعة يابنات
    رأيكم رايكم آرائكم ارائكم ساعدوني افيدوني أفيدوني تحياتي مشكور مشكورة المنتدى المنتديات منتدانا الملتقى
    موضوعي موضوعك موضوعكم مشاركتي مشاركتك مشاركاتكم ردودكم ردك ردكم طرحك طرحكم استفساري سؤالي اسألكم أسألكم
    تجاربكم خبرتكم يعطيك يعطيكم ساعدونا افيدونا أفيدونا
    """
)
_VOICE = (
    _FIRST_PERSON
    | _MEMBERS
    | _fold_set("نحن احنا إحنا انت أنت انتي أنتي ممكن عليك لك اخي أخي اختي أختي عندك")
)
#: news reporting vocabulary: a copied news item (third-person report)
_REPORTING = _fold_set(
    """
    وقال وأضاف واضاف وأوضح واوضح وأشار واشار أعلن اعلن وأعلن واعلن أفادت افادت وأفاد صرح وصرح وأكد واكد
    وكالة وكالات الوزير وزير الرئيس مراسل المتحدث بيان المسؤول الحكومة السلطات الشرطة النيابة وذكرت
    ذكرت وتابع ولفت وكشف كشف أمس امس وبحسب بحسب وفقا وفقاً أجرى اجرى حوارا قناة كشفت وكشفت أضافت وأضافت
    اضافت أكدت وأكدت
    أوضحت وأوضحت أشارت وأشارت صرحت وصرحت تصريحات تصريح مقابلة صحفية صحيفة جريدة الصحيفة الجريدة الممثلة
    الفنانة الفنان النجمة النجم المطربة المطرب اللاعب المدرب المنتخب رئيس البرلمان الحزب المعارضة الاتفاق
    الأحد الاثنين الإثنين الثلاثاء الأربعاء الاربعاء الخميس الجمعة السبت
    """
)
#: storytelling: ``قال``/``قالت`` dialogue of a copied tale, novel chapter or anecdote
_NARRATIVE = re.compile(
    r"(?<![ء-ي])[وف]?(?:قال|قالت|قالوا|يقول|تقول|سأله|سألها|فأجاب|فأجابت|أجاب|اجاب|ردت|رد)"
    r"(?![ء-ي])|(?<![ء-ي])الفصل (?:ال)?[ء-ي]+|(?<![ء-ي])الحلقة"
)
#: religious vocabulary of sermons and scripture (Muslim and Christian) reposted on forums
_FORUM_RELIGIOUS = re.compile(
    "|".join(
        re.escape(fold(p.strip(), "ar"))
        for p in """صلى الله عليه وسلم|عليه السلام|رضي الله|رحمه الله|سبحانه|تعالى|عز وجل|جل
        جلاله|النبي|الرسول
        |رسول الله|الإسلام|الاسلام|المسلم|المسلمين|المسلمة|الشيطان|الجنة|الصلاة|الدعاء|القرآن|الآية|حديث
        |رواه|يسوع|المسيح|الرب|الإنجيل|الانجيل|الاصحاح|الإصحاح|القديس|الكنيسة|الروح القدس|الخطيئة|الإيمان
        |الايمان|الآخرة|الاخرة|التوبة|الصحابة|الأنبياء""".replace("\n", "").split("|")
        if p.strip()
    )
)
FORUM_RELIGIOUS_MAX_PER100 = 2.0
#: a serial story / novel chapter posted in parts
_STORY = re.compile(
    r"(?<![ء-ي])(?:الفصل|البارت|الجزء|الحلقة) (?:ال)?(?:[أا]ول"
    r"|ثاني|ثالث|رابع|خامس|سادس|سابع|ثامن|تاسع|عاشر|\d+)"
    r"|(?<![ء-ي])(?:قصة|رواية) (?:من وحي|حصرية|بقلمي|واقعية)|(?<![ء-ي])بقلمي"
)
#: member-profile fields glued into the post text by the extractor
_INLINE_CHROME = re.compile(
    r"(?:المهنة|المزاج|عدد المساهمات|معدل النشاط|التسجيل"
    r"|الجنس|الهواية|العمر|الدولة|البلد|نقاط|السمعة)\s*:\s*\S"
    r".{0,80}(?:المهنة|المزاج|عدد المساهمات|معدل النشاط|التسجيل|الجنس|الهواية|العمر|الدولة|البلد|نقاط|السمعة)"
    r"\s*:|(?:^|\n)\s*(?:المنتدى|الموضوع|الكاتب|الرابط للموضوع)\s*:"
)
#: interview transcript: lines that start with a speaker and a colon (``الحامدي: ...``، ``"المشهد": ...``)
_SPEAKER_LINE = re.compile(r"(?m)^\s*[\"“”«]?[ء-ي]{2,15}(?: [ء-ي]{2,15})?[\"“”»]?\s?:\s?\S")
FORUM_NARRATIVE_MAX = 4  # dialogue verbs per post
#: second person and advice words of an answer addressed to the asker
_ADDRESS = _fold_set(
    """
    لك عليك يمكنك تستطيع تستطيعين يمكنكِ انصحك أنصحك ننصحك ننصح انصح أنصح نوصي حالتك سؤالك سؤالكم مشكلتك
    اخي أخي اختي أختي عزيزي عزيزتي اعلم اعلمي فعليك فعليكِ لكِ عليكِ بك منك فإنك فانك إنك انك لديك عندك
    حاول حاولي تحاول ابنك ابنتك زوجك زوجتك طفلك استشارتك أرى ارى أعتقد اعتقد اظن أظن رأيي رايي برأيي
    """
)


def _density(text: str, vocab: frozenset[str]) -> float:
    ws = words(text, "ar")
    return sum(w in vocab for w in ws) * 100.0 / max(len(ws), 1)


def voice_density(text: str) -> float:
    """First/second-person, member-address and dialect words per 100 words (``أنا``، ``رأيي``، ``إخواني``،
    ``عشان`` ...): a member writing in their own voice."""
    return _density(text, _VOICE)


def reporting_density(text: str) -> float:
    """News reporting words per 100 words (``وأضاف``، ``مصادر``، ``الوزير``، ``أمس`` ...)."""
    return _density(text, _REPORTING)


def address_count(text: str) -> int:
    """Words that address the asker or give an opinion (``عليك``، ``ننصحك``، ``أخي``، ``أرى`` ...)."""
    return sum(w in _ADDRESS for w in words(text, "ar"))


#: a post that says it is copied (``منقول``، ``للأمانة``، ``نقلا عن``، ``بقلم``، ``المصدر``) or names an
#: author
_COPIED = re.compile(
    r"منقو+ل|للأمان[ةه]|للامان[ةه]|نقلا عن|نقلاً عن|نقل[اً]* من|المصدر\s*[:：]|مصدر الموضوع|بقلم|منقولة"
    r"|الموضوع الأصلي|كاتب المقال|مقال للدكتور|مقال لل|من كتاب|من ويكيبيديا|ويكيبيديا|الموسوعة الحرة|\[عدل\]"
    r"|[أا]عجبني فنقلته|[أا]عجبتني فنقلتها|وصلني على|منقووو"
)


def copied_marker(text: str) -> bool:
    return bool(_COPIED.search(text))


_BBCODE = re.compile(
    r"\[/?(?:b|i|u|s|url|img|color|size|font|quote|center|left|right|align|indent|code|email)"
    r"(?:=[^\]]{0,80})?\]",
    re.I,
)
_FORUM_SEP = re.compile(
    r"^\s*(?:#\s?\d+|\d+\s*#|رد\s*[:：]|مشارك[ةه]\s*[:：]"
    r"|المشارك[ةه] رقم|اقتباس|المشاركة الأصلية|كتب(?:ت)? بواسطة"
    r"|[أا]رسلت بواسطة|كاتب الموضوع|رسالة|موضوع\s*[:：]|عنوان المشاركة|تاريخ التسجيل|تاريخ الانضمام|المشاركات"
    r"|عدد المساهمات|عدد المشاركات|المساهمات|نقاط|النقاط"
    r"|السمعة|التقييم|معدل تقييم|الإقامة|الاقامة|العمر|الجنس"
    r"|الدولة|المهنة|الهواي[ةه]|المزاج|الأوسمة|الاوسمة|الوسام|الجوائز"
    r"|الموقع\s*[:：]|المستوى|العضوية|Thumbs Up"
    r"|Received|Given|Re:|Quote|Originally Posted|Posted|Join Date|Posts|Location"
    r"|عضو|مشرف|مشرفة|المدير|الإدارة|إدارة المنتدى|المؤسس|مؤسس|زائر|غير متواجد|متواجد|آخر تعديل|اخر تعديل"
    r"|[أا]هلا وسهلا بك|زائرنا الكريم|يشرفنا أن تقوم بالتسجيل|منذ\s*/|منذ \d|التوقيع|توقيع"
    r"|[أا]دوات الموضوع|LinkBack|[أا]نواع عرض الموضوع|الذين يشاهدون|المواضيع المتشابهه|المواضيع المتشابهة"
    r"|مواضيع ذات صلة|[أا]خر مواضيع|آخـر مواضيع|المواضيع الأخيرة|صفحة \d|الصفحة \d|السابق|التالي|[أا]ضف رد"
    r"|مشاركة واحدة|الردود|عدد الردود|المشاهدات)",
    re.I,
)
# a date/time line of the forum software (``23-06-2008, 12:46 PM``، ``الخميس سبتمبر 24, 2009 7:25 pm``)
_DATE_TIME = re.compile(
    r"\d{1,2}:\d{2}\s*(?:AM|PM|am|pm|ص|م|مساءً?|صباحاً?)?\s*\|?\s*$|^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|^\s*\d{1,2}(?:st|nd|rd|th)? (?:January|February|March|April|May|June|July|August|September|October"
    r"|November|December)",
    re.I,
)


#: banners and link placeholders of the forum software (any length)
_FORUM_BANNER = re.compile(
    r"زائرنا الكريم|يشرفنا أن تقوم بالتسجيل|[إا]علان هام للمسجلين|فتح الروابط|للتسجيل اضغط هنا|يستوجب التسجيل"
    r"|لا يمكنك مشاهدة|تحميل اغنية|اضغط هنا للتسجيل|يجب عليك التسجيل|قم بالتسجيل"
    r"|نود [إا]بلاغ|منتسبينا|شاهد مواضيعي|وقع لو بكلمة|بواسطة .{0,40}بتاريخ"
    r"|هل صليت على النبي|سبحان الله وبحمده|لا [إا]له [إا]لا [أا]نت سبحانك|اللهم اجعل|من مواضيعي|مواضيعي\s*:"
)


def _forum_chrome(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if _FORUM_BANNER.search(s):
        return True
    if _FORUM_SEP.match(s) and len(s.split()) <= 15:
        return True
    if _DATE_TIME.search(s) and len(s.split()) <= 12:
        return True
    if s.startswith("|") or s.endswith("|"):  # table cells of the forum layout
        return True
    parts = [p.strip() for p in re.split(r"\s[-–|]\s", s)]
    if len(parts) >= 3 and len(set(parts)) == 1:  # ``title - title - title`` (SEO line of the thread)
        return True
    return not re.search(r"[ء-ي]", s)  # numbers, Latin, symbols only


def forum_posts(text: str) -> list[str]:
    """Posts of a forum page: BBCode and diacritics removed, then the page is cut at chrome lines (post
    numbers ``#3``, ``رد:``, quote headers, member stats, dates, layout cells, welcome banners) so every
    block is one member's text; a line repeated inside a block (the thread title) is dropped."""
    t = strip_diacritics_ar(_BBCODE.sub("", text or ""))
    posts: list[str] = []
    cur: list[str] = []
    for line in t.split("\n"):
        if _forum_chrome(line):
            if cur:
                posts.append("\n".join(cur).strip())
            cur = []
            continue
        if line.strip() and line.strip() in cur:
            continue
        cur.append(line.strip())
    if cur:
        posts.append("\n".join(cur).strip())
    return [p for p in posts if p]


OWN_POST_PREFIX = 2500  # ~ 450 words
FORUM_MIN_VOICE = 2.0  # own-voice words per 100 words (reposted articles score < 1)
FORUM_MIN_FIRST_PERSON = 1.0  # first-person words per 100 words
FORUM_MAX_REPORTING = 0.7  # news reporting words per 100 words
_AGENCY_LINE = re.compile(
    r"^\s*\(?" + r"(?:رويترز|[أا] ?ف ?ب|واس|وام|قنا|كونا|سانا|وفا|[أا] ?ش ?[أا]|د ?ب ?[أا]|بي بي سي"
    r"|سي ان ان|العربية نت|الجزيرة نت|سكاي نيوز|وكالات)\)?\s*$",
    re.M,
)


def own_post_reject(text: str, forum: bool = True) -> str | None:
    """Why a forum post is not a member's own text, or None: copied/credited, a news item (agency line,
    wire markers, reporting vocabulary), a tale with dialogue, a sermon or scripture, adult/spam, or not
    enough first person / member address / dialect (``voice_density``); with ``forum`` (forum pages, not a
    question sent to a Q&A site) the post must also speak to the forum (``_FORUM_TALK``). Only the start of
    the
    post (``OWN_POST_PREFIX`` characters) is judged: it is the part an excerpt is taken from."""
    text = text[:OWN_POST_PREFIX]
    if copied_marker(text):
        return "copied"
    if _AGENCY_LINE.search(text) or news_repost(text) or reporting_density(text) >= FORUM_MAX_REPORTING:
        return "news_repost"
    folded = fold(text, "ar")
    n = max(len(text.split()), 1)
    if religious_density(text) > RELIGIOUS_MAX_PER100 or (
        len(_FORUM_RELIGIOUS.findall(folded)) * 100.0 / n > FORUM_RELIGIOUS_MAX_PER100
    ):
        return "religious"
    if len(_NARRATIVE.findall(text)) > FORUM_NARRATIVE_MAX or _STORY.search(text):
        return "narrative"
    if _INLINE_CHROME.search(text):
        return "chrome"
    if len(_SPEAKER_LINE.findall(text)) >= 2:
        return "interview"
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 6 and sum(len(ln.split()) <= 7 for ln in lines) >= 0.5 * len(lines):
        return "short_lines"  # verse, lyrics, link lists, one-line chat replies
    if adult_or_spam(text):
        return "adult_spam"
    if voice_density(text) < FORUM_MIN_VOICE or _density(text, _FIRST_PERSON) < FORUM_MIN_FIRST_PERSON:
        return "not_own_voice"
    if forum and not any(w in _FORUM_TALK for w in words(text, "ar")):
        return "not_forum_talk"
    return None


_ARAB_HOST = re.compile(r"\.(?:sa|ae|eg|ma|dz|tn|jo|kw|qa|bh|om|iq|sy|lb|ps|ly|sd|ye|mr)$")
#: forum sections that hold reposted or literary text, not discussion (decoded URL)
_FORUM_SECTION = re.compile(
    r"روايات|رواية|قصص|قصة|خواطر|[أا]شعار|قصائد|[أا]خبار|novels?|riwaya|stories|story|poems?|poetry|/news"
    r"|akhbar|lyrics",
    re.I,
)
#: forum-bucket hosts that are not forums of native writers: a news site, Christian apologetics reposts
_FORUM_BAD_HOSTS = ("me.motorsport.com", "ebnmaryam.com", "arabicbible.com", "kingdomsalvation.org")


def forum_url_reject(url: str) -> str | None:
    """URL rules of forum pages: ``ar.`` subdomains of foreign sites (machine-translated Chinese
    industrial and French/US sites), known non-forum hosts, story/poetry/news sections."""
    from humanizer_eval.pool.fineweb_ar import decode_url, url_host

    u = decode_url(url)
    h = url_host(u)
    if (h.startswith("ar.") or ".ar." in h) and not _ARAB_HOST.search(h):
        return "localized_host"
    if any(h == x or h.endswith("." + x) for x in _FORUM_BAD_HOSTS):
        return "host_blocked"
    if _FORUM_SECTION.search(u):
        return "forum_section"
    return None


def consult_url(url: str) -> str | None:
    """islamweb consultations (``/consult/``): medical, psychological, family and social advice."""
    from humanizer_eval.pool.fineweb_ar import decode_url

    return None if "islamweb." in url and "/consult" in urlsplit(decode_url(url)).path else "not_consult"


def fatwa_url(url: str) -> str | None:
    """Fatwa pages with a written answer: islamweb ``/fatwa/``, islamqa, islamway. Not used: binbaz.org.sa
    (transcribed radio answers with the presenter's lines), alifta.gov.sa (script/navigation pages),
    library pages (book excerpts) and the consultations (their own source)."""
    from humanizer_eval.pool.fineweb_ar import decode_url, url_host

    u = decode_url(url)
    h = url_host(u)
    path = urlsplit(u).path
    if "/consult" in path:
        return "consult"
    if h.endswith("islamqa.info") or h.endswith("islamway.net") or ("islamweb." in h and "/fatwa" in path):
        return None
    return "fatwa_host"


def forum_documents(row: dict) -> list[str]:
    """Own-voice posts of a forum page (``forum_posts`` + ``own_post_reject``), in page order."""
    return [p for p in forum_posts(str(row.get("text") or "")) if own_post_reject(p) is None]


#: the asker asks for help (``ساعدوني``، ``أفيدوني``، ``ما رأيكم``، ``عندي مشكلة``، ``هل من حل``)
_ASK = re.compile(
    r"ساعدوني|ساعدونى|افيدوني|أفيدوني|افيدونى|أفيدونا|افيدونا"
    r"|ساعدونا|ارجو المساعد|أرجو المساعد|أرجو الرد|ارجو الرد"
    r"|ما رأيكم|ما رايكم|ماهو رأيكم|بماذا تنصحون|ماذا تنصحون"
    r"|بم تنصحون|انصحوني|أنصحوني|نصيحتكم|ارشدوني|أرشدوني"
    r"|هل من حل|ما الحل|ماهو الحل|ما هو الحل|عندي مشكل|لدي مشكل|مشكلتي|سؤالي|عندي سؤال|لدي سؤال|عندي استفسار"
    r"|لدي استفسار|استفساري|أريد أن أسأل|اريد ان اسأل|أريد أن أعرف|اريد ان اعرف|ابغى اعرف|ابي اعرف|ودي اعرف"
    r"|هل يوجد أحد|هل يوجد احد|هل هناك من|من يعرف|من عنده|مين يعرف|احتاج مساعد|أحتاج مساعد|أحتاج إلى مساعد"
)
FORUM_Q_MIN_WORDS = 60


def forum_question_documents(row: dict) -> list[str]:
    """The thread's opening post when it is the asker's own question: the first post of >= 60 words must ask
    for help (``_ASK``) and carry a question mark in its first 2500 characters, and pass ``own_post_reject``
    (first person, no repost/news/sermon/tale/chrome). Replies are not used: they are short and quote."""
    for p in forum_posts(str(row.get("text") or "")):
        if len(p.split()) < FORUM_Q_MIN_WORDS:
            continue
        head = p[:OWN_POST_PREFIX]
        if ("؟" in head or "?" in head) and _ASK.search(head) and own_post_reject(p, forum=False) is None:
            return [p]
        return []
    return []


# Q&A sites: islamweb consultations, fatwa pages, altibbi/webteb, Google Ejabat
_REF_INLINE = re.compile(
    r"\s?\(?(?:و?انظر|وانظري|راجع|راجعي|ينظر|يراجع"
    r"|وللفائدة انظر)\s+(?:ال)?(?:فتوى|فتاوى|فتويين|الفتاوى|سؤال|أسئلة"
    r"|جواب|استشار[ةه]|استشارات|الاستشار[ةه]|الاستشارات)[^.\n]{0,40}?(?:رقم|أرقام|ارقام)\s*[:：]?\s*"
    r"[\d٠-٩]+(?:\s?[،,و-]\s?[\d٠-٩]+)*\)?\.?"
)
_SURA_REF = re.compile(r"\s?[\[{(]\s*[ء-ي ]{2,20}\s*[:：]\s*[\d٠-٩]{1,3}(?:\s*[-–]\s*[\d٠-٩]{1,3})?\s*[\]})]")
_ORNATE = str.maketrans({"﴿": "«", "﴾": "»"})
_QA_CHROME = re.compile(
    r"^\s*(?:\[?\s*قراءة\s*:|السؤال\s*[:：]?\s*$"
    r"|الإجاب[ـة]+\s*[:：]?\s*$|الاجابة\s*[:：]?\s*$|الجواب\s*[:：]?\s*$"
    r"|بسم الله الرحمن الرحيم\.?\s*$|رقم\s*$|الإستشارة\s*:|الاستشارة\s*:|د\s?\.\s?[ء-ي]+(?: [ء-ي]+){0,4}\s*$"
    r"|يعمل مفتيا|يعمل مستشارا|المستشار\s*:|تاريخ الإجابة|تاريخ الاستشارة"
    r"|السلام عليكم(?: ورحمة الله)?(?: وبركاته)?[.،,: ]*(?:وبعد)?[،,:.]*\s*$"
    r"|وعليكم السلام(?: ورحمة الله)?(?: وبركاته)?[.،,: ]*(?:وبعد)?[،,:.]*\s*$|الحمد لله\.?\s*$)"
)
_SALUTATION = re.compile(
    r"^\s*(?:الأخ|الاخ|الأخت|الاخت|الابن|الابنة|الأستاذ|الأستاذة|الدكتور|الدكتورة|السائل|السائلة)"
    r"[^\n]{0,60}(?:حفظه|حفظها|حفظك|وفقه|وفقها|رعاه|رعاها)[^\n]{0,20}$|^[^\n]{0,40}/[^\n]{0,40}"
    r"(?:حفظه|حفظها) الله[^\n]{0,10}$"
)
_PRAISE_OPENER = re.compile(r"^\s*الحمد لله[^\n]{0,90}(?:[أا]ما بعد|وبعد)\s*[:：]?\s*$")
_QA_FOOTER = re.compile(
    r"^\s*(?:لا توجد تعليقات|يمكنك البحث عن|خيارات الكلمات|مستوى التطابق|التعليقات|[أا]ضف تعليق"
    r"|المصدر\s*[:：]|مواد ذات صلة|استشارات ذات صلة|فتاوى ذات صلة|الفتاوى ذات صلة|مقالات ذات صلة"
    r"|هل وجدت هذا|احصل على|مجاناً|مجانا|نخبة من الأطباء"
    r"|هل تريد التحدث|هل ترغب في التحدث|اقرأ أيضاً|اقرأ أيضا"
    r"|للمزيد|إجابات الأطباء على السؤال|\d+ طبيب)"
)


#: ``الاستشارة رقم (2292689)`` / ``الفتوى رقم: 1234`` left after ``_REF_INLINE``: the number goes
_REF_NUMBER = re.compile(
    r"(?<![ء-ي])(ال)?(استشار[ةه]|فتوى|فتاوى|سؤال|جواب)\s+(?:ذات\s+)?(?:رقم|الرقم|أرقام|ارقام)"
    r"\s*[:：]?\s*\(?[\d٠-٩]+(?:\s?[،,و-]\s?[\d٠-٩]+)*\)?"
)
#: the site's welcome paragraph at the top of an answer (``نرحب بك في إسلام ويب``)
_WELCOME = re.compile(
    r"(?:نرحب|أرحب|ارحب|مرحبا|مرحباً|ليسرنا|يسرنا|نشكر|أشكر|اشكر|شكرا|شكراً|أهلا|اهلا)"
    r"[^\n]{0,200}(?:الشبكة الإسلامية|الشبكة الاسلامية|إسلام ويب|اسلام ويب|موقعك|استشارات|تواصلك)"
)
#: an answer that starts with the ``ف`` of ``أما بعد: فإن ...`` once the opener is gone
_FA_START = re.compile(
    r"^ف(?=مرحبا|مرحباً)|^الحمد لله(?=[ء-ي])|^الحمد لله[^.:\n]{0,90}(?:[أا]ما بعد|وبعد)\s*[:：]?\s*"
    r"|^ف(?=(?:إن|إنه|إنها|إننا|إني|ان|انه|أن|قد|لا|ما|في|من|لم|لن|كان|ليس|هذا|هذه|نحن|أنت|انت|ال)(?![ء-ي]))"
    r"|^ف(?=ال[ء-ي]{2,})"
)


#: any other cross-reference number (``جواب سابق برقم : 8645``، ``الفتوى: 356428``، ``السؤال رقم ( 12828 )``)
_REF_ANY = re.compile(
    r"((?:فتو|فتاو|سؤال|السؤال|استشار|الاستشار|جواب|الجواب|رقم|برقم|أرقام|ارقام)[^.\n\d٠-٩]{0,30}?)"
    r"\s*[:：]?\s*\(?\s*[\d٠-٩]{4,}(?:\s*[-–،,و]?\s*[\d٠-٩]{4,})*\s*\)?"
)
#: "see the fatwa / for more benefit ..." pointers whose number was removed
_SEE_STUB = re.compile(
    r"[،,]?[ \t]*(?:و?لل?مزيد|ولمزيد|وللاستزادة|وانظري?|وراجعي?|ويراجع|وينظر|وتراجع)[^.\n\d]{0,50}?"
    r"(?:الفتوى|الفتويين|الفتاوى|السؤال|الاستشارة|الاستشارات"
    r"|الفائدة|الفوائد)(?:[ \t]+(?:السابقة|التالية))?[ \t]*[.:]?"
    r"|^[ \t]*(?:و?لل?مزيد|ولمزيد|وللاستزادة)[^.\n\d]{0,30}$"
    r"|(?:[ \t]*[،,][ \t]*و?(?:الفتوى|الفتويين|السؤال|الاستشارة|جواب السؤال))+(?=[ \t]*[.\n])",
    re.M,
)
_REF_TAIL = re.compile(r"\s*(?:ب?رقم|ال?أرقام|ال?ارقام|أرقامها|ارقامها|التالي[ةه]?)?\s*[:：]?\s*$")


def _qa_lines(text: str) -> list[str]:
    t = strip_diacritics_ar(text or "").translate(_ORNATE)
    t = _NUMBER_LIST.sub("", _SURA_REF.sub("", _REF_INLINE.sub("", t)))
    t = _REF_NUMBER.sub(lambda m: f"{m.group(1) or ''}{m.group(2)} {'السابقة' if m.group(1) else 'سابقة'}", t)
    t = _REF_ANY.sub(lambda m: _REF_TAIL.sub("", m.group(1)) + " ", t)
    t = _SEE_STUB.sub("", t)
    t = re.sub(r"[ \t]*[:：][ \t]*(?=[،,.]|$)", "", t, flags=re.M)  # ``التالية:،`` left by a removed number
    t = re.sub(r"[ \t]+([.،,؛:])", r"\1", re.sub(r"[ \t]{2,}", " ", t))
    return [ln.strip() for ln in t.split("\n")]


_PRAISE_LINE = re.compile(r"^\s*الحمد لله[،, ]+والصلاة والسلام على[^.\n]{0,80}\.?\s*$")
#: lists of consultation numbers in parentheses ``(227041 - 1371 - 24284 )``
_NUMBER_LIST = re.compile(r"\s?[(:：]\s*[\d٠-٩]{3,}(?:\s*[-–،,و]\s*[\d٠-٩]{3,})+\s*\)?")


def _join_clean(lines: list[str]) -> str:
    keep = [
        ln
        for ln in lines
        if ln and not _QA_CHROME.match(ln) and not _SALUTATION.match(ln) and not _PRAISE_OPENER.match(ln)
    ]
    if keep:
        keep[0] = re.sub(r"^(?:السؤال|الإجابة|الاجابة|الجواب)\s*[:：]\s*", "", keep[0])
        keep[0] = _FA_START.sub("", keep[0])  # ``فمرحبا بك`` -> ``مرحبا بك``
    while keep and len(keep[0].split()) <= 60 and (_WELCOME.search(keep[0]) or _PRAISE_LINE.match(keep[0])):
        keep.pop(0)
    if keep:
        keep[0] = _FA_START.sub("", keep[0])
        keep[0] = _FA_START.sub("", keep[0])  # ``الحمد لله ... أما بعد: فإن`` -> ``إن``
    return unwrap_ar("\n".join(keep)).strip()


#: the counsellor's / mufti's closing line; what follows it on the page are readers' comments
_CLOSING = re.compile(
    r"^\s*(?:وبالله التوفيق|والله الموفق|والله أعلم|والله اعلم|وفقك الله|وفقكم الله|وفقكما الله|بارك الله فيك"
    r"|بارك الله فيكم|نسأل الله|ونسأل الله|أسأل الله|اسأل الله"
    r"|حفظك الله|يحفظك الله|ونشكرك|نشكرك كثيرا|يسر الله"
    r"|أتمنى لك|اتمنى لك|مع تمنياتي|والله يحفظك|والله ولي التوفيق)"
)
_SIGNOFF = re.compile(r"^\s*انتهت إجابة|^\s*انتهت الإجابة")


def _until_closing(lines: list[str]) -> list[str]:
    """Cut after the first closing formula line (<= 40 words) in the last 40% of the answer's lines, and
    before a ``انتهت إجابة الدكتور: ...`` sign-off (it names the doctor)."""
    body = [ln for ln in lines if ln.strip()]
    for i, ln in enumerate(body):
        if _SIGNOFF.match(ln):
            body = body[:i]
            break
    first = int(len(body) * 0.6)
    for i in range(first, len(body)):
        if len(body[i].split()) <= 40 and _CLOSING.match(body[i]):
            return body[: i + 1]
    return body


def _until_footer(lines: list[str]) -> list[str]:
    for i, ln in enumerate(lines):
        if _QA_FOOTER.match(ln):
            return lines[:i]
    return lines


_CONSULT_ANSWER = re.compile(r"^\s*(?:الإجاب[ـة]+|الاجابة|الجواب)\s*[:：]?\s*$")
_BASMALA = re.compile(r"^\s*بسم الله الرحمن الرحيم\.?\s*$")
_ANSWER_OPENER = re.compile(r"^\s*(?:الحمد لل[هـ]|الجواب\s*[:：]|الإجابة\s*[:：]|الاجابة\s*[:：])")


#: after ``أما بعد:`` the answer opens with the ``ف`` of the answer clause; kept when ``ف`` is a root letter
_AMMA_FA = re.compile(
    r"^ف(?!(?:تو|تاو|صل|كر|رض|ضل|طر|قه|قر|رق|وائد|هم|عل|ائد|تر|تا|تى|يه|يها)[ء-ي]*)(?=[ء-ي]{2,})"
)


def split_qa(text: str) -> tuple[str, str]:
    """``(question, answer)`` of an islamweb consultation / fatwa / islamqa page.

    The answer starts at a ``الإجابة`` line, at the ``بسم الله`` line that follows the question, or at the
    ``الحمد لله ... أما بعد`` opener, and ends at its closing formula (``وبالله التوفيق``، ``نسأل الله ...``):
    readers' comments printed after it go, as does the footer. Site chrome, read counters, the salutation
    with the asker's name (``الأخ الفاضل/ مصطفى حفظه الله``), ``السلام عليكم ... وبعد``, the praise opener,
    the site's welcome paragraph, cross-references (``انظر الفتوى رقم: 1234``) and sura references
    (``[النساء:11]``) go; diacritics of quoted verses are removed. ``("", "")`` without an answer marker."""
    lines = _qa_lines(text)
    start = None
    for i, ln in enumerate(lines):
        if _CONSULT_ANSWER.match(ln):
            start = i + 1
            break
    if start is None:
        for i, ln in enumerate(lines):
            if i > 0 and (_BASMALA.match(ln) or _ANSWER_OPENER.match(ln)):
                start = i
                break
    if start is None or start >= len(lines):  # no marker, or a ``الإجابة`` line with nothing after it
        return "", ""
    question = _join_clean(lines[:start])
    answer = _join_clean(_until_closing(_until_footer(lines[start:])))
    if _ANSWER_OPENER.match(lines[start]) or any(_PRAISE_OPENER.match(ln) for ln in lines[start : start + 3]):
        answer = _AMMA_FA.sub("", answer)  # ``أما بعد: فوجوب ...`` -> ``وجوب ...``
    return question, answer


QA_MIN_ADDRESS = 2  # an answer speaks to the asker (``ننصحك``، ``عليك``، ``أخي`` ...)


def answer_reject(text: str, religious_ok: bool = False) -> str | None:
    """Why an answer is not an expert's own reply, or None: copied (encyclopedia, credited article), a news
    item, (unless ``religious_ok``) dense religious formulas, adult/spam, or no word addressed to the
    asker at all."""
    if copied_marker(text):
        return "copied"
    if news_repost(text) or reporting_density(text) >= FORUM_MAX_REPORTING:
        return "news_repost"
    if not religious_ok and religious_density(text) > RELIGIOUS_MAX_PER100:
        return "religious"
    if adult_or_spam(text):
        return "adult_spam"
    if address_count(text) < QA_MIN_ADDRESS:
        return "not_addressed"
    return None


#: a clause of the courtesy formulas that open an answer (thanks, welcome, prayers for the asker,
#: ``أحبك الله الذي أحببتنا فيه``, ``وردا على استشارتك أقول``); ``الحمد لله أن ...`` is content and stays
_OPENING_CLAUSE = re.compile(
    r"^[وف]?(?:شكرا|شكراً|نشكر|أشكر|اشكر|مرحبا|مرحباً|نرحب"
    r"|أرحب|ارحب|إنه ليسرنا|انه ليسرنا|ليسرنا|يسرنا|يسعدنا"
    r"|وكم يسعدنا|كم يسعدنا|فأهلا|أهلا|اهلا|حياك|حياكم|نسأل الله"
    r"|نسال الله|أسأل الله|اسأل الله|نرجو الله|ندعو الله"
    r"|أدعو الله|بارك الله|جزاك|جزاكم|جزاكما|عوضك الله"
    r"|عافاك الله|شفاك الله|أحبك|احبك|كل عام|تقبل الله|رمضان كريم"
    r"|السلام عليكم|وعليكم السلام|الحمد لله(?![ ]+(?:أن|ان|على أن|الذي))|ردا على|رداً على|وردا على|تعليقا على"
    r"|جوابا على|أقول|نقول|أما بعد|وبعد|بداية نرحب"
    r"|في البداية نرحب|في البداية نشكر|بداية نشكر|أتقدم إليك بالشكر"
    r"|كما نسأل|هو ولي ذلك|إنه ولي ذلك|إنه جواد|إنه سميع"
    r"|ومن سيئات|من سيئات|نعوذ بالله|ونعوذ بالله|نرد لك الشكر)"
)
#: the prayer goes on in clauses like ``وأن يشفيك``، ``ويرزقك``
_PRAYER_CONT = re.compile(
    r"^و(?:أن|ان|يرزق|يشفي|يوفق|يسر|ييسر|يثبت|يصلح|يجعل|يكتب|يعافي|يحفظ|يبارك|يتقبل|ينفع|يعين"
    r"|يلهم|يقدر|يرضي|يقر|يجمع|يهدي|يغفر|يتولا|نسأل|أسأل|نشكر|أشكر|نرحب|نبارك)"
)
_CLAUSE_SPLIT = re.compile(r"(?<=[.؛:!،\n])\s*")
#: the connective left in front of the first real clause (``وبخصوص ما ورد``، ``فإنك تؤجر``، ``وأما الجواب``)
_LEAD_CONNECTIVE = re.compile(
    r"^[وف](?=(?:بخصوص|بالنسبة|أما|أرجو|نرجو|لقد|قد|إن|إنك|إنه|إنها|إننا|إني|أن|إذا|إذ|كما|هناك|لابد|لا|ما|من"
    r"|هذا|هذه|أنا|نحن|أنت|انت|يجب|يمكن|يبدو|يظهر|واضح|ليس|لم|لن|عليك|أنصح|ننصح|أرى|أتفهم|نتفهم|أود|أريد"
    r"|بداية|أولا|ال)(?![ء-ي]))|^[وف](?=ال[ء-ي]{2,})|^[وف](?=(?:بخصوص|بالنسبة|أما|أتفهم|نتفهم|واضح))"
)


def strip_opening_formulas(text: str) -> str:
    """Drop the courtesy clauses that open an answer (``شكرا لك على الكتابة إلينا``، ``مرحبا بك -أختنا
    الكريمة- وردا على استشارتك أقول:``، ``نسأل الله أن يشفيك، وأن ...``) within its first 120 words, then the
    connective left in front of the first real clause (``فإنك`` -> ``إنك``، ``وبخصوص`` -> ``بخصوص``)."""
    t = (text or "").lstrip()
    dropped = False
    for _ in range(8):
        parts = _CLAUSE_SPLIT.split(t, maxsplit=1)
        if len(parts) < 2 or len(parts[0].split()) > 40:
            break
        head = parts[0].strip()
        if not (_OPENING_CLAUSE.match(head) or (dropped and _PRAYER_CONT.match(head))):
            break
        t, dropped = parts[1].lstrip(), True
    return _LEAD_CONNECTIVE.sub("", t) if dropped or t[:1] in "وف" else t


_SITE_NAME = re.compile(r"إسلام ويب|اسلام ويب|الشبكة الإسلامية|الشبكة الاسلامية")


def strip_closing_formulas(text: str) -> str:
    """Drop trailing short paragraphs (<= 25 words) that are closing prayers or thank the asker for writing
    to the site (``وبالله التوفيق``، ``وفقك الله وسدد خطاك``، ``ونشكرك على تواصلك مع إسلام ويب``): 60% of the
    consultations end so, and the excerpt should end on the advice itself."""
    paras = [p for p in re.split(r"\n\s*\n|\n", (text or "").strip()) if p.strip()]
    while (
        len(paras) > 1
        and len(paras[-1].split()) <= 25
        and (_CLOSING.match(paras[-1]) or _SITE_NAME.search(paras[-1]) or _OPENING_CLAUSE.match(paras[-1]))
    ):
        paras.pop()
    return "\n\n".join(paras)


def consult_answer_documents(row: dict) -> list[str]:
    """islamweb consultation: the counsellor's/doctor's answer, opening and closing formulas removed."""
    _q, a = split_qa(str(row.get("text") or ""))
    a = strip_closing_formulas(strip_opening_formulas(a)) if a else a
    return [a] if a and answer_reject(a) is None else []


def fatwa_question_documents(row: dict) -> list[str]:
    """Fatwa page: the asker's own question when it is a personal account (same rules as the
    consultation questions; most fatwa questions are one or two lines and fail the 150-word window)."""
    q, a = split_qa(str(row.get("text") or ""))
    return [q] if q and a and own_post_reject(q, forum=False) is None else []


def consult_question_documents(row: dict) -> list[str]:
    """islamweb consultation: the asker's own question (a personal account in the first person)."""
    q, a = split_qa(str(row.get("text") or ""))
    return [q] if q and a and own_post_reject(q, forum=False) is None else []


def fatwa_documents(row: dict) -> list[str]:
    """Fatwa page: the mufti's answer (religious formulas allowed; the source is capped by weight)."""
    _q, a = split_qa(str(row.get("text") or ""))
    if not a or copied_marker(a) or adult_or_spam(a):
        return []
    return [a]


_TRAIL_STAMP = re.compile(r"\s*\d?\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2}:\d{2})?\s*$")


def medical_documents(row: dict) -> list[str]:
    """altibbi/webteb: every doctor's answer separately (an answer is one paragraph; a page mixes several
    doctors and related questions), the asker's question excluded; the trailing timestamp goes."""
    lines = _until_footer(_qa_lines(str(row.get("text") or "")))
    out = []
    for ln in lines:
        a = _TRAIL_STAMP.sub("", ln)
        if len(a.split()) >= 60 and "؟" not in a[:200] and answer_reject(a) is None:
            out.append(a)
    return out


_EJABAT_SEP = re.compile(
    r"^\s*(?:الملاحظة|ملحق|الإجابة|الاجابة)\s*#\s*\d+|^\s*الإجابات\s*\(\d+\)|^\s*\d{1,2}/\d{1,2}/\d{4}"
    r"|Answer posting|التصنيف بحسب|التصويت|الوقت\s*$|لا يمكن ترك|تعذر تحميل|كان هناك خطأ|تمت إزالة"
)


def ejabat_documents(row: dict) -> list[str]:
    """Google Ejabat: blocks between answer/notes headers and timestamps; an answer must address the asker
    and not be pasted (Wikipedia, credited articles, news)."""
    blocks: list[list[str]] = [[]]
    for ln in _qa_lines(str(row.get("text") or "")):
        if _EJABAT_SEP.search(ln):
            blocks.append([])
        elif ln:
            blocks[-1].append(ln)
    out = []
    for b in blocks:
        a = _join_clean(b)
        if a and answer_reject(a) is None:
            out.append(a)
    return out


_QALB_ID = re.compile(r"^\s*S\d{3}_T\d_\S+\s*|^\s*S\s+")


def detokenize_ar(text: str) -> str:
    """Undo QALB's tokenization: drop the essay id prefix, no space before ``، . : ؛ ؟ ! )`` and after ``(``,
    ``9 : 15`` -> ``9:15``."""
    t = _QALB_ID.sub("", text or "")
    t = re.sub(r"(\d)\s*:\s*(\d)", r"\1:\2", t)
    t = re.sub(r"\s+([،,.:;؛؟?!)\]»])", r"\1", t)
    t = re.sub(r"([(\[«])\s+", r"\1", t)
    return re.sub(r"[ \t]{2,}", " ", t).strip()


def clean_abw(text: str) -> str:
    """Abu El-Khair: doubled single quotes ``''''`` / ``''`` and doubled ``""`` are quotation marks; the
    byline/dateline lead goes (``strip_news_lead``)."""
    t = re.sub(r"'{2,}", '"', text or "")
    t = re.sub(r'"{2,}', '"', t)
    return strip_news_tail(_news_start(strip_news_lead(unwrap_ar(t))))


def news_prefix(text: str) -> str:
    """The article's leading paragraphs up to a length drawn per text like an excerpt's (normal 230 +- 55
    words, clipped to 150-350; seeded by the text): the excerpt of a news item must start at its beginning.
    Without the cut, a first piece that fails a check (Latin words, PII) lets the excerpter fall back to a
    later piece that starts mid-report (``وأضاف بيان للسفارة ...``، ``لكن الخيارات ...``). A first paragraph
    longer than the target is kept whole (it is cut at sentence ends later, from its start)."""
    import numpy as np

    from humanizer_eval.pool.clean import DEFAULT_FILTERS as F
    from humanizer_eval.pool.clean import stable_int

    paras = [p for p in re.split(r"\n\s*\n|\n", (text or "").strip()) if p.strip()]
    if not paras:
        return ""
    rng = np.random.default_rng(stable_int("news_prefix:" + paras[0][:200]))
    target = float(np.clip(rng.normal(F.target_mean_words, F.target_sd_words), F.min_words, F.max_words))
    out = [paras[0]]
    n = len(paras[0].split())
    for p in paras[1:]:
        w = len(p.split())
        if n >= F.min_words and (n + w > F.max_words or abs(n + w - target) >= abs(n - target)):
            break
        out.append(p)
        n += w
    return "\n\n".join(out)


# --------------------------------------------------------------------------- news bylines and datelines
_AGENCY = (
    r"(?:[أا] ?ف ?ب|[أا]\.ف\.ب|رويترز|وام|واس|[أا] ?ش ?[أا]|قنا|كونا|د ?ب ?[أا]|يو ?بي ?[أا]ي|بنا|سانا|وفا"
    r"|[أا]ب|وكالات)"
)
#: ``باريس (أ ف ب) -`` / ``(رويترز) -`` / ``دبي - "الخليج":`` / ``غزة: «الخليج»، وكالات`` at the start
_DATELINE = re.compile(
    r"^(?:[ء-ي]{2,15}(?: [ء-ي]{2,15})?\s?)?\(" + _AGENCY + r"(?:\s?[-/،,]\s?" + _AGENCY + r")*\)\s?[-–—:]?\s*"
    r"|^[ء-ي ]{2,25}\s?[-–—:]\s?[\"«][^\"»\n]{1,20}[\"»](?:\s?[،,]\s?" + _AGENCY + r")?\s?[:،,-]?\s*"
    r"|^[ء-ي]{2,15}(?: [ء-ي]{2,15})?\s?[-–—:]\s?" + _AGENCY + r"\s?[:،,-]\s*"
)
_NAME_CITY = re.compile(r"^([ء-ي]{2,15}(?: [ء-ي]{2,15}){0,2})\s?[-–—]\s?([ء-ي]{2,15})\s")
_BYLINE_SHORT = re.compile(r"^[ء-ي]{2,15}(?: [ء-ي]{2,15}){0,3}$")


def strip_news_lead(text: str) -> str:
    """Remove the byline and dateline of a news text (the English pool strips them too: names of real
    reporters and agency tags are quasi-PII and an obvious human-vs-AI cue):

    * a first line of 1-4 Arabic words without punctuation (``سارة مطر``);
    * a dateline ``باريس (أ ف ب) -``, ``دبي - "الخليج":``, ``غزة: «الخليج»، وكالات``;
    * ``<name>-<city>`` (Al Jazeera: ``محمد المنشاوي-واشنطن``) when the first word is a given name.
    """
    from humanizer_eval.pool.cluster import AR_GIVEN_KEYS, term_key

    lines = (text or "").strip().split("\n")
    while lines and (not lines[0].strip() or _BYLINE_SHORT.match(lines[0].strip())):
        lines.pop(0)
    t = "\n".join(lines).lstrip()
    for _ in range(2):
        m = _DATELINE.match(t)
        if m and m.end() < 120:
            t = t[m.end() :].lstrip()
    m = _NAME_CITY.match(t)
    if m and term_key(m.group(1).split()[0]) in AR_GIVEN_KEYS:
        t = t[m.end() :].lstrip()
    return t


def glued_byline(text: str) -> bool:
    """SANAD/Al-Khaleej glue the reporter's name to the first word (``غيث خوري لكل تجربة``): a text that
    starts with a given name cannot be told apart from one that starts with a name as subject, so such
    texts are dropped rather than keep a name."""
    from humanizer_eval.pool.cluster import AR_GIVEN_KEYS, term_key

    first = re.findall(r"[ء-ي]+", text[:40])
    return bool(first) and term_key(first[0]) in AR_GIVEN_KEYS


#: a text that starts in the middle of a report (``وأضاف أن ...``): the scrape lost its beginning
_CONTINUATION = re.compile(r"^[وف](?:[أا]ضاف|تابع|[أا]كد|قال|[أا]شار|[أا]وضح|لفت|ختم|[أا]عرب|شدد)")


def _news_start(text: str) -> str:
    return "" if _CONTINUATION.match(text) else text


def clean_sanad(text: str) -> str:
    t = strip_sanad_header(strip_news_lead(clean_lead_paras(text)))
    return "" if glued_byline(t) else strip_news_tail(_news_start(t))


#: ``<city>:`` / ``<city> <reporter>:`` / ``ووكالات:`` dateline in front of a SANAD (Al-Khaleej) lead
_COLON_DATELINE = re.compile(r"^[ء-ي]{2,15}(?: [ء-ي]{2,15}){0,2}\s?[:،,]?\s?(?:وكالات|ووكالات)?\s?:\s+")
_SITE_TAG = re.compile(r"^\s*(?:الحدث|العربية)\s?\.\s?نت\s*")


def strip_sanad_header(text: str) -> str:
    """SANAD (Al-Arabiya, Al-Khaleej) leads keep the page header: ``<headline> <dateline or source> <lead>``
    on lines of their own or separated by runs of spaces (``احذر.. أعواد القطن ...`` /
    ``العربية. نت، رويترز`` / ``أفادت دراسة ...``), a bare ``الحدث. نت`` tag, or a colon dateline
    (``بغداد: زيدان الربيعي رفض ...``، ``ووكالات: وصفت ...``). They go;
    a reporter's name left at the start is then caught by ``glued_byline``. The rest must keep >= 40 words."""
    t = (text or "").lstrip()
    segs = re.split(r"[^\S\n]{2,}|\n\s*", t, maxsplit=2)
    if (
        len(segs) == 3
        and len(segs[0].split()) <= 20
        and len(segs[1].split()) <= 8
        and len(segs[2].split()) >= 40
    ):
        t = segs[2]
    t = _SITE_TAG.sub("", t).lstrip()
    for _ in range(2):
        m = _COLON_DATELINE.match(t)
        if m and len(t[m.end() :].split()) >= 40:
            t = t[m.end() :]
    return t


def clean_aljazeera(text: str) -> str:
    return news_prefix(strip_news_tail(strip_photo_captions(_news_start(strip_news_lead(unwrap_ar(text))))))


#: photo banks and outlets credited under Al Jazeera pictures; the scrape glues the caption into the text
_PHOTO_CREDIT = (
    r"الجزيرة|الجزيرة نت|رويترز|غيتي|غيتي إيميجز|مواقع التواصل"
    r"|مواقع التواصل الاجتماعي|الأناضول|بيكسابي|بيكسلز"
    r"|الأوروبية|ويكيبيديا|ويكيميديا كومونز|الفرنسية|الألمانية"
    r"|الصحافة الإيرانية|الصحافة الأوروبية|أسوشيتد برس"
    r"|شترستوك|أرشيف|الأرشيف|مواقع إلكترونية|مواقع الكترونية|يمين|يسار|وسط|الثاني من اليمين|الثاني من اليسار"
)
_PHOTO_CAPTION = re.compile(
    r"(?:(?<=[.!؟?»\")])|^)[ \t]*[^.!؟?\n()]{2,220}?\(\s*(?:"
    + _PHOTO_CREDIT
    + r")(?:\s?[-/،,]\s?(?:"
    + _PHOTO_CREDIT
    + r"))*\s*\)[ \t]*",
    re.M,
)


def strip_photo_captions(text: str) -> str:
    """Al Jazeera: a photo caption glued into the article (``محلات التحف تأثرت بتراجع عدد السياح (الجزيرة)``)
    goes, from the end of the previous sentence to the credit; 28% of the articles carry at least one."""
    t = text or ""
    for _ in range(6):
        new = _PHOTO_CAPTION.sub(" ", t)
        if new == t:
            break
        t = new
    return re.sub(r"[ \t]{2,}", " ", t).strip()


#: an agency / photo-credit tag in parentheses: initials with dots and spaces (``(أ .ف .ب)``، ``(يو. بي.
#: آي)``،
#: ``(د ب أ)``، ``(وام)``) or a named agency, outlet or photo bank
_TAG_NAMES = (
    r"وكالات|رويترز|الجزيرة|الجزيرة نت|مواقع التواصل"
    r"|مواقع التواصل الاجتماعي|غيتي|غيتي إيميجز|بيكسابي|ويكيبيديا"
    r"|الأوروبية|الفرنسية|الأناضول|أسوشيتد برس|سبوتنيك|شينخوا"
    r"|الألمانية|الصحافة الفرنسية|أرشيف|الأرشيف|رويترز-أرشيف"
)
_AGENCY_TAG = (
    r"\(\s*(?:(?:[ء-ي]{1,3}\s?\.?\s?){1,4}|(?:"
    + _TAG_NAMES
    + r")(?:\s?[-/،,]\s?(?:"
    + _TAG_NAMES
    + r"))*)\s*\)"
)
_TAIL_TAG = re.compile(r"[\s.،,]*" + _AGENCY_TAG + r"\s*\.?\s*$")
#: a photo caption line ending with a credit (``... (الجزيرة)``)
_CAPTION_LINE = re.compile(
    r"^[^\n.]{0,200}\(\s*(?:" + _TAG_NAMES + r")(?:\s?[-/،,]\s?(?:" + _TAG_NAMES + r"))*\s*\)\s*$"
)
_TAIL_NUMBER = re.compile(r"\s*\(\s*\d{1,3}\s*\)\s*\.?\s*$")
#: ``عن "وول ستريت جورنال"`` / ``(عن الحياة)``: the item is retold from another outlet
_RETOLD = re.compile(r"^\(?\s*(?:نقلا\s+)?عن\s+[\"«]?[^()\n]{2,40}[\"»]?\s*\)?\s*\.?$")


def strip_news_tail(text: str) -> str:
    """Remove what news items carry after the last sentence: the agency tag (``... الماضي. (أ .ف .ب)``),
    a last line that is the reporter's name (1-4 words without punctuation, ``زايد المحرمي``), a trailing
    ``(90).``, photo-caption lines ending with a credit. A text that ends with ``عن "وول ستريت جورنال"`` is
    retold from another outlet and is dropped (empty string)."""
    lines = [ln for ln in (text or "").split("\n")]
    lines = [
        ln
        for i, ln in enumerate(lines)
        if i == len(lines) - 1 or not (_CAPTION_LINE.match(ln.strip()) and len(ln.split()) <= 25)
    ]
    while lines and not lines[-1].strip():
        lines.pop()
    for _ in range(3):
        if not lines:
            break
        last = lines[-1].strip()
        if _RETOLD.match(last):
            return ""
        if 1 <= len(last.split()) <= 4 and re.fullmatch(r"[ء-ي ]+", last) and len(lines) > 1:
            lines.pop()
        else:
            new = _TAIL_NUMBER.sub("", _TAIL_TAG.sub("", lines[-1]))
            if new == lines[-1]:
                break
            lines[-1] = new.rstrip()
            if lines[-1] and not re.search(r"[.!?؟…»\"”)]$", lines[-1]):
                lines[-1] += "."
        while lines and not lines[-1].strip():
            lines.pop()
    return "\n".join(lines).strip()


#: Al Jazeera Net staff bylines that open ``content`` with a description that repeats them (read from the
#: dataset's most frequent openings), plus ``خاص-الجزيرة نت`` and ``د. <name> <name>``
_AJ_BYLINE = re.compile(
    r"^(?:حاوره[اـ]?\s*:\s*[ء-ي]{2,15}(?: [ء-ي]{2,15}){1,2}(?= [ء-ي])"
    r"|زهراء مجدي|فريدة أحمد|فكرت المهدي|ماري هارون"
    r"|آيات جودت|عمران عبد الله|الصغير الغربي|بسمة خالد|يارا عيسى"
    r"|براء نزار ريان|براء نزار|الصغير محمد الغربي|سها فريد|منة جميل"
    r"|ليلى علي|طارق قابيل|شادي عبد الحافظ|خاص\s?[-–]\s?الجزيرة نت"
    r"|د\s?\.\s?[ء-ي]{2,15}(?: أبو| عبد)? [ء-ي]{2,15}(?= [ء-ي]))\s+"
)


def aljazeera_documents(row: dict) -> list[str]:
    """Al Jazeera ``content`` starts with the author's name (``ليلى علي باستخدام التلسكوب ...``,
    ``خليل مبروك-إسطنبول شهدت ...``); the ``description`` field is the same lead without it, so the content
    starts where the description's first three words occur (within its first 15 words). Without such a match,
    a ``<name>-<city>`` dateline goes, and so do two words (three after ``عبد``/``أبو``) that start with a
    given name the description does not start with."""
    from humanizer_eval.pool.cluster import AR_GIVEN_KEYS, term_key

    content = str(row.get("content") or "").lstrip()
    if m := _AJ_BYLINE.match(content):
        return [content[m.end() :]]
    desc = words(str(row.get("description") or ""), "ar")[:3]
    toks = list(re.finditer(r"\S+", content))
    folded = [" ".join(words(m.group(0), "ar")) for m in toks[:19]]
    if len(desc) == 3 and folded[:3] != desc:
        for i in range(1, 16):
            if " ".join(folded[i : i + 3]).split()[:3] == desc:
                prefix = content[: toks[i].start()]
                # a byline has >= 2 words or a dash (``طهران-الجزيرة نت``); one word is a lead the
                # description dropped (``رصد تقرير حديث ...``)
                if (i >= 2 or "-" in prefix or "–" in prefix) and not re.search(r"[.،,؛:!؟?]", prefix):
                    return [content[toks[i].start() :]]
                break
    if len(desc) == 3 and folded[:3] == desc:
        return [content] if content.strip() else []
    m = re.match(
        r"^[ء-ي]{2,15}(?: [ء-ي]{2,15}){1,3}\s?[-–]\s?(?:الجزيرة نت|[ء-ي]{2,15})"
        r"(?: (?:المحتلة|الغربية|الشرقية|الشمالية|الجنوبية|سوريا|نت|الشيخ|حلب|إدلب|الفلسطينية|الله))?"
        r"(?:/[ء-ي]+)?\s",
        content,
    )
    if m and len(content[: m.end()].split()) <= 5:
        return [content[m.end() :]]
    if len(toks) > 4 and term_key(toks[0].group(0)) in AR_GIVEN_KEYS and (not desc or folded[0] != desc[0]):
        n = 3 if folded[0] in ("عبد", "ابو") or folded[1] in ("عبد", "ابو", "بن") else 2
        return [content[toks[n].start() :]]
    return [content] if content.strip() else []


_BIDI_DECIMAL = re.compile(r"(?<![\d.])(\d+) \.(\d+)(?![\d.])")


def fix_bidi_numbers(text: str) -> str:
    """Decimals scrambled by a right-to-left export (``63 .40`` for 40.63, SANAD/Al-Khaleej)."""
    return _BIDI_DECIMAL.sub(r"\2.\1", text)


def translation_row(field: str, genre: str = ""):
    """Row filter: a credited translation (``translation_marker``), and with ``genre`` the translation
    guard (``translation_guard``)."""

    def f(row: dict) -> str | None:
        text = str(row.get(field) or "")
        if translation_marker(text):
            return "translated"
        return translation_guard(text, genre) if genre else None

    return f


def clean_lead_paras(text: str) -> str:
    """News datasets whose text starts with the headline and a source line: drop leading short paragraphs
    (< 10 words); runs of 3+ spaces are paragraph breaks (Khaleej 2004)."""
    t = re.sub(r" {3,}", "\n\n", (text or "").strip())
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", t) if p.strip()]
    while paras and len(paras[0].split()) < 10:
        paras.pop(0)
    return fix_bidi_numbers(fix_spacing_ar("\n\n".join(paras)))


_FOOTNOTE = re.compile(r"\s?\[\d{1,3}\]|\(\d{1,3}\)(?=\s|$)")


def clean_hindawi(text: str) -> str:
    """Hindawi chapters: the edition's added harakat and footnote marks go (diacritics are optional in
    Arabic and would mark the reference texts against AI inputs, which never carry them)."""
    t = AR_DIACRITICS.sub("", (text or "").replace(AR_TATWEEL, ""))
    return _FOOTNOTE.sub("", t)


# --------------------------------------------------------------------------- Hindawi native authors
#: native Arabic authors of literary prose (novels, stories, literary essays) who died before 2000:
#: their works are public domain and certainly pre-2022; chapters with a ``translator`` are dropped
HINDAWI_CREATIVE_AUTHORS: tuple[str, ...] = (
    "جرجي زيدان",  # d. 1914, historical novels
    "مصطفى لطفي المنفلوطي",  # d. 1924
    "مصطفى صادق الرافعي",  # d. 1937
    "مي زيادة",  # d. 1941
    "جبران خليل جبران",  # d. 1931 (Arabic works only: translations carry a translator)
    "إبراهيم عبد القادر المازني",  # d. 1949
    "محمد حسين هيكل",  # d. 1956
    "علي الجارم",  # d. 1949
    "محمد فريد أبو حديد",  # d. 1967
    "أمين الريحاني",  # d. 1940
    "مارون عبود",  # d. 1962
    "فرح أنطون",  # d. 1922
    "زينب فواز",  # d. 1914
    "محمد المويلحي",  # d. 1930
    "محمود طاهر حقي",  # d. 1964
    "أحمد رضا حوحو",  # d. 1956
    "محمد سعيد العريان",  # d. 1964
    "نقولا حداد",  # d. 1954
    "يعقوب صروف",  # d. 1927
    "محمود تيمور",  # d. 1973
    "توفيق الحكيم",  # d. 1987
    "طه حسين",  # d. 1973
    "عباس محمود العقاد",  # d. 1964 (literary essays; Sara)
    "ميخائيل نعيمة",  # d. 1988
    "خليل السكاكيني",  # d. 1953
    "عبد الرحمن شكري",  # d. 1958
)
_AUTHOR_KEYS = tuple(
    fold(re.sub(r"\s+", "", AR_DIACRITICS.sub("", a)), "ar") for a in HINDAWI_CREATIVE_AUTHORS
)
_ATTR_AUTHOR = re.compile(r"author: ([^;)]*)")


def hindawi_native(row: dict) -> str | None:
    attr = str(row.get("attribution") or "")
    if "translator" in attr.lower():
        return "translated"
    m = _ATTR_AUTHOR.search(attr)
    if not m:
        return "no_author"
    key = fold(re.sub(r"\s+", "", AR_DIACRITICS.sub("", m.group(1))), "ar")
    key = key.replace("ى", "ي")
    if not any(a in key for a in _AUTHOR_KEYS):
        return "author_not_allowed"
    if str(row.get("section_type") or "chapter") != "chapter":
        return "not_chapter"
    return None


# --------------------------------------------------------------------------- ASJP
def asjp_arabic_abstract(row: dict) -> str | None:
    from humanizer_eval.lang import arabic_share

    abstract = str(row.get("abstract") or "")
    if arabic_share(abstract) < 0.9:
        return "not_arabic"
    return None


def asjp_date(value: object) -> datetime | None:
    s = str(value or "").strip()
    try:
        return datetime.strptime(s[:10], "%Y/%m/%d").replace(tzinfo=UTC)
    except ValueError:
        return parse_date(s.replace("/", "-"))


# --------------------------------------------------------------------------- academic: papers and abstracts
# Read of the FineWeb-2 ``academic`` bucket (329 k rows, 70 random rows): ~65% university news (a dean's
# visit, a thesis defence, a workshop), ~15% department/admission/FAQ pages, a few spam or news sites with
# "journal" in the host (hapijournal, elaphjournal, castle-journal, womenshealthcarejournal), translated
# science news (arabicedition.nature.com), law-code articles (legallaw.ul.edu.lb), Alukah sermons; real
# scholarly prose was < 10% -- thesis abstracts (srv4.eulc.edu.eg), journal article pages (ASJP,
# revues.univ-ouargla.dz, OJS ``/article/view/``, digitalcommons, repositories) and faculty paper pages.
# So the source keeps only pages that *are* a paper or an abstract (``paper_page``) and starts the
# excerpt at the abstract (``clean_paper_ar``).

#: an abstract heading on its own line (``المستخلص``, ``ملخص البحث``, ``الملخص باللغة العربية`` ...)
_ABSTRACT_HEAD = re.compile(
    r"^[\s\-–—•*:]*(?:ال)?(?:مستخلص|ملخص)(?:\s(?:ال)?(?:دراس[ةه]|بحث|رسال[ةه]|[أا]طروح[ةه]|مقال[ةه]?"
    r"|عربي|باللغ[ةه] العربي[ةه]))?(?:\s?باللغ[ةه] العربي[ةه])?\s*[:：.]?\s*$",
    re.M,
)
#: sentences that only a paper / thesis abstract writes ("the study aimed at", "the study sample")
_PAPER_SENT = re.compile(
    r"(?:هدفت|تهدف|يهدف|هدف|يسعى|تسعى|يتناول|تتناول|يحاول|تحاول) (?:هذه |هذا )?(?:الدراس[ةه]|البحث|الورق[ةه]"
    r"|المقال[ةه]?|الرسال[ةه]|الأطروح[ةه]|الاطروح[ةه])(?: الحالي[ةه])?"
    r"|مشكل[ةه] (?:الدراس[ةه]|البحث)|(?:توصلت|خلصت|كشفت|أظهرت|اظهرت) (?:نتائج )?(?:الدراس[ةه]|البحث)"
    r"|عين[ةه] (?:الدراس[ةه]|البحث)|(?:منهج|فرضيات|فروض|[أا]سئل[ةه]) (?:الدراس[ةه]|البحث)"
    r"|(?:استخدم|اعتمد|اتبع)(?:ت)? (?:الباحث[ةه]?|الدراس[ةه]) (?:المنهج|على المنهج)"
)
#: university news about a paper ("a thesis was defended", "the college organised ... in the presence of")
_ACADEMIC_NEWS = re.compile(
    r"ناقش(?:ت)? (?:رسال[ةه]|[أا]طروح[ةه])|نوقشت|مناقش[ةه] (?:رسال[ةه]|[أا]طروح[ةه])"
    r"|نظم(?:ت)? |[أا]قام(?:ت)? |عقد(?:ت)? |برعاي[ةه]|بحضور|استقبل(?:ت)? "
    r"|شارك(?:ت)? (?:التدريسي|الدكتور|[أا]ستاذ|عميد)"
    r"|(?:التي|الذي) (?:تقدم|تقدمت|قدمها|قدمه|[أا]عدها|[أا]عده) (?:بها |به )?(?:الطالب|الباحث)"
)
#: one of these is enough: a news report on a thesis defence or a thesis title page
_THESIS_NEWS = re.compile(
    r"قررت (?:لجن[ةه] المناقش[ةه]|اللجن[ةه])|[أا]شرف عليها|[أا]شرف عليه الدكتور|[إا]نتهى\s?/|للطالب[ةه]?\s?\("
    r"|على صعيد متصل|مقدم[ةه] من (?:الباحث|الطالب)|[إا]شراف\s?:?\s?[أا]\.?\s?د"
    r"|(?:ناقشت|تناقش) (?:رسال[ةه]|[أا]طروح[ةه])"
    r"|حصل(?:ت)? (?:ال)?(?:طالب|باحث|مدرس|دارس)[ةه]? .{0,60}على (?:شهاد[ةه]|درج[ةه])"
    r"|^.{0,200}(?:نائب رئيس|رئيس|عميد|مساعد عميد) (?:جامع[ةه]|كلي[ةه])"
    r"|^\s*و(?:توضح|[أا]وضح|بين|تبين|تقول|يقول|[أا]شار|[أا]شارت) (?:ال)?(?:باحث|طالب)"
)
#: a journal's own description / call for papers / SEO "how to write a thesis" page, not a paper
_JOURNAL_BLURB = re.compile(
    r"مجل[ةه] (?:علمي[ةه] )?محكم[ةه] (?:تصدر|تنشر|دولي[ةه])|قواعد النشر|شروط النشر|تقبل المجل[ةه]"
    r"|فهرس المحتويات|يدعو الباحثين|آخر [أا]جل لاستقبال|Times New Roman|لا يتجاوز \(?\d+\)? كلم"
    r"|لا تقل عن ثلاث كلمات"
)
#: text copied out of a PDF with broken glyphs: lam-alef split (``اإلسامية``, ``املعاصر``) or the Arabic
#: presentation letters some PDF fonts map to (U+063B-U+063F: ``عمى مف حمؿ``)
_PDF_GARBLE = re.compile(r"[ػؼؽؾؿ]|(?<![ء-ي])[وبلفك]?(?:اإل|األ|اآل|امل[ء-ي])|(?<=[ء-ي])اال(?=[ء-ي])")


#: a single Arabic letter standing alone (``ال د راسة``, ``أ همل``): spaces inserted inside words by the PDF
#: extraction; و (and), the citation abbreviations (ص، د، م، ج، هـ، ق، ت = died) and a letter before a
#: number (``ب 12``, ``ل 2``) are ordinary
_NOT_LONE = "\u0621-\u065f\u0670\u0640\\d٠-٩./"  # letters, harakat, tatweel, digits, ``.``, ``/``
_LONE_LETTER = re.compile(rf"(?<![{_NOT_LONE}])[ءابثحخذرزسشضطظعغفكلنيىةأإآئؤ](?![{_NOT_LONE}]|\s?\d)")


def pdf_garbled(text: str) -> bool:
    """Text extracted from a PDF with broken Arabic glyphs (>= 3 telltale sequences) or with spaces inside
    words (>= 4 lone letters)."""
    head = text[:6000]
    return len(_PDF_GARBLE.findall(head)) >= 3 or len(_LONE_LETTER.findall(head)) >= 4


#: hosts of the bucket whose pages are news, spam, law codes or translations, never papers
ACADEMIC_BLOCK_HOSTS: tuple[str, ...] = (
    "arabicedition.nature.com",  # Nature Arabic edition: translations
    "womenshealthcarejournal.com",
    "thejournal.eu",
    "elaphjournal.com",
    "hapijournal.com",
    "castle-journal.com",
    "castle-journal.info",
    "lexpertjournal.net",
    "aljournal.com",
    "legallaw.ul.edu.lb",  # Lebanese law codes, article by article
    "legiliban.ul.edu.lb",
    "quran.ksu.edu.sa",
    "rs.ksu.edu.sa",  # "Risalat al-Jami'a": retold science news ("كشفت دراسة ...")
    "alukah.net",  # mostly sermons / da'wa; scholarly articles cannot be told apart reliably
)
_NEWS_SUBDOMAIN = re.compile(r"^(?:news|pressfile|press|media|ujnews\d?|newsroom)\.")
#: repository / journal / thesis-library pages (read: abstracts and papers, little news)
_REPO_HOST = re.compile(
    r"(?:^|\.)(?:journals?|revues?|repository|dspace|qspace"
    r"|scholarworks|digitalcommons|e-print|eprints|library)\."
    r"|journal|srv4\.eulc|asjp\.cerist|mandumah|almanhal"
)
_REPO_PATH = re.compile(
    r"/article/view|/index\.php/[^/]+/article|/ojs/|ArticleShow|/handle/\d|/bitstream/|Thesis|abstract|/vol\d"
    r"|/iss(?:ue)?[_/-]?\d|ajsrp\.com/m\d",
    re.I,
)
_NEWS_PATH = re.compile(r"/news|/akhbar|/اخبار|/أخبار|/events?/|/activities/", re.I)
#: journals of non-Arab countries (Arabic written by learners: Indonesia, Malaysia, Iran, Pakistan, Turkey)
_NON_ARAB_TLD = re.compile(r"\.(?:id|my|ir|pk|tr|af|in|ng|bd)$")
#: native scholarly sites of the ``magazine`` bucket (read: humanities research papers and essays)
SCHOLARLY_HOSTS: tuple[str, ...] = ("mominoun.com",)
ACADEMIC_RELIGIOUS_MAX_PER100 = 0.8
ACADEMIC_MIN_MARKERS = 4


def paper_page(text: str) -> bool:
    """A page that is a paper or an abstract: an abstract heading line, or a sentence that only an abstract
    or a paper writes (``هدفت الدراسة``, ``عينة الدراسة``, ``منهج البحث`` ...)."""
    head = text[:8000]
    return bool(_ABSTRACT_HEAD.search(head) or _PAPER_SENT.search(head))


def academic_reject(url: str, text: str) -> str | None:
    """Row rule of ``ar_fw_academic``: blocked/news hosts, pages that are not a paper, university news,
    religious texts, too little research vocabulary."""
    from humanizer_eval.pool.fineweb_ar import decode_url, url_host

    u = decode_url(url)
    host = url_host(u)
    if host_in(url, ACADEMIC_BLOCK_HOSTS) or _NEWS_SUBDOMAIN.search(host) or _NON_ARAB_TLD.search(host):
        return "host_blocked"
    if _NEWS_PATH.search(u.split(host, 1)[-1]):
        return "academic_news"
    if not paper_page(text):
        return "not_paper"
    if not (_REPO_HOST.search(host) or _REPO_PATH.search(u)) and (
        not _ABSTRACT_HEAD.search(text[:8000]) or _ACADEMIC_NEWS.search(text[:3000])
    ):
        # a general university site: its "paper" pages are mostly news about theses, events and
        # departments; only a page with an abstract heading and no news wording is kept
        return "not_repository"
    if len(_ACADEMIC_NEWS.findall(text[:1500])) >= 2 or _THESIS_NEWS.search(text[:4000]):
        return "academic_news"
    if _JOURNAL_BLURB.search(text[:1500]):
        return "journal_info"
    if pdf_garbled(text):
        return "pdf_garbled"
    if religious_density(text[:6000]) > ACADEMIC_RELIGIOUS_MAX_PER100:
        return "religious"
    if academic_markers(text[:8000]) < ACADEMIC_MIN_MARKERS:
        return "not_academic"
    return None


#: an interview: >= 2 paragraphs that open with a speaker's name and a colon (``هالة فؤاد: أنا ضد ...``)
_SPEAKER = re.compile(r"^[ء-ي]{2,15}(?: [ء-ي]{2,15}){1,3}\s?:\s", re.M)
#: event reports (a lecture was given, a book discussed at the institute)
_EVENT = re.compile(
    r"استضاف(?:ت)? |نظمت مؤسس[ةه]|احتضن(?:ت)? مقر|[أا]لقاها|محاضر[ةه] تحت عنوان|اللقاء الحواري|ندو[ةه] بعنوان"
)
#: an interview or text said to come from another language
_FROM_LANGUAGE = re.compile(
    r"باللغ[ةه] (?:الإنجليزي|الانجليزي|الإنكليزي|الفرنسي|الألماني)[ةه]|حوار مترجم|نقله [إا]لى العربي"
)


#: popular-science news retelling a (mostly foreign) study: "a new American study found ..."
_SCIENCE_NEWS = re.compile(
    r"(?:[أا]ظهرت|كشفت|[أا]كدت|توصلت|وجدت|[أا]شارت|بينت) (?:نتائج )?(?:دراس[ةه]|[أا]بحاث|بحوث) (?:علمي[ةه] )?"
    r"(?:حديث[ةه]|جديد[ةه]|[أا]مريكي[ةه]|[أا]ميركي[ةه]|بريطاني[ةه]|[أا]لماني[ةه]|فرنسي[ةه]|كندي[ةه]|[أا]سترالي[ةه]"
    r"|ياباني[ةه]|صيني[ةه]|[أا]جراها|نشرت)|توصل (?:علماء|باحثون|فريق)|[أا]جراها باحثون"
    r"|(?:قال|[أا]علن|يقول) (?:ال)?باحثون"
    r"|دراس[ةه] (?:[أا]مريكي[ةه]|[أا]ميركي[ةه]|بريطاني[ةه]) حديث[ةه]|نشرت (?:في )?(?:دوري[ةه]|مجل[ةه]) "
    r"|(?:كشفت|[أا]ظهرت|خلصت|[أا]كدت) (?:نتائج )?الدراس[ةه](?:،| التي)"
    r"|الدراس[ةه] التي (?:نشرت|[أا]جريت|[أا]جراها|تحمل|حملت)|[أا]جر(?:ى|ت|يت) (?:\S+ ){0,6}(?<!ال)دراس[ةه]"
)
#: the sentence an abstract opens with: its aim ("هدفت هذه الدراسة إلى", "يتناول البحث")
_AIM_NOUN = r"(?:هذه |هذا )?(?:الدراس[ةه]|البحث|الورق[ةه]|المقال[ةه]?|الرسال[ةه]|الأطروح[ةه])(?: \S+){0,3}? "
_AIM_SENT = re.compile(
    # "aimed at": the aim follows (إلى / لـ / an infinitive noun); a news writer's
    # "هدفت الدراسة 3.236 امرأة" does not
    r"(?:هدفت|تهدف|يهدف|هدف|يسعى|تسعى|يحاول|تحاول) "
    + _AIM_NOUN
    + r"(?:[إا]لى|[إا]لي|ل[ء-ي]|التعرف|الكشف|معرف[ةه]"
    r"|بيان|تحليل|تقييم|تقويم|دراس[ةه]|قياس|تحديد|اختبار|استقصاء|تقصي|رصد|تسليط|[إا]براز|تقديم|فحص)"
    r"|(?:يتناول|تتناول|يناقش|تناقش|يعالج|تعالج) (?:هذه |هذا )?(?:الدراس[ةه]|البحث|الورق[ةه]|المقال[ةه]?"
    r"|الرسال[ةه]|الأطروح[ةه])|مشكل[ةه] (?:الدراس[ةه]|البحث)\s?:"
)
#: a foreign country adjective: a study from abroad retold (translated) when no Arab place is named
_FOREIGN_ADJ = re.compile(
    r"(?:ال)?(?:[أا]مريكي|[أا]ميركي|بريطاني|كندي|[أا]سترالي|[أا]لماني|ياباني|دنماركي|سويدي|نرويجي|هولندي|فرنسي"
    r"|[إا]يطالي|[إا]سباني|سويسري|صيني|كوري|هندي|روسي|فنلندي|بلجيكي)[ةه]?(?![ء-ي])"
)
#: a report about someone's study ("حيث أشار الدكتور", "وأشارت إلى أن")
_REPORTED = re.compile(
    r"[أا]شار(?:ت)? (?:الدكتور|الدكتورة|الباحث|الباحثة|[إا]لى [أا]ن)|[أا]وضح(?:ت)? الدكتور"
)
#: hosts of the content bucket that are translations, research-service guides or Q&A
CONTENT_ACADEMIC_BLOCK_HOSTS: tuple[str, ...] = (
    "hbrarabic.com",
    "scientificamerican.com",
    "oloommagazine.com",
    "educad.me",
    "academiaglobe.com",
    "mobt3ath.com",
    "wefaak.com",
    "bts-academy.com",
    "manaraa.com",
    "ejabat.google.com",
    "syr-res.com",  # popular-science retellings of foreign papers
    "hekmah.org",
)
#: guides on how to write or publish a thesis (SEO pages of research-service sites)
_RESEARCH_HOWTO = re.compile(
    r"(?:كتاب[ةه]|خطوات|[إا]عداد|نشر|كيفي[ةه] (?:كتاب[ةه]|[إا]عداد)) (?:ال)?(?:بحث العلمي|[أا]بحاث"
    r"|رسال[ةه] الماجستير|خط[ةه] البحث)"
    r"|يراعى عند|(?:ينبغي|يجب) على الباحث|الباحث المبتدئ|خدمات (?:البحث|الباحثين)|اطلب (?:الآن|خدمت)"
)
#: an author-year citation (``(الكيلاني، 1990)``) and a paper section heading
_AUTHOR_YEAR = re.compile(r"\([^()\n]{2,60}[،,]\s?(?:19|20)\d\d[^()\n]{0,15}\)")
_PAPER_SECTION = re.compile(
    r"^[\s\-–—•*:0-9٠-٩.)(]*(?:ال)?(?:مقدم[ةه]|الإطار النظري|الاطار النظري|الدراسات السابق[ةه]"
    r"|منهج(?:ي[ةه])? (?:الدراس[ةه]|البحث)|التوصيات|المراجع|قائم[ةه] المراجع)\s*[:：]?\s*$",
    re.M,
)


def content_academic_reject(url: str, text: str) -> str | None:
    """Row rule of ``ar_fw_academic_content`` (the content-prescan bucket ``academic_text``, any host): the
    page must *be* an abstract or a paper -- an abstract heading, an abstract sentence in its first 1 500
    characters, or author-year citations with a paper section heading; popular-science news ("كشفت دراسة
    أمريكية حديثة"), thesis-defence news, how-to-write-a-thesis guides, journal blurbs, garbled PDF copies
    and religious texts go, and so do the hosts blocked for ``ar_fw_academic``."""
    from humanizer_eval.pool.fineweb_ar import decode_url, url_host

    u = decode_url(url)
    host = url_host(u)
    if (
        host_in(url, ACADEMIC_BLOCK_HOSTS + CONTENT_ACADEMIC_BLOCK_HOSTS)
        or _NEWS_SUBDOMAIN.search(host)
        or _NON_ARAB_TLD.search(host)
    ):
        return "host_blocked"
    if _NEWS_PATH.search(u.split(host, 1)[-1]):
        return "academic_news"
    head = text[:8000]
    if _SCIENCE_NEWS.search(head[:3000]):
        return "science_news"
    if _RESEARCH_HOWTO.search(head[:3000]):
        return "research_howto"
    if _PROTOCOL.search(head[:1500]) or _REPORTED.search(head[:800]):
        return "protocol_news"
    if _FOREIGN_ADJ.search(head[:2000]) and not _ARAB_ANCHOR.search(head[:2000]):
        return "foreign_study"
    if len(_ACADEMIC_NEWS.findall(head[:1500])) >= 2 or _THESIS_NEWS.search(head[:4000]):
        return "academic_news"
    lead = _AIM_SENT.search(head[:1500])
    if not lead and (m := _ABSTRACT_HEAD.search(head[:4000])):
        lead = _PAPER_SENT.search(head[m.end() : m.end() + 1000])
    if not lead and not (len(_AUTHOR_YEAR.findall(head)) >= 3 and len(_PAPER_SECTION.findall(head)) >= 2):
        return "not_paper"
    if _JOURNAL_BLURB.search(head[:1500]):
        return "journal_info"
    if pdf_garbled(text):
        return "pdf_garbled"
    if religious_density(text[:6000]) > ACADEMIC_RELIGIOUS_MAX_PER100:
        return "religious"
    if academic_markers(head) < ACADEMIC_MIN_MARKERS:
        return "not_academic"
    return None


def scholarly_reject(url: str, text: str) -> str | None:
    """Row rule of the scholarly-site sources (Mominoun): interviews, event reports, calls for papers,
    texts from another language, garbled PDF copies."""
    head = text[:5000]
    if len(_SPEAKER.findall(head)) >= 2:
        return "interview"
    if _EVENT.search(head[:1500]):
        return "event_report"
    if _JOURNAL_BLURB.search(head):
        return "journal_info"
    if _FROM_LANGUAGE.search(head):
        return "translated"
    if pdf_garbled(text):
        return "pdf_garbled"
    return None


#: the reference list / notes start: everything after it goes
_REFERENCES_HEAD = re.compile(
    r"^[\s\-–—•*:]*(?:قائم[ةه] )?(?:ال)?(?:مراجع|مصادر|هوامش|إحالات|احالات)"
    r"(?: و(?:ال)?(?:مراجع|مصادر|هوامش))?(?: العربي[ةه]| الأجنبي[ةه]| والإحالات)?\s*[:：]?\s*$"
    r"|^\s*(?:references|bibliograph(?:y|ie)|notes)\s*:?\s*$",
    re.M | re.IGNORECASE,
)
#: repository / journal-page chrome inside the text
_PAPER_CHROME = re.compile(
    r"^\s*(?:يوجد فقط \d+ صفح[ةه] متاح[ةه] للعرض العام|الكلمات (?:المفتاحي[ةه]|الدال[ةه])|كلمات مفتاحي[ةه]"
    r"|تاريخ (?:الاستلام|القبول|النشر|الإرسال)|المؤلف(?: المراسل)?\s*:|البريد الإلكتروني|الملخص\s*:\s*$"
    r"|فئ[ةه]\s*:|اسم الباحث|عنوان (?:الدراس[ةه]|الرسال[ةه]|البحث)\s*:|الدرج[ةه] العلمي[ةه]|جه[ةه] الدراس[ةه]"
    r"|رسال[ةه] (?:ماجستير|دكتوراه)\s?[-–]|.{0,80}رسال[ةه] (?:ماجستير|دكتوراه) غير منشور[ةه])",
    re.M,
)
_KEYWORDS_INLINE = re.compile(r"\s*(?:الكلمات (?:المفتاحي[ةه]|الدال[ةه])|كلمات مفتاحي[ةه])\s*[:：].*$", re.M)
#: a footnote mark glued to a word or after it: ``الديمقراطيَّة المزمن([1])``, ``الإعلام؟(1)``
_NOTE_MARK = re.compile(r"(?<=[ء-ي؟.»\"])\([0-9٠-٩]{1,3}\)|\s?\(\[[0-9٠-٩]{1,3}\]\)|\(\)")
#: Persian yeh/kaf of journal platforms built for Persian (``فی القانون الجنائی`` -> ``في القانون الجنائي``)
_PERSIAN_TO_ARABIC = str.maketrans({"ی": "ي", "ک": "ك"})
#: list items numbered with letters / ordinals (``ب- لا توجد فروق``, ``ثانياً: أهمية الدراسة``)
_LETTER_ITEM = re.compile(
    r"^\s*(?:[أ-ي]\s?[-–)_]\s?|[0-9٠-٩]{1,2}\s?[-–.)_](?!\d)"
    r"|(?:[أا]ولا|ثانيا|ثالثا|رابعا|خامسا|سادسا)ً?\s?[:-])"
)
#: journal/repository chrome lines: copyright note (``يتمّ نقلُ حقوق النّشر إلى المجلّة``), OJS links,
#: download buttons, the media unit's signature
_RIGHTS_LINE = re.compile(
    r"حقوق ال\S{0,3}شر|حقوق الطبع|النص الكامل\s?:|المراجع العائد[ةه]|روابط عائد[ةه]|تحميل الملف"
    r"|وحد[ةه] ال[إا]علام|تتميز المجل[ةه]|يمكنكم تحميل|الحقوق الفكري[ةه]|\(c\) ?\d{4}|©|\w+=\{|^\s*\}"
)
#: a word longer than 25 letters: spaces lost in the extraction (``إنالإعلاموالاطلاععلىكل``)
_GLUED_WORD = re.compile(r"[ء-ي]{26,}")
#: ``الملخص:`` / ``ملخص الدراسة:`` glued to the first sentence of the abstract
_ABSTRACT_LEAD = re.compile(
    r"^[\s|]*(?:abstract|résumé|summary)?[\s:|]*(?:(?:ال)?(?:ملخص|مستخلص)(?:[^:\n]{0,25}[:：]|\s(?=[ء-ي])))?\s*",
    re.I,
)
#: a reference-list entry (short line with a year in parentheses)
_REF_LINE = re.compile(r"^\s*(?:\[\d{1,3}\]|\(\d{1,3}\)|\d{1,3}\s?[-.)]\s?)?.{0,80}\(\d{4}\)|^\s*[-–]?\s*\^")


def _latin_line(line: str) -> bool:
    """A line mostly in Latin script (the French/English abstract, journal and author names)."""
    from humanizer_eval.lang import arabic_share

    letters = sum(c.isalpha() for c in line)
    return letters >= 3 and arabic_share(line) < 0.5


#: blind review of pool-ar-v4 (report 16): journal-promotion SEO, thesis catalogue metadata, research-question
#: lists, page markers and glued footnote numbers inside "paper" pages
_PAPER_JUNK = re.compile(
    r"مجلة علمية محكمة تنشر|شروط النشر|تهتم مجلة|خدمات النشر|نشر الأبحاث في|للنشر في مجلات"
    r"|عدد الصفحات|رقم التصنيف|رقم الرسالة|اسم المشرف|إشراف\s*:|المشرف\s*:|الرقم التسلسلي"
    r"|(?:^|\s)س\s?\d\s?[/:)]|\(\s?[أ-ي]\s?\)\s*$|[ء-ي]{3,}\d{1,2}(?=[\s.،])|<!--|&lt;",
    re.M,
)


def clean_paper_ar(text: str) -> str:
    """Paper / thesis / abstract pages: the text starts after the (Arabic) abstract heading, or at the
    first sentence only a paper writes, or at the first long Arabic line; the French/English abstract,
    keywords, repository chrome, citation marks, numbered items, headings and the reference list go."""
    t = _CITE_MARK.sub("", (text or "").replace(AR_TATWEEL, "")).translate(_PERSIAN_TO_ARABIC)
    t = _NOTE_MARK.sub("", t)
    m = _REFERENCES_HEAD.search(t)
    if m and m.start() > 400:
        t = t[: m.start()]
    lines = t.split("\n")
    start = None
    for i, ln in enumerate(lines):
        if _ABSTRACT_HEAD.match(ln) and not _latin_line(ln):
            start = i + 1
            break
    if start is None:
        start = next(
            (i for i, ln in enumerate(lines) if _PAPER_SENT.search(ln) and not _latin_line(ln)), None
        )
    if start is None:
        start = next((i for i, ln in enumerate(lines) if len(ln.split()) >= 20 and not _latin_line(ln)), 0)
    kept = [
        _KEYWORDS_INLINE.sub("", ln)
        for ln in lines[start:]
        if not (
            _latin_line(ln)
            or _PAPER_CHROME.match(ln)
            or _LETTER_ITEM.match(ln)
            or _GLUED_WORD.search(ln)
            or _RIGHTS_LINE.search(ln)
            or len(_TOC_SEP.findall(ln)) >= 4
            or (len(ln.split()) <= 6 and ln.rstrip().endswith((":", "：")))
            or (len(ln.split()) <= 30 and _REF_LINE.match(ln))
        )
    ]
    body = _ABSTRACT_LEAD.sub("", _drop_items_and_headings(unwrap_ar("\n".join(kept))))
    body = fix_spacing_ar(re.sub(r"[ \t]{2,}", " ", body)).strip()
    # a repository listing: several abstracts cut with "..." run together
    if _PAPER_BROKEN_START.match(body) or len(_CUT_ITEM.findall(body)) >= 2 or pdf_garbled(body):
        return ""
    body = _cut_glued_header(body)
    return "" if _PAPER_JUNK.search(body) else body


def _cut_glued_header(body: str) -> str:
    """A title, the author's name and the university glued in front of the abstract sentence on one line
    (``العنف الموجه ضد كبار السن ... فاديا إبراهيم خلف الجفوت جامعة مؤتة، 2009 هدفت هذه الدراسة``): the
    text starts at the abstract sentence when the words before it (<= 40) hold no sentence end."""
    first, sep, rest = body.partition("\n")
    m = _PAPER_SENT.search(first)
    if m and m.start() > 0:
        prefix = first[: m.start()]
        if len(prefix.split()) <= 40 and not re.search(r"[.!?؟]\s", prefix + " "):
            return (first[m.start() :] + sep + rest).strip()
    return body


_CUT_ITEM = re.compile(r"(?:\.\.\.|…)\s*$", re.M)


#: a text that starts inside a report on someone's words (``ويتابع قائلاً``, ``كما يقول``)
#: a table of contents written on one line (``مشكلة البحث – أسئلة البحث – فروض البحث – ...``)
_TOC_SEP = re.compile(r"\s[-–—]{1,2}\s")


def clean_content_paper(text: str) -> str:
    """``clean_paper_ar`` for pages of any host (content prescan): the cleaned text must open as an
    abstract or a paper -- an aim/abstract sentence in its first 400 characters and research vocabulary
    (>= 3 distinct words) in its first 1 200 -- else a page whose abstract sentence sits after spam,
    a health article or an SEO text would pass."""
    body = clean_paper_ar(text)
    m = _AIM_SENT.search(body[:400]) or _PAPER_SENT.search(body[:400])
    if not body or not m:
        return ""
    # sentences before the abstract sentence in the same paragraph are page junk (spam, a teaser, a title)
    para_start = body.rfind("\n", 0, m.start()) + 1
    cut = max(body.rfind(c, para_start, m.start()) for c in ".!؟?")
    if cut >= para_start:
        body = body[cut + 1 :].lstrip()
    return body if academic_markers(body[:1200]) >= 3 else ""


_PAPER_BROKEN_START = re.compile(
    r"^(?:و(?:يتابع|يضيف|تابع|[أا]ضاف|يقول|قال|يرى)|كما (?:يقول|قال|[أا]ضاف))\s|^\S+ \S+ [أا]يضا?ً?\s"
    r"|^(?:ولكن|لكن|[إا]لا [أا]ن|غير [أا]ن|كما|ولذلك|لذلك|لذا|وبالتالي|من هنا|ومن هنا|في المقابل)\s"
)


def asjp_abstract(row: dict) -> str | None:
    """ASJP metadata rows: an Arabic abstract that reads as an abstract (French/English abstracts and
    Arabic titles-only rows go)."""
    if reason := asjp_arabic_abstract(row):
        return reason
    abstract = str(row.get("abstract") or "")
    if translation_marker(abstract):
        return "translated"
    if religious_density(abstract) > ACADEMIC_RELIGIOUS_MAX_PER100:
        return "religious"
    if pdf_garbled(abstract):
        return "pdf_garbled"
    return None


# ------------------------------------------------------------------- business: market news, press, about
# Read of the FineWeb-2 business buckets (60 random rows each):
# * ``market`` (130 k rows, 18 hosts; amwalalghad, cnbcarabia, aleqt, mubasher, alborsanews, argaam): native
#   Egyptian/Gulf business news; ~20% are retold foreign wire stories (Reuters/Bloomberg/AFP: US stocks,
#   Chinese imports, Goldman Sachs -- the Arabic text is a translation), ~13% off topic (sport, a poem,
#   elections, covid in Sweden), ~5% tag/listing pages (``/tag/``, teasers + ``اقرأ المزيد``); chrome:
#   ``طباعة``, ``شاركانسَخ رابِط المَقالْ``, ``2021/04/28 أرقام``, ``الكويت - مباشر:``, ``من - نهى النحاس:``.
# * ``press`` (51 k rows): ~63% government/ministry/council/university news (no business), ~10% PR-wire
#   translations of foreign companies (``/PRNewswire/``, arabpressreleases, sas.com, Valentino, Novelis),
#   ~10% party statements and news reposts (``/وام/``, ``/قنا/``), ~5% JavaScript/menu pages; ~18% native
#   business press (Saudi companies, chambers of commerce).
# * ``about`` (44 k rows, 27 k hosts): ~33% native company about pages (many < 150 words); the rest
#   machine-translated Chinese manufacturer pages, Arabic editions of foreign sites (WhatsApp, FIFA,
#   Latham & Watkins, rudn.ru, .il), government/university/NGO pages, `نبذة عن` biographies, blog comments.

#: native Arab business/financial news sites (the ``market`` bucket; zawya is mostly translated PR)
MARKET_HOSTS: tuple[str, ...] = (
    "argaam.com",
    "mubasher.info",
    "aleqt.com",
    "amwalalghad.com",
    "alborsanews.com",
    "cnbcarabia.com",
    "tadawul.com.sa",
)
_BUSINESS = frozenset(
    fold(w, "ar")
    for w in """
    شركة الشركة الشركات لشركة بشركة شركات أرباح الأرباح ارباح أرباحا إيرادات الإيرادات ايرادات مبيعات
    المبيعات المساهمين المساهمة مساهمة السهم أسهم الأسهم سهم البورصة بورصة تداول التداول الاستثمار
    استثمارات الاستثمارات عملاء العملاء لعملائها عملائنا منتجات المنتجات منتجاتها منتجاتنا خدمات الخدمات
    خدماتنا مشروع المشروع مشروعات مشاريع تمويل التمويل صافي الربح الربع المالية رأسمال التجارية التجاري
    السوق الأسواق المستثمرين المستثمر
    الإدارة الرئيس التنفيذي المنتدب العقاري الصناعية القطاع الخاص اتفاقية تعاقد عقد صفقة الصفقة الاستحواذ
    المصرف البنك بنك التأمين مصنع المصنع الإنتاج إنتاج التسويق تسويق العلامة جودة الجودة مؤسسة المؤسسة
    """.split()
)
#: a foreign news agency or outlet named in the text: the Arabic text retells (translates) a wire story
_FOREIGN_WIRE = re.compile(
    r"رويترز|بلومبرغ|بلومبيرغ|بلومبرج|بلومبيرج|فرانس برس|[أا]سوشيتد برس|وول ستريت جورنال|فاينانشال تايمز"
    r"|فايننشال تايمز|نيويورك تايمز|واشنطن بوست|(?:سي ?[إا]ن ?بي ?سي|CNBC)(?! ?عربي)|Reuters|Bloomberg"
    r"|\((?:[أا] ?ف ?ب|د ?ب ?[أا]|[أا] ?ب)\)|ماركت ووتش|الإيكونوميست|الغارديان|بي ?بي ?سي"
)
#: PR-wire distribution of (foreign) company releases, official news-agency reposts
_PR_WIRE = re.compile(
    r"PR ?Newswire|Business ?Wire|AETOS ?Wire|برنيوزواير|بي آر نيوزواير|بزنس واير"
    r"|[/(]\s?(?:وام|قنا|واس|بنا|كونا|سبأ)\s?[/)]",
    re.I,
)
#: an Arab country, city, currency or exchange: a story about European stocks or Chinese imports that names
#: none is (at aleqt/cnbcarabia) a translated FT/wire piece even when no agency is credited
_ARAB_ANCHOR = re.compile(
    r"مصر|المصري|السعودي|المملك[ةه](?! المتحد[ةه])|الرياض|جد[ةه]|الدمام|الإمارات|الاماراتي|دبي"
    r"|[أا]بوظبي|[أا]بو ظبي|الكويت"
    r"|قطر|الدوح[ةه]|البحرين|عمان|العماني|مسقط|الأردن|الاردن|لبنان|بيروت|العراق|بغداد|ليبيا|تونس|الجزائر"
    r"|المغرب|السودان|اليمن|فلسطين|الخليج|العربي[ةه]?|جنيه|ريال|درهم|دينار|القاهر[ةه]|الإسكندري[ةه]"
)
#: listing pages (teasers of several items run together): tags, archives, paginated indexes
_LISTING_PATH = re.compile(
    r"/(?:tag|tags|category|categories|author|authors|search|page)/|/default\.aspx|[?&]page=\d|archive"
    r"|/press_?releases?/\d{4}/?$",
    re.I,
)
BUSINESS_MIN_TERMS = 3


def business_terms(text: str) -> int:
    """Distinct business words (شركة، أرباح، مبيعات، عملاء، منتجات، الرئيس التنفيذي ...)."""
    return len(set(words(text, "ar")) & _BUSINESS)


def market_reject(url: str, text: str) -> str | None:
    from humanizer_eval.pool.fineweb_ar import decode_url

    if not host_in(url, MARKET_HOSTS):
        return "host_not_allowed"
    if _LISTING_PATH.search(decode_url(url)):
        return "listing_page"
    head = text[:5000]
    if _FOREIGN_WIRE.search(head) or _FOREIGN_REPORT.search(head):
        return "foreign_wire"
    if business_terms(head) < BUSINESS_MIN_TERMS + 2:
        return "not_business"
    if len(_PROTOCOL.findall(head[:2000])) >= 2:
        return "protocol_news"
    if not _ARAB_ANCHOR.search(_lead(head)):
        return "no_arab_anchor"
    return None


def _lead(text: str, chars: int = 600) -> str:
    """The story's lead: the first ``chars`` characters after a short first line (the headline); a bureau
    dateline (``الكويت - مباشر:``) does not count as the story's place."""
    lines = _BIZ_DATELINE.sub("", strip_news_lead(text)).lstrip().split("\n", 1)
    if len(lines) == 2 and len(lines[0].split()) <= 25:
        return lines[0] + " " + lines[1].lstrip()[:chars]
    return lines[0][:chars]


#: Arab ccTLD hosts of companies: ``.com.sa``-style commercial second levels, or a bare Arab ccTLD
_COMMERCIAL_HOST = re.compile(
    r"\.(?:com|co|net|biz)\.(?:sa|ae|eg|qa|kw|bh|om|jo|lb|ly|iq|ps|sy|ye|sd|ma|dz|tn)$"
    r"|^[^.]+\.(?:sa|ae|eg|qa|kw|bh|om|jo|lb|ly|iq|ps|sy|ye|sd)$"
)
#: non-business institutions and localized editions of foreign sites
_INSTITUTION_HOST = re.compile(
    r"(?:^|\.)(?:gov|edu|ac|mil|org|sch|med|net\.gov)\.[a-z]{2}$|(?:^|\.)(?:gov|edu|mil|org|int)$|\.gov\."
    r"|^(?:ar|arabic|ae|sa|ar-sa|ar-ae|mena|me)\.",
)
#: chambers of commerce (business associations) publish business press
_CHAMBER_HOST = re.compile(r"chamber|ghorfa|ghurfa|fsc\.org|bcci|qcci|kcci|omanchamber|ammanchamber", re.I)
PRESS_BLOCK_HOSTS: tuple[str, ...] = (
    "arabpressreleases.com",
    "arabpressreleases.ae",
    "arabpressreleases.qa",
    "arabpressreleases.asia",
    "emiratespressreleases.com",
    "middleeastpressreleases.com",
    "saudiarabiaonlinenews.com",
    "zawya.com",
    "businessarabia.qa",
    "jamalouki.net",
)


#: Arab-ccTLD sites of multinationals (their Arabic pages are translations of the English corporate copy)
_MULTINATIONAL_HOST = re.compile(
    r"(?:^|[.-])(?:shell|exxonmobil|schneider-electric|allianz|mcdonalds|cbre|bupa|sgs|swedishwood|fairmont"
    r"|equinix|orange|vodafone|hotcourses|xforex|moorfields|clevelandclinic\w*|lafarge|york|hsbc|citi|siemens"
    r"|honeywell|nestle|unilever|pepsi\w*|cocacola|nissan|toyota|hyundai|kia|bmw|mercedes\w*|samsung|lg|sony"
    r"|philips|ikea|carrefour\w*|marriott|hilton|accor|ihg|dhl|fedex|pwc|kpmg|deloitte|ey|mckinsey"
    r"|microsoft|oracle|cisco|ibm|hp|dell|sap|huawei|ericsson|nokia|mastercard|visa)\."
)
#: government, royal-court, council, foundation and charity sites under a bare Arab ccTLD
GOV_LIKE_HOSTS: tuple[str, ...] = (
    "government.ae",
    "u.ae",
    "seha.ae",
    "qnl.qa",
    "polytechnic.bh",
    "dubaicares.ae",
    "shura.bh",
    "shura.qa",
    "crownprince.bh",
    "adsc.ae",
    "adfca.ae",
    "sgmb.ae",
    "khalifafoundation.ae",
    "sheikhdrsultan.ae",
    "ecouncil.ae",
    "rak.ae",
    "smartdubai.ae",
    "digitaldubai.ae",
    "mozabintnasser.qa",
    "zho.ae",
    "hamas.ps",
    "nad.ps",
    "mediacenter.ps",
    "mopa.ae",
    "rakmediaoffice.ae",
    "hakomitna.ly",
    "emiratesfoundation.ae",
    "emiratesnaturewwf.ae",
    "hipa.ae",
    "warehouse421.ae",
    "fdf.ae",
    "tbhf.ae",
    "nhra.bh",
    "pma.ps",
    "dmca.ae",
    "mbrsg.ae",
    "hamad.qa",
    "mhao.ae",
    "pcma.ps",
    "f4j.ps",
    "alhussein.jo",
    "snrd.ae",
    "dibbamun.ae",
    "josoorinstitute.qa",
    "dubaisc.ae",
    "nchregypt.org",
)
#: protocol news (congratulations to rulers, a sheikh received someone): honorifics of rulers and ministers
_PROTOCOL = re.compile(
    r"صاحب السمو|سمو الشيخ|سمو الأمير|سموه|معالي|خادم الحرمين|ولي العهد|حفظه الله|حفظهم الله|جلال[ةه] الملك"
    r"|رئيس الدول[ةه]|القياد[ةه] الرشيد[ةه]|[أا]سمى آيات|التهاني والتبريكات|سمو [أا]مير"
)


def business_host(url: str, chambers: bool = False) -> bool:
    """A company (or, for press, chamber of commerce) host under an Arab ccTLD, not an institution or a
    localized edition."""
    from humanizer_eval.pool.fineweb_ar import decode_url, url_host

    h = url_host(decode_url(url))
    if chambers and _CHAMBER_HOST.search(h):
        return True
    if _MULTINATIONAL_HOST.search(h) or host_in(url, GOV_LIKE_HOSTS):
        return False
    return bool(_COMMERCIAL_HOST.search(h)) and not _INSTITUTION_HOST.search(h)


def press_reject(url: str, text: str) -> str | None:
    if host_in(url, PRESS_BLOCK_HOSTS):
        return "host_blocked"
    if not business_host(url, chambers=True):
        return "host_not_business"
    if _LISTING_PATH.search(url):
        return "listing_page"
    head = text[:5000]
    if _PR_WIRE.search(head) or _FOREIGN_WIRE.search(head):
        return "foreign_wire"
    if business_terms(head) < BUSINESS_MIN_TERMS + 1:
        return "not_business"
    if len(_PROTOCOL.findall(head[:2000])) >= 2:
        return "protocol_news"
    if not _ARAB_ANCHOR.search(_lead(head)):
        return "no_arab_anchor"
    # the headline and the first paragraph: either may open with the government body
    lead_lines = [ln for ln in _BIZ_DATELINE.sub("", strip_news_lead(head)).split("\n") if ln.strip()][:2]
    if any(_GOV_SUBJECT.match(ln) for ln in lead_lines):
        return "government_item"
    return None


#: a press item whose subject (in its first words) is a government body: ``أكد هيئة الزكاة والدخل``,
#: ``أعلنت وزارة التجارة``, ``استقبل أمير المنطقة``
_GOV_SUBJECT = re.compile(
    r"^\s*(?:\S+\s){0,4}(?:ال)?(?:معالي|[أا]مين (?:المنطق[ةه]|منطق[ةه]|محافظ[ةه]|العاصم[ةه])|فرع وزار[ةه]"
    r"|وزار[ةه]|وزير|هيئ[ةه]|مجلس الوزراء|مجلس الشورى|الديوان|[أا]مان[ةه]|بلدي[ةه]"
    r"|[إا]مار[ةه]|[أا]مير|محافظ|شرط[ةه]|الجمارك|مصلح[ةه]|المؤسس[ةه] العام[ةه]|الحكوم[ةه]|ديوان)(?![ء-ي])"
)


def about_reject(url: str, text: str) -> str | None:
    if not business_host(url):
        return "host_not_business"
    head = text[:5000]
    if _PR_WIRE.search(head):
        return "foreign_wire"
    if business_terms(head) < BUSINESS_MIN_TERMS:
        return "not_business"
    return None


_ARGAAM_DATE = re.compile(r"^\s*\d{4}/\d{1,2}/\d{1,2}\s+[أا]رقام\s*$")
_SHARE_CHROME = re.compile(r"شارك\s?ا?نس[َ]?خ|انسخ رابط|رابِط المَقالْ|^\s*طباعة\s*$|^\s*[أا]رقام\s*$", re.M)
_CAPTION = re.compile(r"^\s*(?:شعار|من جلس[ةه]|صور[ةه] [أا]رشيفي[ةه]|[أا]رشيفي[ةه])(?:\s|$)")
#: first-line picture captions: "from the proceedings of ...", "part of ...", "during the signing of ..."
_CAPTION_FIRST = re.compile(
    r"^\s*(?:من (?:[أا]عمال|فعاليات|اجتماع|حفل|توقيع|زيار[ةه])|جانب من"
    r"|خلال (?:حفل|توقيع|الزيار[ةه]|زيار[ةه]|اللقاء|لقاء|الاجتماع|اجتماع|افتتاح)"
    r"|[أا]ثناء|لقط[ةه]|صور[ةه]|الصور[ةه])\s"
)
#: site chrome of the business pages: ``ترشيحات:``, ``(تحرير - محمد فاروق)``, cookie notices, the Tadawul
#: disclaimer, ``صورة الصفحة ... محتوى الصفحة`` (SharePoint), image sizes
_BIZ_CHROME_LINE = re.compile(
    r"^\s*(?:ترشيحات\s*:?\s*$|البقاء على اطلاع|\(?تحرير\s?[-–:]|لا تتحمل هيئ[ةه] السوق المالي[ةه])"
    r"|ملفات (?:الكوكيز|تعريف الارتباط)"
)
_PAGE_CHROME = re.compile(r"صور[ةه] (?:الصفح[ةه]|\S+).{0,80}?محتوى الصفح[ةه]|\d+px عرض \* \d+px طول")
#: a text that starts inside a report: ``كما قال: ...``, ``وأضاف ...``, or with a cut word (``م صباح اليوم``)
#: a page whose text starts in the middle: ``كما قال``, a cut word (``م صباح اليوم``), or a conjunction ``و``
#: (``وقد جاء``, ``وتعليقًا على الخبر``) -- unless the word is a noun or verb that starts with و
_BIZ_BROKEN_START = re.compile(
    r"^(?:كما (?:قال|[أا]ضاف|[أا]كد|[أا]شار)|[ء-ي]\s|من جانب(?:ه|ها|هم)"
    r"|(?:[ء-ي]{2,}\S* ){0,3}[ء-ي]{2,}\S* ?\.(?:\s|$)"
    r"|و(?!زار|زير|كال|كيل|فد|قع|صل|افق|دائع|حد|رش|سط|ثيق|ظائف|ارد|قود"
    r"|لي|اصل|اجه|ضع|طن|رق|سائل|جه|صف|عد|فر|فق|دي|زع|سيط|ثائق|حي|جب|اح)[ء-ي])"
)
#: picture captions written as a sentence (``وفي الصورة متعاملون يتابعون ...``)
_CAPTION_SENTENCE = re.compile(r"[^.\n]*(?:وفي الصور[ةه]|في الصور[ةه]\s?:)[^.\n]*\.\s?")
#: ``مباشر:``, ``الكويت - مباشر:``, ``مباشر - عبدالله بدير:``, ``من - نهى النحاس:`` at a paragraph start
_BIZ_DATELINE = re.compile(
    r"^(?:خاص\s)?(?:[ء-ي]{2,15}(?: [ء-ي]{2,15})?\s?[-–—]\s?)?مباشر"
    r"(?:\s?[-–—]\s?[ء-ي]{2,15}(?: [ء-ي]{2,15}){0,2})?\s?:\s*"
    r"|^من\s?[-–—]\s?[ء-ي]{2,15}(?: [ء-ي]{2,15}){0,2}\s?:\s*$"
    r"|^[ء-ي]{2,15}(?: [ء-ي]{2,15}){0,2}\s?_\s",
    re.M,
)
_FIRST_LINE_END = re.compile(r"[.!?؟…]\s*$")


def clean_business_ar(text: str) -> str:
    """Business news / press / about pages: share/print chrome, Argaam date lines, ``مباشر:`` datelines and
    bylines, the headline (a first line without sentence punctuation, <= 25 words), headings and list items
    go; news bylines/datelines are stripped as in news."""
    lines = [
        ln
        for ln in (text or "").replace(AR_TATWEEL, "").split("\n")
        if not (
            _ARGAAM_DATE.match(ln)
            or _SHARE_CHROME.search(ln)
            or _EN_DATE_LINE.search(ln)
            or (_CAPTION.match(ln) and len(ln.split()) <= 15)
            or _BIZ_CHROME_LINE.search(ln)
        )
    ]
    # headline, subtitle and date lines: every leading line without sentence punctuation (<= 25 words);
    # dropped *before* unwrapping, which would glue a long headline to the first paragraph
    while lines and (
        not lines[0].strip() or (len(lines[0].split()) <= 25 and not _FIRST_LINE_END.search(lines[0]))
    ):
        lines.pop(0)
    # a picture caption written as a sentence on the first line (``من أعمال مؤتمر العمل الدولي ...``)
    while len(lines) > 1 and len(lines[0].split()) <= 20 and _CAPTION_FIRST.match(lines[0]):
        lines.pop(0)
        while lines and not lines[0].strip():
            lines.pop(0)
    t = _BIZ_DATELINE.sub("", _CAPTION_SENTENCE.sub("", _PAGE_CHROME.sub("", "\n".join(lines))))
    t = strip_news_lead(clean_web_ar(_drop_items_and_headings(t))).lstrip(" :-–—_|")
    return "" if _BIZ_BROKEN_START.match(t) else _news_start(t)


# --------------------------------------------------------------------------- Hindawi creative books
#: native Arabic fiction and literary prose of the Hindawi editions (Bayanat-Labs/open-arabic-books,
#: ``metadata`` config, read 2026-12-10). Rule: no translator credit and ``is_translation`` false; category
#: ``novels`` (94 books, minus a history book, a classical text, a colloquial text, an anonymous folk tale,
#: a play and Salama Musa's adaptations of foreign stories), plus 36 books of literary prose (stories,
#: sketches, khawater, prose poems) from ``literature``. Not used: ``children.stories`` (Kamel Kilani's
#: retellings of Shakespeare, Defoe, the Nights), essay collections, criticism, the Thousand and One
#: Nights and classical authors (al-Jahiz, Ibn Hazm, Ibn al-Muqaffa).
HINDAWI_CREATIVE_BOOKS: frozenset[str] = frozenset(
    """
    hindawi-13572470 hindawi-13595164 hindawi-13604281 hindawi-13919315 hindawi-14035374
    hindawi-16079748 hindawi-16416838 hindawi-16419535 hindawi-17291520 hindawi-17979520 hindawi-19395315
    hindawi-24070363 hindawi-25714191 hindawi-25868084 hindawi-26042464 hindawi-26938058 hindawi-28493759
    hindawi-29392697 hindawi-29513059 hindawi-30272028 hindawi-30709294 hindawi-30731627 hindawi-31641375
    hindawi-36379464 hindawi-36950604 hindawi-38381358 hindawi-39193740 hindawi-39464158 hindawi-39482082
    hindawi-39649030 hindawi-40204702 hindawi-40915851 hindawi-41728357 hindawi-46094724 hindawi-47351684
    hindawi-49195362 hindawi-49242828 hindawi-50846838 hindawi-53626279 hindawi-58590941 hindawi-59138396
    hindawi-59164131 hindawi-59290207 hindawi-59429042 hindawi-60626970 hindawi-60929519 hindawi-61528174
    hindawi-61641316 hindawi-63502629 hindawi-63724059 hindawi-68024613 hindawi-68042963 hindawi-68690597
    hindawi-69204269 hindawi-69242916 hindawi-69729647 hindawi-70246068 hindawi-70593971 hindawi-71361816
    hindawi-71858151 hindawi-72707304 hindawi-73752425 hindawi-73918028 hindawi-74268029 hindawi-75919582
    hindawi-79591635 hindawi-80272839 hindawi-80603582 hindawi-80968603 hindawi-81407240 hindawi-81504027
    hindawi-81713528 hindawi-81947462 hindawi-82416046 hindawi-82418169 hindawi-82495926 hindawi-83157390
    hindawi-83513693 hindawi-83515363 hindawi-83858057 hindawi-83940694 hindawi-83972649 hindawi-85252495
    hindawi-86057520 hindawi-91708090 hindawi-92031406 hindawi-92527518 hindawi-92529537 hindawi-93085140
    hindawi-93524790 hindawi-96853080 hindawi-96940275 hindawi-97031861 hindawi-97496815
    hindawi-94061468 hindawi-61379142 hindawi-19618179 hindawi-42928303 hindawi-64285973 hindawi-62581958
    hindawi-80383953 hindawi-68407095 hindawi-85258647 hindawi-40604174 hindawi-91827302 hindawi-46050302
    hindawi-39714175 hindawi-26397073 hindawi-51305974 hindawi-63950852 hindawi-83964838 hindawi-15852635
    hindawi-84793046 hindawi-53097092 hindawi-80804060 hindawi-14959242 hindawi-85938393 hindawi-30603192
    hindawi-47374173 hindawi-48595813 hindawi-52806305 hindawi-57097372 hindawi-31741860 hindawi-25394939
    hindawi-85927947 hindawi-85853519 hindawi-79526926 hindawi-24029742 hindawi-49603746 hindawi-39150590
    """.split()
)


def hindawi_creative(row: dict) -> str | None:
    """Row filter of ``ar_hindawi_native``: a chapter of a book in ``HINDAWI_CREATIVE_BOOKS`` without a
    translator credit (prefaces and dedications are not the author's fiction)."""
    if "translator" in str(row.get("attribution") or "").lower():
        return "translated"
    if str(row.get("book_id") or "") not in HINDAWI_CREATIVE_BOOKS:
        return "book_not_allowed"
    if str(row.get("section_type") or "chapter") != "chapter":
        return "not_chapter"
    if str(row.get("book_id") or "") in HINDAWI_ADAPTED_BOOKS:
        return "adaptation"
    if _ADAPTATION.search(str(row.get("text_raw") or "")[:3000]):
        return "adaptation"
    return None


#: books with retold foreign works (blind review 2026-12-11): al-Manfaluti's النظرات (his summaries of Hugo
#: and Tolstoy), Nicola Haddad's novels set abroad (هوكر المحتال الأمريكي, فاتنة الإمبراطور)
HINDAWI_ADAPTED_BOOKS = frozenset({"hindawi-94061468", "hindawi-59290207", "hindawi-85252495"})
#: a chapter that says it retells a foreign work or names a foreign author it follows
_ADAPTATION = re.compile(
    r"\(?بتصرف\)?|ملخص (?:قصيد[ةه]|رواي[ةه]|قص[ةه])|تعريب"
    r"|عن ال(?:فرنسي[ةه]|[إا]نجليزي[ةه]|[إا]نكليزي[ةه]|روسي[ةه])"
    r"|تولستوي|هوجو|هيجو|هوغو|شكسبير|موباسان|دوماس|ديكنز|تشيخوف|بلزاك|لامرتين|شاتوبريان|فولتير|غوته|جوته"
    r"|برنارد شو|موليير|بايرون|دانتي|سرفانتس"
)


def hindawi_nonfiction(genre: str):
    """Row filter of ``ar_hindawi_essay`` / ``ar_hindawi_academic``: a chapter of a native non-fiction book
    (``pool/hindawi_nonfiction.py``), no translator credit, no translation or adaptation marker."""
    from humanizer_eval.pool.hindawi_nonfiction import HINDAWI_ACADEMIC_BOOKS, HINDAWI_ESSAY_BOOKS

    books = HINDAWI_ESSAY_BOOKS if genre == "essay" else HINDAWI_ACADEMIC_BOOKS

    def f(row: dict) -> str | None:
        if "translator" in str(row.get("attribution") or "").lower():
            return "translated"
        if str(row.get("book_id") or "") not in books:
            return "book_not_allowed"
        if str(row.get("section_type") or "chapter") != "chapter":
            return "not_chapter"
        raw = str(row.get("text_raw") or "")
        if translation_marker(raw) or _ADAPTATION.search(raw[:5000]):
            return "adaptation"
        return None

    return f


def clean_hindawi_creative(text: str) -> str:
    """Hindawi fiction: harakat and footnote marks go (``clean_hindawi``), and so does verse quoted in the
    prose (``drop_verse_lines``) and a section heading on the first line (``صاحب الكلب الأسود``)."""
    lines = drop_verse_lines(clean_hindawi(text)).split("\n")
    while lines and (not lines[0].strip() or (len(lines[0].split()) <= 8 and not _LINE_END.search(lines[0]))):
        lines.pop(0)
    return "\n".join(lines)


# --------------------------------------------------------------------------- verse and prose fiction
_VERSE_MARK = re.compile(r"•••|\*\s?\*\s?\*|ـ\s*$|^\s*ـ|\s{3,}\S")
_LINE_END = re.compile(r"[.!?؟…:»\"”)،,؛]\s*$")


def _verse_line(line: str) -> bool:
    s = line.strip()
    return bool(s) and (bool(_VERSE_MARK.search(line)) or (len(s.split()) <= 9 and not _LINE_END.search(s)))


def drop_verse_lines(text: str) -> str:
    """Drop verse inside prose: runs of >= 2 consecutive short lines without sentence punctuation (or with
    hemistich marks: a split word ``الفيـ / ـنان``, ``•••``, wide gaps), so a novel chapter that quotes a poem
    keeps only its prose."""
    lines = (text or "").split("\n")
    flags = [_verse_line(ln) for ln in lines]
    out = []
    for i, ln in enumerate(lines):
        run = flags[i] and ((i > 0 and flags[i - 1]) or (i + 1 < len(flags) and flags[i + 1]))
        if not run:
            out.append(ln)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def verse_like(text: str) -> bool:
    """A poem (or a list of short lines): >= 6 non-empty lines, more than half of them short (<= 9 words)
    lines without sentence punctuation."""
    lines = [ln for ln in (text or "").split("\n") if ln.strip()]
    return len(lines) >= 6 and sum(_verse_line(ln) for ln in lines) > 0.5 * len(lines)


def _lex(words_: str) -> frozenset[str]:
    return frozenset(fold(w, "ar") for w in words_.split())


#: past-tense narration and speech verbs (3rd and 1st person, with و/ف): the backbone of a story
_PROSE_NARRATIVE = _lex(
    """
    قال قالت رد ردت أجاب أجابت سأل سألت نظر نظرت ابتسم ابتسمت ضحك ضحكت صرخ صرخت همس همست وقف وقفت جلس جلست
    مشى مشت عاد عادت دخل دخلت خرج خرجت فتح فتحت أغلق أغلقت رفع رفعت أمسك أمسكت التفت التفتت أحس أحست تذكر
    تذكرت رأى رأت سمع سمعت ركض ركضت صمت صمتت بكى بكت تنهد تنهدت حدق حدقت اقترب اقتربت نهض نهضت انتظر انتظرت
    هز هزت أخرج أخرجت وضع وضعت سار سارت توقف توقفت غادر غادرت استيقظ استيقظت نام نامت لمح لمحت أطرق أطرقت
    قلت رأيت سمعت كنت عدت وجدت أخذت أحسست مشيت ركضت نمت تمتم تمتمت ارتجف ارتجفت
    فقال فقالت وقال وقالت فرد فردت ونظر ونظرت فابتسم فابتسمت وابتسم وابتسمت فضحك وضحك وضحكت فصرخ وصرخ فنظر
    فنظرت وجلس وجلست ووقف ووقفت وعاد وعادت ودخل ودخلت وخرج وخرجت ففتح وفتح وفتحت وأمسك وأمسكت والتفت والتفتت
    فتذكر وتذكر وتذكرت فقلت وقلت ورأيت فرأيت وسمعت وكنت فكنت وعدت فعدت ووجدت فوجدت فأجاب وأجاب وأجابت
    فسأل وسأل وسألت وهمس وهمست وتنهد وتنهدت ومشى ومشت وركض وركضت وصمت وبكى وبكت فبكى فبكت يقول تقول
    """
)
#: bodies, rooms and times of day: the scene of a story
_SCENE = _lex(
    """
    عينيه عيناه عينيها عيناها وجهه وجهها يده يدها يديه يديها رأسه رأسها صوته صوتها شفتيه شفتيها الباب النافذة
    الغرفة الشارع المساء الليل الصباح ابتسامة دموع دموعها دموعه قلبه قلبها أمه أمها أبوه أبيه أبيها زوجته
    زوجها جسده جسدها نظراته نظراتها خطواته خطواتها شعرها كتفه كتفيه السرير المقهى البيت عيني يدي قلبي
    """
)
#: writing *about* literature (criticism, book news, interviews with writers)
_CRITICISM = _lex(
    """
    الرواية الروائي الروائية روايته روايتها القصة القصص القصصية القاص القاصة السرد السردي السردية النص
    النصوص نصوص الكاتب الكاتبة الشاعر الشاعرة القصيدة قصيدة الديوان ديوان المجموعة القارئ المتلقي الأدبي
    الأدبية الأدب النقد الناقد النقدي النقدية الشخصيات الإبداع الإبداعي الإبداعية المؤلف الجمالية الدلالة
    الدلالية الشعرية الشعر الفني الفنية المسرحية العمل إصدار صدر الطبعة الكتاب كتاب الأبيات البيتين البيت
    القافية الروي شعره قصيدته اللغة اللغوية الكلمة كلمة الكلمتين المعنى النحو النحوي البلاغة
    """
)
#: public affairs, religion and numbers: op-eds, news, sermons
_PUBLIC = _lex(
    """
    الحكومة الدولة وزير الوزير وزارة رئيس الرئيس الحزب الانتخابات السياسية السياسي الاقتصادية الاقتصاد
    المجلس الاحتلال مليون مليار بالمئة المائة الدولي الدولية الأمم المتحدة الشعب الوطني الوطنية القضية النظام
    الثورة المواطنين المنطقة التنمية المجتمع الإسلام المسلمين الله المقاومة القانون الشعبي حقوق الصراع
    العدوان المنظمات منظمات القيادة السياسة
    """
)
_DIALOGUE_LINE = re.compile(r"^\s*(?:[-–—]|«|\"|“)", re.M)
NARRATIVE_MIN_SCORE = 1.5


def narrative_score(text: str) -> float:
    """How much a page reads like a story (calibrated by hand on 60 rows of the ``creative_slug`` bucket,
    ``NARRATIVE_MIN_SCORE`` = 1.5: 13 of 13 above it were stories or literary prose once the SEO compilations
    are removed by ``creative_reject``; recall about half): per 100 words, narration/speech verbs + 0.7 x
    scene words + 4 x the share of dialogue lines, minus 0.8 x criticism words (reviews and studies *of*
    stories), 0.6 x public-affairs/religion words and 0.5 x numbers."""
    toks = words(text, "ar")
    n = max(len(toks), 1)
    lines = [ln for ln in text.split("\n") if ln.strip()]
    per100 = 100.0 / n
    narr = sum(t in _PROSE_NARRATIVE for t in toks) * per100
    scene = sum(t in _SCENE for t in toks) * per100
    crit = sum(t in _CRITICISM for t in toks) * per100
    public = sum(t in _PUBLIC for t in toks) * per100
    digits = len(re.findall(r"\d+", text)) * per100
    # a dash line of a story is a short exchange; a long dash line is a bullet of an argument
    dialogue = sum(1 for ln in lines if _DIALOGUE_LINE.match(ln) and len(ln.split()) <= 30) / max(
        len(lines), 1
    )
    return narr + 0.7 * scene + 4.0 * dialogue - 0.8 * crit - 0.6 * public - 0.5 * digits


# --------------------------------------------------------------------------- SEO pages (content farms)
#: a line that talks about the page itself (``نقدم لكم من خلال موقع ...``, ``في السطور التالية``,
#: ``محتويات``, ``عناصر الموضوع``, ``موضوع تعبير عن ...``): never prose of the text
_SEO_LINE = re.compile(
    r"(?<![ء-ي])(?:نقدم (?:لكم|لكن|لك|إليكم|اليكم)|[إا]ليكم|من خلال موقع|عبر موقع|موقعنا"
    r"|موقع [\w.]*\.(?:com|net|org)"
    r"|تابعونا|السطور (?:التالية|القادمة)|الفقرات التالية|هذا المقال|مقالنا|مقال اليوم|نستعرض معكم"
    r"|نتعرف معكم|سنتعرف|سوف نتعرف|يسعدنا|عزيزي القارئ|[أا]عزائي (?:القراء|الزوار)|قراءنا|متابعينا"
    r"|^\s*محتويات|جدول المحتويات"
    r"|عناصر (?:الموضوع|البحث|المقال|التعبير)|مقدمة (?:موضوع|تعبير|بحث)|خاتمة (?:موضوع|تعبير|بحث)"
    r"|موضوع (?:ال)?تعبير|تعبير (?:قصير |جديد )?عن|بحث عن|مقال[ةه]? عن|[إا]نشاء عن|بالعناصر|شاهد [أا]يض"
    r"|[اإ]قر[أا] [أا]يض|(?:من|موقع) موسوعة|ويكيبيديا|كما يمكنكم|[اإ]ضغط (?:هنا|على)"
    r"|ال[إا]جاب[ةه] (?:هي|الصحيح[ةه])|الفيديو التالي|بمشاهد[ةه] الفيديو|سنكتب لكم|نكتب لكم"
    r"|نرحب بكم|شبك[ةه] [ء-ي]+ نيوز|للصف (?:ال|[أا]ول|ثان)|مقالتي عن|في مقدم[ةه] عن|[اإ]قر[أا] [أا]كثر"
    r"|نعرض لكم|في موسوع[ةه]|^\s*تعرف(?:ي)? على|في [أا]راجيك|هل لديك [أا]ي سؤال"
    r"|اترك(?:وا)? تعليق|شاركونا|لقراء[ةه] المزيد)",
    re.IGNORECASE,
)


def drop_seo_lines(text: str) -> str:
    return "\n".join(ln for ln in (text or "").split("\n") if not _SEO_LINE.search(ln))


#: article spinners: ``ألتطبيق``, ``ذلِك``, ``هَذه``, ``كَُل`` -- the text was rewritten by a program
_SPUN_ALEF = re.compile(r"(?<![ء-ي])أل[ء-ي]{2,}")
_PLAIN_AL = re.compile(r"(?<![ء-ي])ال[ء-ي]{2,}")
_SPUN_FUNC = re.compile(
    r"(?<![ء-ي])(?:مِن|مَن|عَن|عَلي|عَلَى|عَلى|هَذا|هَذه"
    r"|هَذِه|ذلِك|ذَلِك|كَُل|كُل|فِى|فِي|لَها|لَه|مَع)(?![ء-ي])"
)


def spun_text(text: str) -> bool:
    """A content-farm text passed through an article spinner (``ألهندسه``، ``ذلِك``، ``هَذه``): the article
    becomes ``أل`` on >= 15% of the ``ال`` words, or function words carry random harakat (>= 4)."""
    spun = len(_SPUN_ALEF.findall(text))
    plain = len(_PLAIN_AL.findall(text))
    return (spun >= 5 and spun > 0.15 * (spun + plain)) or len(_SPUN_FUNC.findall(text)) >= 4


_COLON_HEADING = re.compile(
    r"^[^.!?؟\n]{1,60}[:：]\s*$"
    # a heading closed by a spaced period (``أهمية نهر النيل .``), a table of contents glued to numbers
    # (``المحتوى1 المقدمة2 ...``), a date stamp (``26082013 مفهوم الأخلاق``)
    r"|^(?:\S+\s){0,7}\S+ \.\s*$|^\s*المحتو[ىي]\s?\d|^\s*\d{8}\s"
)
#: an opening that continues a removed sentence (``فإن ...``, ``لذلك ...``): the paragraph is a fragment
_DANGLING_START = re.compile(
    r"^\s*(?:(?:ف[إأا]ن|لذلك|لذا|ولذلك|ولهذا|كما|حيث|وهذا|وهو|وهي|و[إأا]ن|ومما|وقد|ولقد|و|ف|[أا]ن|ف[إا]ذا|فهو|فهي"
    r"|ولكن|لكن|فقد|كذلك|و[إا]ذا|و?[أا]يضا|و?[أا]يضاً|[أا]ما|[إا]لى [أا]ن|وقال|وقالت|وقد"
    r"|فلا|فغني)(?![ء-ي])"
    # و/ف + a present-tense verb (``ويساعد``، ``وتمر``): the sentence began in a removed line
    r"|[وف](?:ال|لل|[أا]برز|هذ|من |في |يعد|تعد|يعتبر|تعتبر|يجب|كان|[يتن][ء-ي]{3,}(?![ء-ي]))"
    # و + preposition/particle/derived verb (``وبالإضافة``، ``ولابد``، ``وعليه``، ``وانقسم``، ``وعزيزي``)
    r"|و(?:ب|ل|علي|[إا]ن[ء-ي]{2,}|است|عزيز)|فعزيز|خاص[ةه]ً? و[أا]ن)"
)
#: definition lines whose headings were removed (``وهو يقوم على ...`` x 3): the text is a broken list
_ORPHAN_LINE = re.compile(r"^\s*و?(?:هو|هي|هم|هما)\s")


_AR_LETTER = "ء-غف-ي"  # Arabic letters without tatweel
#: words glued without a space: teh marbuta inside a token (``الآلةالإعلامية``), a preposition glued to an
#: article (``فيالادعاء``, ``منالأرض``); and the unrepairable ``العربيالإسرائيلي`` kind
_GLUED_TEH = re.compile(rf"ة(?=[{_AR_LETTER}])")
_GLUED_PREP = re.compile(rf"(?<![{_AR_LETTER}])(في|على|من|عن|[إا]لى)(?=ال[{_AR_LETTER}]{{3,}})")
_GLUED_AL = re.compile(rf"ال[{_AR_LETTER}]{{3,}}يال[{_AR_LETTER}]{{3,}}")
GLUED_MAX = 3


def glued_words(text: str) -> int:
    """Places where two words are glued without a space (``_GLUED_TEH``, ``_GLUED_PREP``, ``_GLUED_AL``)."""
    return sum(len(p.findall(text)) for p in (_GLUED_TEH, _GLUED_PREP, _GLUED_AL))


def fix_glued_ar(text: str) -> str:
    """Put back the space of the safely repairable glued words (teh marbuta inside a token, preposition +
    article)."""
    return _GLUED_PREP.sub(r"\1 ", _GLUED_TEH.sub("ة ", text or ""))


#: section labels of school essays at a paragraph start (``الموضوع :``، ``المقدمة:``)
_ESSAY_LABEL = re.compile(r"^\s*(?:الموضوع|المقدم[ةه]|العرض|الخاتم[ةه])\s*[:：]\s*")
#: a closing poem line or quotation signed with a name (``... – أبو العتاهية``)
_SIGNED_TAIL = re.compile(rf"[-–—]\s*[{_AR_LETTER}]+(?:\s[{_AR_LETTER}]+){{0,3}}\s*[.»\"”]?\s*$")


def clean_seo_ar(text: str) -> str:
    """Content-farm pages (school essays, informational SEO articles): self-referring lines and short
    headings ending in a colon go (``drop_seo_lines``), then the mawdoo3 cleaning (citation marks, table of
    contents, list items, headings, list intros); a first paragraph that continues a removed sentence goes
    too, and so do closing signed poem lines (``... – أبو العتاهية``). Glued words are repaired."""
    t = "\n".join(ln for ln in drop_seo_lines(fix_glued_ar(text)).split("\n") if not _COLON_HEADING.match(ln))
    if sum(1 for ln in t.split("\n") if _ORPHAN_LINE.match(ln)) >= 3:
        return ""
    paras = [p for p in clean_mawdoo3(t).split("\n") if p.strip()]
    while paras and (_DANGLING_START.match(paras[0]) or _HEADING_TAIL.match(paras[0])):
        paras.pop(0)
    while paras and _SIGNED_TAIL.search(paras[-1]):
        if len(paras[-1].split()) <= 25:
            paras.pop()
            continue
        # a long paragraph that closes with a signed poem line: keep it up to its last full sentence
        ends = [m.end() for m in re.finditer(r"[.!?؟]", paras[-1][:-30])]
        paras[-1] = paras[-1][: ends[-1]] if ends else ""
        if not paras[-1]:
            paras.pop()
        break
    paras = [_ESSAY_LABEL.sub("", p) for p in paras]
    return "\n".join(p for p in paras if p.strip())


# --------------------------------------------------------------------------- crawl page rules
_MAG_LISTING_PATH = re.compile(
    r"/(?:tags?|category|categories|author|authors|writers?|page|search|archives?/?$)(?:/|$|\?)"
    r"|[?&](?:paged?=\d|s=|q=|searchText=|tag=)|page=auteur|debut_|/feed/?$|showpost|showthread|/vb/|/forum"
    r"|montada|/t\d+-",
    re.IGNORECASE,
)
#: foreign media retold in Arabic (``بحسب صحيفة نيويورك تايمز``): magazines translate whole pieces
_FOREIGN_OUTLET = re.compile(
    r"(?:نيويورك تايمز|واشنطن بوست|وول ستريت جورنال|غارديان|جارديان|الإيكونوميست|الايكونوميست"
    r"|فورين بوليسي|فورين أفيرز|فوربس|كوارتز|هافينغتون|هافنغتون|بيزنس إنسايدر|بزنس إنسايدر|ذا أتلانتيك"
    r"|ذي أتلانتيك|ذا أتلانتك"
    r"|نيويوركر|تايم الأمريكية|ناشيونال جيوغرافيك|سايكولوجي توداي|ساينتفك أمريكان|ديلي ميل|ديلي تلغراف"
    r"|التلغراف|الإندبندنت|الاندبندنت|لوموند|لو موند|دير شبيغل|بي بي سي|سي إن إن|بلومبرغ|بلومبيرغ|رويترز)"
)


def foreign_source(text: str) -> bool:
    """A magazine piece built on a foreign outlet (two mentions of a foreign newspaper/magazine/agency, or
    a retelling as caught by ``translation_marker``): very likely translated or paraphrased."""
    return len(_FOREIGN_OUTLET.findall(text[:6000])) >= 2


def url_path(url: str) -> str:
    from humanizer_eval.pool.fineweb_ar import decode_url, url_host

    u = decode_url(url)
    h = url_host(u)
    return u.split(h, 1)[-1] if h and h in u else u


#: story/khawater SEO farms (compilations, copied folk and religious tales, translated true crime), quote
#: sites, religious sites, video/coupon/app pages, Q&A sites
CREATIVE_BLOCK_HOSTS: tuple[str, ...] = (
    "qesass.com",
    "qisassy.com",
    "qisasse.com",
    "storiesrealistic.com",
    "i7lm.com",
    "muhtwa.com",
    "hanen7.com",
    "ml7z.com",
    "almalomat.com",
    "mosoah.com",
    "mawdoo3.com",
    "almawdo3.com",
    "arabic-quotes.com",
    "aboutislam.net",
    "islamway.net",
    "masrawy.com",
    "akwam.co",
    "mbc.net",
    "apkpure.com",
    "khamsat.com",
    "hsoub.com",
    "fashion1coupon.com",
    "amrkhaled.net",
    "aqidati.net.eg",
    "palscholars.com",
    "akhbarak.net",
    "almalnews.com",
    "raya.com",
    "alanba.com.kw",
    "kitabat.com",
    "sotaliraq.com",
    "madamasr.com",
    "timesofisrael.com",
    "awraqarabia.net",
    "aklaam.net",
)
#: a page labelled a story by its URL (``قصة-قصيرة``، ``أقصوصة``، sayidaty ``خواطري``): the narrative
#: threshold is lower than for an unlabelled page of a literary magazine
_STORY_SLUG = re.compile(r"قص[ةه][-_ ]قصير|قصص[-_ ]قصير|[أا]قصوص|/خواطري/")
NARRATIVE_MIN_SCORE_UNLABELLED = 2.0
_CREATIVE_SEO = re.compile(
    r"خواطر|عبارات|منشورات|كلمات جميلة|[أا]جمل (?:ما قيل|الخواطر|العبارات)|بوستات|حالات واتس"
    r"|(?:القص[ةه]|الخاطر[ةه]) كالتالي|[إا]بداعات القراء|صحاف[ةه] المواطن"
)
#: sentence punctuation per 100 words below which a page is a poem whose line breaks the crawl lost (lines
#: glued: ``أخيفَإِذا``، ``العلكةفي``، ``قلبهاومع``); stories of the bucket have >= 4.8, the glued poem 0.9
MIN_PUNCT_PER100 = 2.5
_PUNCT = re.compile(r"[.،,!?؟…:؛]")


def unpunctuated(text: str) -> bool:
    return len(_PUNCT.findall(text)) * 100.0 < MIN_PUNCT_PER100 * max(len(text.split()), 1)


#: harakat per Arabic letter above which a page is voweled verse (classical poems in the crawl lose their
#: line breaks: ``مِنَ الْعِنَبِسُلَافَةٌ``) -- stories carry a few harakat at most
VOWELED_MAX_SHARE = 0.12


def creative_reject(url: str, text: str) -> str | None:
    """``ar_fw_creative`` pages: listing/forum pages and blocked hosts go; SEO compilations of khawater
    (self-referring lines, or ``خواطر``/``عبارات``/``منشورات`` used >= 2 times in the opening), poems, and
    pages that do not read like a story (``narrative_score``)."""
    if host_in(url, CREATIVE_BLOCK_HOSTS):
        return "host_blocked"
    if _MAG_LISTING_PATH.search(url_path(url)):
        return "listing_page"
    head = text[:3000]
    seo = len(_CREATIVE_SEO.findall(head))
    if sum(1 for ln in head.split("\n")[:6] if _SEO_LINE.search(ln)) or seo >= 2 or "كالتالي" in head[:600]:
        return "seo_page"
    body = clean_creative(text)[:3000]
    letters = len(re.findall(r"[ء-ي]", body))
    if (
        verse_like(body)
        or unpunctuated(body)
        or len(AR_DIACRITICS.findall(body)) > VOWELED_MAX_SHARE * max(letters, 1)
    ):
        return "verse"
    labelled = bool(_STORY_SLUG.search(url_path(url)))
    if narrative_score(body) < (NARRATIVE_MIN_SCORE if labelled else NARRATIVE_MIN_SCORE_UNLABELLED):
        return "not_narrative"
    return None


# --------------------------------------------------------------------------- stories of the content prescan
#: hosts of the ``narrative_text`` content bucket whose stories are not native Arabic prose by an individual:
#: translated web novels / manga / fan fiction, Hindawi copies (the book source has them), religious sites
#: (scripture, tafsir, saints' lives), machine-translated multilingual sites, porn
STORY_BLOCK_HOSTS: tuple[str, ...] = (
    "novel4up.com",
    "hizomanga.com",
    "queensmanga.com",
    "xperimentalhamid.com",
    "novelsisland.com",
    "novelzat.com",
    "rankone.live",
    "bluefanfic.wordpress.com",
    "wattpad.com",
    "nabeelstories.com",
    "3rbseyes.com",
    "kolnovel.com",
    "rewayatcafe.com",
    "hindawi.org",
    "furqan.co",
    "islamweb.net",
    "st-takla.org",
    "kalimatalhayat.com",
    "alnoor.se",
    "orthodoxonline.org",
    "greattafsirs.com",
    "qurano.com",
    "aleteia.org",
    "holytrinityfamily.org",
    "al-eman.com",
    "baqiatollah.net",
    "islam-db.com",
    "linga.org",
    "lifechangingtruth.org",
    "mormonwomen.com",
    "copticwave.org",
    "egboshra.blogspot.com",
    "islamstory.com",
    "boulosfeghali.org",
    "alukah.net",
    "lahaonline.com",
    "balagh.com",
    "momahidat.org",
    "muslimuzbekistan.net",
    "innerself.com",
    "aflamporn.info",
    "timesofisrael.com",
    "netienews.com",
    "elmawkefalarabi.com",
    "motorsport.com",
    "e3arabi.com",
    "korraseh.com",
    "panet.co.il",
)
#: story sites and literary magazines of the ``narrative_text`` bucket whose passing pages were native
#: fiction when read (2026-12-11, 3 rows per host); the other ~8 k hosts of the bucket are news, features,
#: religious sites and translated fiction, where no content rule reached 90%. Left out after the first
#: fresh read: alantologia (translations of Kafka & co.), sayidaty (news nodes), allwaaelaraby (serial
#: chapters with title chrome), thaqafat (columns)
STORY_HOSTS: tuple[str, ...] = (
    "kabbos.com",
    "lonlywriter.com",
    "oudnad.net",
    "arabicstory.net",
    "syrianstory.com",
    "haybinyakzhan.blogspot.com",
    "haybinyakzhan.blogspot.co.il",
    "aljadeedmagazine.com",
    "thakafamag.com",
    "nizwa.com",
    "alketaba.com",
    "reel-story.com",
    "jarretdahab.com",
    "kitabat.info",
    "o2publishing.com",
    "rqiim.com",
    "nihadsirees.com",
    "alkalimah.net",
    "kalamkutib.com",
    "al-adab.com",
    "nashiri.net",
    "almothaqaf.com",
    "maaber.org",
    "sard.network",
    "qassira.com",
    "7roof.com",
    "kikahmagazine.com",
    "diwanalarab.com",
    "qalamrsas.com",
    "berberpaper.net",
    "muhammadadel.com",
)
#: a foreign character introduced with an honorific (``السيدة رينتشي``، ``مسز بيكر``، ``الخواجة آندرز``): the
#: story is set abroad and very likely translated
_FOREIGN_HONORIFIC = re.compile(
    r"(?<![ء-ي])(?:مسز|مستر|مسيو|مدام|مادام|الخواجة|السيد|السيدة|الآنسة) ([ء-ي]+)"
)


#: western given names and places: a story peopled and set abroad is very likely a translation (``أندريه``،
#: ``لوسي``، ``كاميلا``، ``لوس أنجليس``، ``السين``)
_FOREIGN_NAMES = _lex(
    """
    أندريه اندريه لوسي كاميلا جورج بيتر مايكل ديفيد جيمس روبرت وليام توماس إليزابيث إيميلي هنري تشارلز
    ريتشارد إدوارد فرانك جاكلين بيير فرانسوا ميشيل نيكول كاترين هيلين إيفان ديمتري نيكولاي بوريس ناتاشا
    أولغا هانز فريدريش هاري ستيف ليزا لندن نيويورك هوليوود أنجليس أنجلوس شيكاغو بوسطن تكساس كاليفورنيا
    مانهاتن السين موسكو برلين فيينا بروكلين ميامي اسكتلندا
    """
)


def foreign_names(text: str) -> int:
    """Distinct western given names / places of ``_FOREIGN_NAMES`` in a text."""
    return len(set(words(text, "ar")) & _FOREIGN_NAMES)


def foreign_characters(text: str) -> int:
    from humanizer_eval.pool.cluster import AR_GIVEN_KEYS, term_key

    return sum(1 for m in _FOREIGN_HONORIFIC.finditer(text) if term_key(m.group(1)) not in AR_GIVEN_KEYS)


_STORY_BAD_PATH = re.compile(r"/(?:novel|novels|manga|chapter|fanfic|tafsir|bible|quran)s?/", re.IGNORECASE)
#: a web-novel chapter header or a translator credit near the top
_CHAPTER_HEAD = re.compile(r"(?:^|\n)\s*(?:الفصل|الحلقة|الجزء)\s+[0-9٠-٩]+|ترجم[ةه]\s*:|المترجم")
#: reporting: verbs of speech attributed to officials and sources, outlets, institutions
_STORY_REPORTING = _lex(
    """
    أضاف وأضاف أكد وأكد أوضح وأوضح أشار وأشار صرح وصرح ذكرت وذكرت ذكر أفاد وأفاد أعلن وأعلن كشف وكشف تابع
    وكالة الوكالة صحيفة الصحيفة مصادر المصادر المتحدث الناطق مسؤول المسؤول مسؤولون الوزير وزير الوزارة الرئيس
    الحكومة الشرطة المحكمة البرلمان المجلس تقرير التقرير بيان البيان مؤتمر المؤتمر شركة الشركة منظمة المنظمة
    أمس عيان السكان السلطات
    """
)
_SACRED = re.compile(
    r"عليه السلام|رضي الله|صل[ىي] الله|النبي|الرسول|الرب |يسوع|المسيح|الإنجيل|الانجيل|القديس"
    r"|الصحاب[ةه]|سبحانه|قال تعالى|التابعين|للهجر[ةه]|الفقه|الفقهاء|الصلا[ةه] الواجب[ةه]|علماء المذاهب"
)
STORY_MIN_SCORE = 3.0
STORY_MAX_REPORTING = 0.8  # per 100 words
STORY_MAX_DIGITS = 1.0  # per 100 words


def stories_reject(url: str, text: str) -> str | None:
    """``ar_fw_stories`` (content bucket ``narrative_text``: pages that read like narration on any host):
    native Arabic stories and literary prose only. On top of ``creative_reject``: translated-fiction,
    religious, Hindawi and news hosts blocked; localized (``/ar/``) pages and novel/manga paths, chapter
    headers and translator credits rejected; a stricter narrative score (>= 2.5); no reporting (speech
    verbs of officials, outlets, institutions: < 0.8 per 100 words), few numbers (< 1 per 100 words), no
    Latin words, no sacred-history vocabulary (>= 2 of ``عليه السلام``، ``النبي``، ``يسوع`` ...)."""
    from humanizer_eval.pool.fineweb_ar import decode_url, url_host

    if host_in(url, STORY_BLOCK_HOSTS):
        return "host_blocked"
    path = url_path(url)
    if (
        _LOCALIZED.search(path)
        or _STORY_BAD_PATH.search(path)
        or not _ARAB_HOST_OK(url_host(decode_url(url)))
    ):
        return "translated_site"
    if why := creative_reject(url, text):
        return why
    body = clean_creative(text)[:3000]
    # literary magazines publish translations with the credit anywhere on the page (``ترجمة``، ``مترجم``)
    if _CHAPTER_HEAD.search(text[:1500]) or re.search(r"ترجم|مترجم", text) or foreign_source(text):
        return "translated"
    if re.search(r"[اإ]قر[أا] الجزء|الجزء (?:الأول|السابق) (?:هنا|من)", text[:2000]):
        return "serial_chrome"
    toks = words(body, "ar")
    n = max(len(toks), 1)
    if narrative_score(body) < STORY_MIN_SCORE:
        return "not_narrative"
    if sum(t in _STORY_REPORTING for t in toks) * 100.0 / n >= STORY_MAX_REPORTING:
        return "reporting"
    if len(re.findall(r"\d+", body)) * 100.0 / n >= STORY_MAX_DIGITS:
        return "numbers"
    from humanizer_eval.pool.clean import latin_words

    if latin_words(body) >= 2:
        return "latin"
    if len(_SACRED.findall(body)) >= 2:
        return "religious"
    if foreign_characters(body) >= 2 or foreign_names(body) >= 2:
        return "foreign_characters"
    # the Hindawi editions set asides between em dashes (``— أيتها المواطنة —``); reposts of their (often
    # translated) novels carry them, native web fiction does not
    if body.count("—") >= 3:
        return "hindawi_style"
    return None


def _ARAB_HOST_OK(host: str) -> bool:
    """Hosts of multilingual sites whose Arabic section is a localization (``ar.``/``arabic.`` subdomains of
    non-Arab sites) are no story sources."""
    return not re.match(r"^(?:ar|arabic|arab)\.", host) or host.endswith((".com.eg", ".ma", ".sa", ".ae"))


#: the first lines of a story page: a genre label, ``بقلم``, the title, the author's name
_GENRE_LABEL = re.compile(
    r"^[\s(\[«\"-]*(?:قص[ةه](?: قصير[ةه](?: جدا)?)?|[أا]قصوص[ةه]|خاطر[ةه]|خواطر|نص(?: [أا]دبي)?"
    r"|نصوص [أا]دبي[ةه]|[إا]بداعات|بقلم|تأليف|كتب[تـ]?ه?)\b"
)


def clean_creative(text: str) -> str:
    """Story and literary-magazine pages: leading short lines (<= 10 words: title -- often a question --,
    genre label ``قصة قصيرة``, ``بقلم``, the author's name, credits like ``Illustrated by me.``) and verse go,
    then hard-wrapped lines are unwrapped."""
    lines = (text or "").split("\n")
    while lines and (
        not lines[0].strip()
        or len(lines[0].split()) <= 10
        or (len(lines[0].split()) <= 12 and not re.search(r"[.!?؟…]\s*$", lines[0].strip()))
        or _GENRE_LABEL.match(lines[0])
        or latin_share_line(lines[0])
    ):
        lines.pop(0)
    t = "\n".join(ln for ln in lines if not _GENRE_LABEL.match(ln) or len(ln.split()) > 12)
    return unwrap_ar(drop_verse_lines(t))


def latin_share_line(line: str) -> bool:
    letters = [c for c in line if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) > 0.5 * len(letters)


# --------------------------------------------------------------------------- literary-magazine essays
#: the literary magazine of the ``creative_slug`` bucket whose non-fiction is the cultural essay (criticism,
#: language, memoir, reflections): Diwan al-Arab. Not Aqlam (aql.aklaam.net): read 2026-12-10, it reposts
#: newspaper articles (Asharq al-Awsat translations of US tech columns, health pages with bylines)
LITERARY_ESSAY_HOSTS: tuple[str, ...] = ("diwanalarab.com",)
#: a news item (event report, book launch, contest results): ``أعلن``/``نظم``/``صدر`` near the start
_NEWS_LEAD = re.compile(
    r"(?<![ء-ي])(?:[أا]علن(?:ت)?|نظم(?:ت)?|[أا]قيم(?:ت)?|[أا]قام(?:ت)?|يقام|تقام|صدر(?:ت)? (?:حديثا|مؤخرا)"
    r"|انطلقت|اختتمت"
    r"|افتتح(?:ت)?|[أا]كد(?:ت)?|صرح|كشف(?:ت)?|شارك(?:ت)?|يشارك|للمشارك[ةه]|تنظم|ينظم|يقيم|تقيم|بمشارك[ةه]"
    r"|برعاي[ةه]|بحضور|ترأس|يترأس|المؤتمر|الندو[ةه]|الملتقى|المهرجان|الدور[ةه]|الحفل|حفل|احتفال|[أا]مسي[ةه]"
    r"|جائز[ةه]|الفائز|الفائزين|المسابق[ةه]|معرض(?:ا)?|المعرض|تقرير|صدر لها|صدر له|ال[إا]حصاء)(?![ء-ي])"
)
LITERARY_ESSAY_MAX_PUBLIC = 2.5
#: ``عمان- الأردن:``، ``القاهرة - الراية - نبيل مدكور:``، ``الرياض ـ د. ...``: a news dateline
_NEWS_DATELINE = re.compile(r"^[ء-ي]{2,15}(?: [ء-ي]{2,15})?\s?[-–ـ:]\s?(?:[ء-ي.]+ ){0,4}?[ء-ي.]*\s?[-–ـ:]")
#: an event date: ``مساء يوم الثلاثاء``, ``يوم الخميس 08.07.2021``
_NEWS_DAY = re.compile(
    r"(?:يوم|مساء|صباح) (?:ال)?(?:سبت|[أا]حد|اثنين|[إا]ثنين|ثلاثاء|[أا]ربعاء|خميس|جمع[ةه])(?![ء-ي])"
)


def literary_essay_reject(url: str, text: str) -> str | None:
    """``ar_fw_literary_essay``: Diwan al-Arab / Aqlam pages that are essays -- not a story (those go to
    creative), not verse, not a news item or event report (>= 2 news-lead words in the first 600
    characters), not a political column (public-affairs words <= 2.5 per 100: op-eds are already 19 k of the
    essay genre), not built on foreign sources."""
    if _MAG_LISTING_PATH.search(url_path(url)):
        return "listing_page"
    body = clean_creative(text)[:3000]
    letters = len(re.findall(r"[ء-ي]", body))
    if (
        verse_like(body)
        or unpunctuated(body)
        or len(AR_DIACRITICS.findall(body)) > VOWELED_MAX_SHARE * max(letters, 1)
    ):
        return "verse"
    if narrative_score(body) >= NARRATIVE_MIN_SCORE:
        return "narrative"
    if (
        len(_NEWS_LEAD.findall(body[:600])) >= 2
        or news_repost(body)
        or _NEWS_DATELINE.match(body)
        or _NEWS_DAY.search(body[:300])
    ):
        return "news_item"
    toks = words(body, "ar")
    if sum(t in _PUBLIC for t in toks) * 100.0 / max(len(toks), 1) > LITERARY_ESSAY_MAX_PUBLIC:
        return "political"
    if foreign_source(text) or re.search(r"مترجم[ةه]?|ترجم[ةه]", body[:400]):
        return "foreign_source"
    return None


# --------------------------------------------------------------------------- essay sites
#: news portals and spammers whose ``موضوع تعبير`` pages are traffic bait inside a news site
ESSAY_BLOCK_HOSTS: tuple[str, ...] = (
    "mawdoo3.com",
    "kalamalyom.com",
    "arabi21.com",
    "24.com.eg",
    "misralbalad.com",
    "elfagrsport.com",
    "getprimonews.com",
    "elqnah-news.com",
    "caironewss.com",
    "baldak-news.com",
    "yallafoot.com",
    "elrsala.com",
    "deminasi.com",
    "beautyy.org",
    "beautyy.cc",
    "new-beautiful.org",
    "new-girls.ws",
    "careymulligan.org",
    "customessaysite.com",
    "so2alwgawab.com",
    "albsed.com",
)
#: the page's own slug starts with a school-essay phrase (not ``بحث عن`` / ``موضوع عن``: informational)
_SCHOOL_ESSAY_SLUG = re.compile(r"(?:\d+[-_])?(?:موضوع[-_ ]?)?(?:تعبير|[إا]نشاء|مقال[ةه]?[-_ ]عن)")


def essay_site_reject(url: str, text: str) -> str | None:
    """``ar_fw_essay_sites``: a school essay page (``موضوع تعبير عن ...``) of a non-news host whose text was
    not spun."""
    if host_in(url, ESSAY_BLOCK_HOSTS):
        return "host_blocked"
    path = url_path(url)
    last = [p for p in path.split("?")[0].split("/") if p]
    if not last or not _SCHOOL_ESSAY_SLUG.match(last[-1]):
        return "not_essay"
    if spun_text(text):
        return "spun"
    if glued_words(text) >= GLUED_MAX:
        return "glued"
    if "§" in text or len(_NEWS_LEAD.findall(text[:600])) >= 2:
        return "not_essay"
    return None


# --------------------------------------------------------------------------- magazines and blogs
#: magazine journalism and edited informational sites (not mawdoo3: its own source). Left out: almrsal and
#: thaqfya (read 2026-12-10: 3 of 14 almrsal posts machine-translated from English -- ``الخريطة ... هم قاعدة
#: بيانات مكانية وجهاز اتصال``, ``انقطاع التيار الكهربائي`` for *blackout*), maaal (business news), almasalah
#: (news), hellooha and community.arageek (Q&A), mominoun (academic), hekmah (translated philosophy),
#: kalamalyom (news), e3arabi/mhtwyat (question-answer pages).
MAGAZINE_HOSTS: tuple[str, ...] = (
    "noonpost.com",
    "noonpost.org",
    "sasapost.com",
    "raseef22.net",
    "ida2at.com",
    "manshoor.com",
    "arageek.com",
    "ultrasawt.com",
    "mosoah.com",
    "sotor.com",
    "ts3a.com",
    "hyatoky.com",
    "thaqafnafsak.com",
)
_MAGAZINE_SUB_BLOCK = re.compile(r"(?:^|\.)community\.arageek\.com$")


def magazine_reject(url: str, text: str) -> str | None:
    from humanizer_eval.pool.fineweb_ar import decode_url, url_host

    if _MAGAZINE_SUB_BLOCK.search(url_host(decode_url(url))):
        return "host_blocked"
    if _MAG_LISTING_PATH.search(url_path(url)):
        return "listing_page"
    if foreign_source(text):
        return "foreign_source"
    if spun_text(text):
        return "spun"
    return None


#: personal blog platforms (company ``/blog/`` sections are marketing, often machine-translated)
_BLOG_PLATFORM = re.compile(r"\.blogspot\.[a-z.]+$|\.wordpress\.com$|\.maktoobblog\.com$")
#: a post (``/2012/01/blog-post.html``, ``/2013/07/01/slug/``), not a home, label or archive page
_BLOG_POST = re.compile(r"/\d{4}/\d{2}/(?:\d{2}/)?[^/?#]+")
#: celebrity/TV/money/sex spam of Blogspot farms
_BLOG_SPAM = re.compile(
    r"دولار يومي|ربح المال|تحميل الكتاب|ملخص الحلق[ةه]|الحلق[ةه] \d+|للجنس|الجنسي[ةه]|كوبون|كود خصم"
    r"|الفنان[ةه]? "
)
_QUOTED = re.compile(r"[\"“«][^\"”»]{0,400}[\"”»]")
_LOCALIZED = re.compile(r"/(?:ar|ar-[a-z]{2}|en|en-[a-z]{2})/|[?&]lang=", re.IGNORECASE)
#: first person singular (a blogger writing about their own life and views)
_BLOG_FIRST_PERSON = _lex(
    """
    أنا انا كنت لي عندي لدي أعتقد اعتقد أظن رأيي أشعر شعرت قلت أحب أذكر تذكرت نفسي حياتي أكتب كتبت مدونتي
    أردت لست أنني انني إنني اني إني بي معي أعرف اعرف أتذكر أتمنى صديقي أمي أبي بيتي
    """
)
BLOG_MIN_FIRST_PERSON = 4
#: archive and label pages concatenate several posts and cut them mid-sentence (``/2011/05/``,
#: ``2008_06_01_archive.html``, ``?updated-max=``, ``/search/label/``)
_BLOG_ARCHIVE = re.compile(r"/\d{4}/(?:\d{2}/)?(?:\?.*)?$|_archive\.html|updated-max|/search\b|/label/")
#: translation blogs (letters and stories of foreign writers in Arabic)
BLOG_BLOCK_HOSTS: tuple[str, ...] = ("readingtuesday.blogspot.com", "raynbowmonitor.wordpress.com")


def personal_voice(text: str) -> int:
    """First-person words outside quotation marks (an interview's quotes are someone else's voice)."""
    return sum(t in _BLOG_FIRST_PERSON for t in words(_QUOTED.sub(" ", text[:4000]), "ar"))


def blog_reject(url: str, text: str) -> str | None:
    """``ar_fw_blog``: posts of personal blogs only (Blogspot, WordPress.com, Maktoob; Al Jazeera blogs are
    in the op-ed source already), written in the first person (>= 4 first-person words outside quotes), not
    a copied news item (one wire marker, or >= 3 news-lead words in the opening), not spam, not a localized
    (translated) page."""
    from humanizer_eval.pool.fineweb_ar import decode_url, url_host

    if not _BLOG_PLATFORM.search(url_host(decode_url(url))):
        return "not_personal_blog"
    if host_in(url, BLOG_BLOCK_HOSTS):
        return "host_blocked"
    path = url_path(url)
    if (
        _LOCALIZED.search(path)
        or _MAG_LISTING_PATH.search(path)
        or _BLOG_ARCHIVE.search(path)
        or not _BLOG_POST.search(path)
    ):
        return "listing_page"
    if _NEWS_WIRE.search(text[:4000]) or foreign_source(text) or len(_NEWS_LEAD.findall(text[:1200])) >= 3:
        return "news_repost"
    if _BLOG_SPAM.search(text[:1500]):
        return "spam"
    if personal_voice(text) < BLOG_MIN_FIRST_PERSON:
        return "not_personal"
    return None


def clean_blog_ar(text: str) -> str:
    """Blog posts: SEO/self-referring lines, list items and headings go (``clean_seo_ar``), date lines and a
    title line (``clean_web_ar``)."""
    return clean_seo_ar(text)


# --------------------------------------------------------------------------- BRAD
#: BRAD replaced characters it could not decode by ``?`` (the lam-alef ligature: ``ا?جتماع``, Arabic-Indic
#: digits: ``( ???? - ???? )``): such a review is damaged
_LOST_CHAR = re.compile(r"\?")


#: quoted spans of a review (book quotations) and numbered quotes ``(20) ...``
_REVIEW_QUOTE = re.compile(r"“[^”]{0,3000}”|«[^»]{0,3000}»|\"[^\"]{0,3000}\"")
_NUMBERED_QUOTE = re.compile(r"\(\s?[0-9٠-٩]{1,3}\s?\)")
REVIEW_MAX_QUOTED = 0.4


def quoted_review(text: str) -> bool:
    """A "review" that is mostly the book's own words: >= 40% of its characters inside quotation marks, or
    >= 2 numbered quotes (``(20) ...``)."""
    t = text or ""
    quoted = sum(len(m) for m in _REVIEW_QUOTE.findall(t))
    # an announced list of quotations (``مقتطفات من الرواية :``، ``اقتباسات:``) -- not ``من أجمل ما قرأت``
    if re.search(r"(?:مقتطفات|اقتباسات|الاقتباسات)[^.\n:]{0,30}[:：]", t):
        return True
    return quoted > REVIEW_MAX_QUOTED * max(len(t), 1) or len(_NUMBERED_QUOTE.findall(t)) >= 2


def review_row(row: dict) -> str | None:
    """LABR rows: quotation-only reviews go."""
    return "quotations" if quoted_review(str(row.get("review") or "")) else None


def brad_row(row: dict) -> str | None:
    t = str(row.get("review") or "")
    if _LOST_CHAR.search(t):
        return "encoding_lost"
    return "quotations" if quoted_review(t) else None


def clean_brad(text: str) -> str:
    """BRAD joined the review's lines with ``. `` (``أبدأ ,,,,. قلما``، ``:. الأول``، ``--. أنهيت``): a period
    right after other punctuation goes."""
    t = re.sub(r"(?<=[^\w\s.])\.(?=\s|$)", "", text or "")
    return clean_review_ar(re.sub(r"[ \t]{2,}", " ", t))


# --------------------------------------------------------------------------- registry
_FW_LICENSE = "FineWeb-2: ODC-BY 1.0 (and Common Crawl terms of use); page texts © their authors"
_FW_DATE = "row `date` = Common Crawl fetch time of the page (FineWeb-2 `arb_Arab`), filtered < 2022-01-01"


#: Arab newspapers whose opinion pages are native op-eds (owner decision 2026-12-08: only sources clean as
#: read). Not listed on purpose: altibbi (medical Q&A under /writers/), sasapost (``/translation/``), Mada
#: Masr, National Geographic Arabic, TRT Arabi, nippon.com (translations), aggregators and spam hosts.
OPINION_HOSTS: tuple[str, ...] = (
    "albayan.ae",
    "eremnews.com",
    "alanba.com.kw",
    "aljazeera.net",
    "al-akhbar.com",
    "albiladpress.com",
    "elaph.com",
    "alwatannews.net",
    "alarabiya.net",
    "arab48.com",
    "emaratalyoum.com",
    "alwasat.ly",
    "alaraby.co.uk",
    "alkhaleejonline.net",
    "alittihad.ae",
    "masralarabia.com",
    "alsudanalyoum.com",
    "alwafd.news",
    "vetogate.com",
    "alwakeelnews.com",
    "aljarida.com",
    "alarab.co.uk",
    "alarabonline.org",
    "almodon.com",
    "akhbarona.com",
    "alkhaleej.ae",
    "lebanonfiles.com",
)
MAWDOO3_HOSTS: tuple[str, ...] = ("mawdoo3.com",)


def host_in(url: str, hosts: tuple[str, ...]) -> bool:
    from humanizer_eval.pool.fineweb_ar import decode_url, url_host

    h = url_host(decode_url(url))
    return any(h == x or h.endswith("." + x) for x in hosts)


_ESSAY_SLUG = re.compile(r"تعبير|مقال|مقالة|[إا]نشاء|خاطر[ةه]|خواطر")


def mawdoo3_kind(url: str) -> str:
    """``essay`` for mawdoo3 pages whose slug names an essay (``موضوع_تعبير``، ``مقال_عن``، ``إنشاء``،
    ``خاطرة``); ``article`` for the informational ``بحث_عن`` / ``موضوع_عن`` pages."""
    from humanizer_eval.pool.fineweb_ar import decode_url

    path = decode_url(url).split("mawdoo3.", 1)[-1]
    return "essay" if _ESSAY_SLUG.search(path) else "article"


def _fw_filter(
    genre: str,
    bucket: str,
    hosts: tuple[str, ...] = (),
    kind: str = "",
    url_rule=None,
    rule=None,
    check=None,
    crawled_before: str = "",
):
    """Row filter of a FineWeb-2 source: crawl date (``crawled_before``, ISO, stricter than the pool
    cutoff), host allowlist, mawdoo3 page kind, the source's ``url_rule(url)`` and ``rule(url, text)``, the
    shared content rules (``text_reject``), then ``check(url, text)``."""

    def f(row: dict) -> str | None:
        if crawled_before and str(row.get("date") or "") >= crawled_before:
            return "crawled_too_late"
        url = str(row.get("url") or "")
        if hosts and not host_in(url, hosts):
            return "host_not_allowed"
        if why := translation_url(url):
            return why
        if kind and mawdoo3_kind(url) != kind:
            return f"not_{kind}"
        if url_rule is not None and (why := url_rule(url)):
            return why
        text = str(row.get("text") or "")
        if rule is not None and (why := rule(url, text)):
            return why
        return text_reject(text, genre, bucket) or (check(url, text) if check is not None else None)

    return f


def _fw(
    id: str,
    genre: str,
    bucket: str,
    weight: float,
    subtype: str = "",
    preclean=clean_web_ar,
    notes: str = "",
    hosts: tuple[str, ...] = (),
    enabled: bool = True,
    kind: str = "",
    url_rule=None,
    documents=None,
    rule=None,
    check=None,
    crawled_before: str = "",
) -> Source:
    return Source(
        id=id,
        genre=genre,
        hf_id=FINEWEB_ID,
        config=FINEWEB_CONFIG,
        text_field="text",
        id_field="id",
        date_field="date",
        license=_FW_LICENSE,
        date_evidence=_FW_DATE,
        prescan=bucket,
        row_filter=_fw_filter(genre, bucket, hosts, kind, url_rule, rule, check, crawled_before),
        documents=documents,
        enabled=enabled,
        preclean=preclean,
        weight=weight,
        subtype=subtype,
        lang="ar",
        max_rows_per_candidate=200,
        notes=f"prescan bucket `{bucket}` (pool/fineweb_ar.py BUCKET_RULES). {notes}".strip(),
    )


def _extra(
    id: str,
    genre: str,
    bucket: str,
    weight: float,
    subtype: str,
    hf_id: str,
    license: str,
    date_evidence: str,
    notes: str,
    preclean=None,
    enabled: bool = True,
) -> Source:
    """A source read from an extra prescan bucket (``scripts/prescan_ar_extra.py``; report 16, "Native
    sources, 2026-12-11"): the subset rule lives in that script, the translation guard applies here."""
    return Source(
        id=id,
        genre=genre,
        hf_id=hf_id,
        text_field="text",
        id_field="id",
        license=license,
        date_evidence=date_evidence,
        prescan=f"prescan-extra/{bucket}",
        row_filter=translation_row("text", genre),
        preclean=preclean or fix_spacing_ar,
        enabled=enabled,
        weight=weight,
        subtype=subtype,
        lang="ar",
        notes=notes,
    )


AR_SOURCES: tuple[Source, ...] = (
    # ---- news first: registry order is the dedupe priority, so a forum/blog repost of an article loses
    Source(
        id="ar_abu_elkhair",
        enabled=False,  # translations: 10/200 > 3% (owner's cap; review 2026-12-11, report 16)
        genre="news",
        hf_id="MohamedRashad/arabic-billion-words",
        text_field="text",
        date_field="date",
        date_parser=parse_arabic_date,
        row_filter=translation_row("text", "news"),
        id_field="url",
        preclean=clean_abw,
        stride=40,
        license="none on the mirror; original Abu El-Khair corpus (2016): free for research",
        date_evidence="row `date` (publication date string of the newspaper, e.g. `تاريخ النشر: الثلاثاء 01 "
        "يناير 2008`), parsed to the Gregorian date; corpus released 2016",
        weight=0.55,
        lang="ar",
        notes="Al-Riyadh, Al-Youm, Youm7, Al-Qabas, Al-Mustaqbal, Tishreen, Al-Ittihad, Al-Masry Al-Youm",
    ),
    Source(
        id="ar_sanad",
        enabled=False,  # translations: 15/30 retold foreign wire stories in the v4 blind review (owner: none)
        genre="news",
        hf_id="khalidalt/SANAD",
        data_files=("train.json",),
        text_field="article",
        preclean=clean_sanad,
        row_filter=translation_row("article"),
        stride=7,
        license="CC BY 4.0",
        date_evidence="corpus: SANAD (Einea et al., Data in Brief 2019), articles scraped from Akhbarona, "
        "Al-Khaleej and Al-Arabiya before the 2019 publication",
        weight=0.30,
        lang="ar",
    ),
    Source(
        id="ar_khaleej2004",
        enabled=False,  # read: punctuation stripped from the texts (no sentence ends) -- an artifact
        genre="news",
        hf_id="arbml/khaleej_2004",
        text_field="Text",
        preclean=clean_lead_paras,
        license="none on the card (research corpus)",
        date_evidence="corpus: Al-Khaleej newspaper articles of 2004 (Abbas & Smaili)",
        weight=0.05,
        lang="ar",
    ),
    Source(
        id="ar_aljazeera2019",
        enabled=False,  # blind review of pool-ar-v3: 16/30 (report 16, "Blind review")
        genre="news",
        hf_id="arbml/news_articles_aljazeera",
        text_field="content",
        date_field="published",
        date_parser=rfc2822_date,
        id_field="guid",
        documents=aljazeera_documents,
        preclean=clean_aljazeera,
        row_filter=translation_row("content"),
        license="none on the card; © Al Jazeera",
        date_evidence="row `published` (Dec 2019)",
        weight=0.10,
        lang="ar",
    ),
    # ---- essay: learner essays (tiny, every one used), model school essays, op-ed columns
    Source(
        id="ar_zaebuc",
        genre="essay",
        subtype="argumentative",
        hf_id="UniversalCEFR/zaebuc_ar",
        text_field="text",
        id_field="title",
        row_filter=translation_row("text", "essay"),
        license="CC BY-SA 4.0 (per row); card CC BY-NC-SA 4.0",
        date_evidence="corpus: ZAEBUC, essays by Zayed University students collected 2019-2020 (Habash et "
        "al., LREC 2022)",
        weight=0.01,
        lang="ar",
        notes="learner spelling errors kept: they are the writers' own",
    ),
    Source(
        id="ar_qalb_l2",
        # read 2026-12-10: 310 essays of *non-native* learners (L2: Thai, Indonesian, US students), 143 of
        # them >= 150 words, file-id prefixes (``p2_arizona207_c2.ar``) and Persian letters; not native Arabic
        enabled=False,
        genre="essay",
        subtype="narrative",
        hf_id="RanaGaber/QALB-2015-L2",
        text_field="original",
        preclean=detokenize_ar,
        license="none on the card; ALC (Arabic Learner Corpus) is free for research",
        date_evidence="corpus: Arabic Learner Corpus essays collected 2012-2013 (Alfaifi), "
        "QALB-2015 shared task",
        weight=0.03,
        lang="ar",
        notes="`original` (the learner's text, not the correction); QALB tokenization undone",
    ),
    _fw(
        "ar_fw_mawdoo3_essay",
        "essay",
        "essay_slug",
        0.09,
        "expository",
        notes="mawdoo3.com model essays (slug `موضوع تعبير` / `مقال عن` / `إنشاء` / `خاطرة`)",
        preclean=clean_mawdoo3,
        hosts=MAWDOO3_HOSTS,
        kind="essay",
    ),
    _fw(
        "ar_fw_opinion",
        "essay",
        "opinion",
        0.90,
        "argumentative",
        notes="op-ed columns of Arab newspapers (OPINION_HOSTS), argumentative proxy (as CMV/op-eds in "
        "English)",
        preclean=clean_column_ar,
        hosts=OPINION_HOSTS,
        url_rule=opinion_listing,
    ),
    _fw(
        "ar_fw_literary_essay",
        "essay",
        "creative_slug",
        0.25,
        "expository",
        notes="cultural essays of the literary magazine Diwan al-Arab (criticism, language, "
        "memoir, reflections): not stories (`narrative_score`), not verse, news items or political columns",
        preclean=clean_creative,
        hosts=LITERARY_ESSAY_HOSTS,
        check=literary_essay_reject,
        # read 2026-12-10, three rounds of 45 fresh cleaned samples: 34, 38, 36 adequate (76-84%). Residue:
        # Diwan al-Arab reposts event news, obituaries and press items (``ذكرت الدكتورة ... أن``), glued
        # poems, stories, author bios, excerpts starting mid-sentence; near-duplicate reposts. Kept off.
        enabled=False,
    ),
    _fw(
        "ar_fw_essay_sites",
        "essay",
        "essay_slug",
        0.30,
        "expository",
        notes="school model essays of content farms (sotor, muhtwa, tatpiqat, aljawab24, mosoah, msry ...): "
        "slug starts with `موضوع تعبير` / `تعبير عن` / `انشاء` / `مقال عن`; news portals, spun sites and "
        "kalamalyom (news) blocked; SEO self-references, tables of contents and headings stripped",
        preclean=clean_seo_ar,
        check=essay_site_reject,
        # read 2026-12-11: pages crawled from 2020 on include machine-rewritten SEO text (back-translated
        # Quran/hadith ``لا تتشاجروا ، ففشلوا``, ``الكتابة الجلدية``, translated Wikipedia); of 45 fresh
        # samples, 1/18 crawled before 2020 was bad against 8/27 after
        crawled_before="2020-01-01",
    ),
    # ---- forum_qa (filters: docs/reports/16-arabic-pool.md, section "forum_qa and homework_answer")
    _fw(
        "ar_fw_forum",
        "forum_qa",
        "forum",
        0.6,
        notes="vBulletin/phpBB/XenForo/ahlamontada threads: one member's own post (forum_posts + "
        "own_post_reject: no reposted news/articles/sermons/tales, first person or member address required)",
        url_rule=forum_url_reject,
        documents=forum_documents,
        # dev build 2026-12-10 (per-genre 1500): 45 fresh cleaned samples read, 25 adequate (56%). Residual:
        # reposts with no marker (sports/celebrity news ``عقد الإسباني بيدرو رودريغيز نجم نادي برشلونة مؤتمرا
        # صحفيا``, newspaper agony-aunt letters ``بريد الجمعة``, fatwas, articles), signatures and
        # thread-title lists glued into posts (``معا لمجتمع إعلامي محافظ = بلا موسيقا``), forum disclaimers,
        # MT spam. Even if fixed, the yield is ~0.5% of the 315 k prescan rows (~1.5 k texts). Kept disabled.
        enabled=False,
    ),
    _fw(
        "ar_fw_forum_q",
        "forum_qa",
        "forum",
        0.3,
        notes="forum threads whose opening post is the asker's own question (forum_question_documents)",
        url_rule=forum_url_reject,
        documents=forum_question_documents,
        # 2026-12-11, 6000 random forum rows: 7 pass (0.1%, ~300 for the bucket; opening questions are mostly
        # < 150 words), 4 of the 7 adequate (a musing, a theology debate reply, a book tip). Kept disabled.
        enabled=False,
    ),
    _fw(
        "ar_fw_fatwa_q",
        "forum_qa",
        "fatwa",
        0.3,
        notes="islamweb/islamqa/islamway fatwa pages: the asker's own question (a long personal account)",
        url_rule=fatwa_url,
        documents=fatwa_question_documents,
        preclean=fix_spacing_ar,
    ),
    _fw(
        "ar_fw_consult_q",
        "forum_qa",
        "fatwa",
        0.4,
        notes="islamweb consultations: the asker's own question (personal account + question; site editors "
        "may have corrected spelling)",
        url_rule=consult_url,
        documents=consult_question_documents,
        preclean=fix_spacing_ar,
    ),
    _fw(
        "ar_fw_qa_site",
        "forum_qa",
        "qa_site",
        0.15,
        notes="question-answer sites",
        # read 2026-12-10 (60 rows): machine-translated Stack Exchange clones (wearecurious, 365airsoft,
        # thriftywebsitetools, getchristiananswers, consultrustpro: ~45%), SEO homework farms (trday, mnshoor,
        # jawlanews, kamkelma: ~30%), sexual-health staff answers (almontada.lmarabic), ejaaba/muhtwa
        # threads under 150 words; nothing left worth a source
        enabled=False,
    ),
    # ---- homework_answer: an expert's answer addressed to the asker
    _fw(
        "ar_fw_consult",
        "homework_answer",
        "fatwa",
        0.5,
        notes="islamweb consultations: the doctor's/counsellor's answer (salutation with the asker's name, "
        "praise opener and cross-references removed)",
        url_rule=consult_url,
        documents=consult_answer_documents,
        preclean=fix_spacing_ar,
    ),
    _fw(
        "ar_fw_medical",
        "homework_answer",
        "medical_qa",
        0.15,
        notes="altibbi/webteb: one doctor's answer (a page mixes several doctors and related questions)",
        documents=medical_documents,
        preclean=fix_spacing_ar,
        # read 2026-12-10: altibbi answers are one short paragraph each (93% of pages have no paragraph of
        # >= 100 words; filtered yield 0.3% of rows, ~120 texts for the whole bucket); the long ones are
        # pasted article text (``تعلم كيفية فرد الشعر في المنزل``, ``[ هذه الأخبار السيئة عن القولون ]``)
        # or webteb answers that read as translations (``(honeymoon cystitis)``, ``الذي علاجه هو بالفعل
        # الجراحة``; WebTeb is an Israeli company): not worth a source
        enabled=False,
    ),
    _fw(
        "ar_fw_ejabat",
        "homework_answer",
        "ejabat",
        0.1,
        notes="Google Ejabat answers that address the asker (pasted Wikipedia/news/articles dropped)",
        documents=ejabat_documents,
        preclean=fix_spacing_ar,
        # read 2026-12-10 (60 raw rows, 20 filtered): 38% of rows < 150 words; the long answers are mostly
        # pasted (Wikipedia with ``[عدل]``, news, sermons, hadith commentary, tafsir, health articles in the
        # generic second person); after the filters ~35% are the answerer's own words -- below the bar
        enabled=False,
    ),
    _fw(
        "ar_fw_fatwa",
        "homework_answer",
        "fatwa",
        0.15,
        notes="islamweb/islamqa/islamway fatwa answers; capped by weight (and last in the genre, so it tops "
        "up a shortfall last) so religion does not dominate",
        url_rule=fatwa_url,
        documents=fatwa_documents,
        preclean=fix_spacing_ar,
        enabled=False,  # blind review of pool-ar-v3: 15/30 (report 16, "Blind review")
    ),
    # same bucket as ar_fw_qa_site (read 2026-12-10): the homework "answers" are SEO farms (trday.co,
    # mnshoor, jawlanews: ``نعرض لكم ... في موقع ترند اليوم``) and machine-translated Stack Exchange clones
    _fw("ar_fw_qa_hw", "homework_answer", "qa_site", 0.1, preclean=clean_answer_ar, enabled=False),
    # ---- article_blog
    _fw(
        "ar_fw_mawdoo3",
        "article_blog",
        "magazine",
        0.50,
        enabled=False,  # translations: 14/200 > 3% (owner's cap; review 2026-12-11, report 16),
        notes="mawdoo3.com articles (crowd-written, edited; banners stripped)",
        preclean=clean_mawdoo3,
        hosts=MAWDOO3_HOSTS,
    ),
    _fw(
        "ar_fw_mawdoo3_research",
        "article_blog",
        "essay_slug",
        0.05,
        enabled=False,  # translations: 11/200 > 3% (owner's cap; review 2026-12-11, report 16),
        notes="mawdoo3.com informational `بحث عن` / `موضوع عن` pages (routed from the essay bucket)",
        preclean=clean_mawdoo3,
        hosts=MAWDOO3_HOSTS,
        kind="article",
    ),
    _fw(
        "ar_fw_magazine",
        "article_blog",
        "magazine",
        0.45,
        notes="magazines (noonpost, sasapost, raseef22, ida2at, manshoor, arageek, ultrasawt) and edited "
        "informational sites (mosoah, sotor, ts3a, hyatoky, thaqafnafsak): MAGAZINE_HOSTS; "
        "listing pages, pieces built on foreign outlets, translator credits and spun texts dropped",
        preclean=clean_seo_ar,
        hosts=MAGAZINE_HOSTS,
        check=magazine_reject,
        enabled=False,  # blind review of pool-ar-v3: 9/30 (report 16, "Blind review")
    ),
    _fw(
        "ar_fw_blog",
        "article_blog",
        "blog",
        0.20,
        notes="personal blogs (Blogspot, WordPress.com, Maktoob) in the first person; company blogs, home/"
        "archive pages, localized pages, interviews, news reposts and spam dropped",
        preclean=clean_blog_ar,
        check=blog_reject,
        # read 2026-12-10, two rounds of 45 fresh cleaned samples after filtering: 33/45 and ~34/45 adequate.
        # Residue: Quran/hadith commentary and copied sermons (below the religious-density cap), copied
        # self-help and biographies, a translated K-pop fan post, forex/SEO pages, news retold in the first
        # person. Personal blogs are ~20% of the bucket and cannot be told from reposts by URL; kept off.
        enabled=False,
    ),
    # ---- creative
    Source(
        id="ar_hindawi_native",
        enabled=False,  # translations: 8/200 > 3% (owner's cap; review 2026-12-11, report 16)
        genre="creative",
        subtype="literary",
        hf_id="Bayanat-Labs/open-arabic-books",
        config="chapters",
        text_field="text_raw",
        id_field="chapter_id",
        row_filter=hindawi_creative,
        preclean=clean_hindawi_creative,
        max_rows_per_candidate=400,
        license="CC BY 4.0 (Hindawi Foundation editions); works in the public domain",
        date_evidence="books first published 1865-1969 by native authors (3 undated: authors died "
        "1915-1960; HINDAWI_CREATIVE_BOOKS, from the `metadata` config: `original_year`, no translator, "
        "not a translation)",
        weight=0.5,
        lang="ar",
        notes="one excerpt per chapter (novels 1890s-1960s: Zaydan, Haykal, al-Jarim, Abu Hadid, al-Mazini; "
        "literary prose: al-Manfaluti, al-Rafi'i, Gibran, Mayy Ziyada, Marun Abbud); Nahda-era MSA",
    ),
    *(
        Source(
            id=f"ar_hindawi_{g}",
            genre=g,
            subtype=sub,
            hf_id="Bayanat-Labs/open-arabic-books",
            config="chapters",
            text_field="text_raw",
            id_field="chapter_id",
            row_filter=hindawi_nonfiction(g),
            enabled=False,  # adequacy review of pool-ar-v7: essay 24/40, academic 17/40 (wrong genre)
            preclean=clean_hindawi_creative,
            max_rows_per_candidate=400,
            license="CC BY 4.0 (Hindawi Foundation editions); works in the public domain",
            date_evidence="books first published 1900-2021 by native Arab authors "
            "(pool/hindawi_nonfiction.py, from the `metadata` config: `original_year`, no translator, "
            "not a translation)",
            weight=0.5,
            lang="ar",
            notes=note,
        )
        for g, sub, note in (
            (
                "essay",
                "expository",
                "essays and social/political writing of Arab authors (al-Aqqad, Ahmad "
                "Amin, Mandur, al-Kawakibi, Sati al-Husri ...); one excerpt per chapter",
            ),
            (
                "academic",
                "humanities_paper",
                "literary criticism, philosophy, linguistics, psychology and "
                "economics by Arab scholars; one excerpt per chapter",
            ),
        )
    ),
    _fw(
        "ar_fw_creative",
        "creative",
        "creative_slug",
        0.5,
        "fiction",
        notes="short stories and literary prose of literary sites and blogs (diwanalarab, aklaam, sayidaty "
        "khawater, story slugs): pages that read like a story (`narrative_score`), not verse, not SEO "
        "compilations or story farms",
        preclean=clean_creative,
        check=creative_reject,
        # read 2026-12-10, three rounds of 45 fresh cleaned samples: 35, 35, 38 adequate (78-84%); the full
        # bucket yields only ~1 k pages. Residue: aphorism/khawater compilations with Facebook chrome
        # (``ربما تحتوي الصورة على``), forum/blog greetings and news-site wrappers before the story, essays
        # and religious anecdotes, stories translated from Hebrew/English (Mada Masr, Times of Israel).
        # Kept off: creative comes from Hindawi only.
        enabled=False,
    ),
    _extra(
        "ar_hindawi_novels",
        "creative",
        "hindawi_novels",
        0.5,
        "literary",
        "Bayanat-Labs/open-arabic-books",
        "CC BY 4.0 (Hindawi editions); public domain works",
        "books first published 1865-1969 (`original_year`)",
        "original novels of an allowlist of "
        "authors (Zaydan, al-Jarim, Abu Hadid, al-Iryan, al-Mazini, Haykal ...); one passage per chapter, "
        "not the opening; 4/200 translations",
    ),
    _fw(
        "ar_fw_stories",
        "creative",
        "prescan-content/narrative_text",
        0.5,
        "fiction",
        notes="content prescan bucket `narrative_text` (pages that read like narration, any host): native "
        "short stories and literary prose (`stories_reject`); after ar_hindawi_native in the registry, so a "
        "repost of a Hindawi chapter loses the dedupe",
        preclean=clean_creative,
        hosts=STORY_HOSTS,
        check=stories_reject,
    ),
    # ---- native sources found 2026-12-11 (report 16): <= 3% confirmed translations in 200 blind-read texts
    _extra(
        "ar_hespress",
        "news",
        "hespress",
        0.8,
        "",
        "Darija/hespress_all_not_darija_only_151k",
        "not stated on the card (Hespress articles)",
        "dataset: scraped before 2022 (years mentioned peak 2016-2020; texts naming a year >= 2022 dropped)",
        "Moroccan site Hespress, local sections; 5/200 translations (retold AFP/IMF items)",
    ),
    _extra(
        "ar_saudinewsnet",
        "news",
        "saudinewsnet",
        0.2,
        "",
        "inparallel/saudinewsnet",
        "unknown on the card (github.com/parallelfold/SaudiNewsNet)",
        "row `date_extracted` 2015-07-21..2015-08-11",
        "14 Saudi papers, staff bylines from Saudi cities; 3/200 translations",
    ),
    _extra(
        "ar_kalimat_econ",
        "business_marketing",
        "kalimat_econ",
        0.15,
        "business_news",
        "drelhaj/KALIMAT",
        "CC BY 4.0",
        "corpus: Omani daily Alwatan, 2004",
        "economy desk, Omani markers, no wire; 1/200 translations",
        enabled=False,  # adequacy review of pool-ar-v7: 10/40 (bylines, government news)
    ),
    *(
        _extra(
            f"ar_{b}",
            "academic",
            b,
            w,
            "abstract",
            "hilbium/openalex-works",
            "CC0 (OpenAlex metadata)",
            "row: OpenAlex `publication_year` < 2022",
            note,
        )
        for b, w, note in (
            ("openalex_egypt", 0.3, "Egyptian university journals on EKB; 1/200 translations"),
            ("openalex_kuwait", 0.2, "Kuwait University journals; 3/200 translations"),
            ("openalex_iraq", 0.1, "Iraqi university journals; 4/196 translations"),
        )
    ),
    _extra(
        "ar_arstories",
        "creative",
        "arstories",
        0.3,
        "fiction",
        "arbml/Arabic_Stories_Corpus",
        "not stated on the card",
        "corpus: published stories of named Gulf/Arab writers, upload 2022-10",
        "passages of 150-350 words, <= 12 per story; 5/178 translations",
    ),
    # ---- business_marketing
    _fw(
        "ar_fw_about",
        "business_marketing",
        "about",
        0.10,
        "website_copy",
        preclean=clean_business_ar,
        rule=about_reject,
        # read 45 fresh cleaned texts (2026-12-10): ~75% adequate -- machine-translated copy (pest control,
        # Chinese suppliers), translated copy of multinationals and foreign-run Dubai clinics (Sephora,
        # FINCA), government/NGO pages under bare Arab ccTLDs, Arabic lorem ipsum, SEO keyword tails; the
        # host rules cannot separate them, and the yield is small (~2.4 k excerpts). Kept off.
        enabled=False,
        notes="company about/services pages on Arab ccTLD company hosts (business_host; no gov/edu/org, no "
        "ar./arabic. editions of foreign sites)",
    ),
    _fw(
        "ar_fw_press",
        "business_marketing",
        "press",
        0.20,
        "press_release",
        preclean=clean_business_ar,
        rule=press_reject,
        notes="press releases of Arab companies and chambers of commerce (no ministries, no PR-wire "
        "translations, no agency reposts)",
    ),
    _fw(
        "ar_fw_market",
        "business_marketing",
        "market",
        0.80,
        "business_news",
        preclean=clean_business_ar,
        rule=market_reject,
        notes="company/market news of native Arab business outlets (MARKET_HOSTS); retold foreign wire "
        "stories, listing pages and off-topic items dropped",
    ),
    # ---- academic
    Source(
        id="ar_asjp_abstracts",
        genre="academic",
        subtype="abstract",
        hf_id="DarjaCore/asjp-cerist",
        data_files=("train.jsonl",),
        text_field="abstract",
        id_field="article_url",
        date_field="publication_date",
        date_parser=asjp_date,
        row_filter=asjp_abstract,
        preclean=clean_paper_ar,
        license="other: rights per publisher (ASJP open-access journals); the card disclaims",
        date_evidence="row `publication_date` of the paper (Algerian Scientific Journal Platform)",
        weight=0.25,
        lang="ar",
    ),
    _fw(
        "ar_fw_academic",
        "academic",
        "academic",
        0.75,
        "paper",
        preclean=clean_paper_ar,
        rule=academic_reject,
        notes="pages that are a paper or an abstract (paper_page): thesis abstracts (EULC), journal pages "
        "(ASJP, OJS, university journals, repositories), faculty paper pages; university news, alukah, "
        "spam/translated hosts dropped (academic_reject)",
    ),
    _fw(
        "ar_fw_mominoun",
        "academic",
        "magazine",
        0.25,
        "humanities_paper",
        preclean=clean_paper_ar,
        hosts=SCHOLARLY_HOSTS,
        rule=scholarly_reject,
        notes="Mominoun Without Borders (mominoun.com): research papers, scholarly essays and book studies "
        "in philosophy, sociology, religion studies by Arab (mostly Maghreb) academics; credited "
        "translations dropped (translation_marker); hekmah.org is not used (translations of English "
        "philosophy texts)",
    ),
    _fw(
        "ar_fw_academic_content",
        "academic",
        "prescan-content/academic_text",
        0.75,
        "paper",
        preclean=clean_content_paper,
        rule=content_academic_reject,
        notes="content prescan (fineweb_ar.content_bucket): abstracts and papers reposted on any host "
        "(forums, blogs, faculty and journal pages); after ar_fw_academic/asjp/mominoun in the registry, so "
        "their copies win the dedupe",
        enabled=False,  # blind review of pool-ar-v3: 10/30 (report 16, "Blind review")
    ),
    # ---- review
    Source(
        id="ar_labr",
        genre="review",
        hf_id="elsheikhams/labr-ar",
        text_field="review",
        id_field="review_id",
        row_filter=review_row,
        preclean=clean_review_ar,
        license="GPL-2.0 (card)",
        date_evidence="corpus: LABR, Goodreads book reviews collected 2013 (Aly & Atiya, ACL 2013)",
        weight=0.2,
        lang="ar",
        notes="rows are ordered by book: the build takes every review long enough",
    ),
    Source(
        id="ar_brad",
        genre="review",
        hf_id="arbml/BRAD",
        text_field="review",
        id_field="review_id",
        row_filter=brad_row,
        preclean=clean_brad,
        stride=3,
        license="none on the card (research corpus)",
        date_evidence="corpus: BRAD 1.0, Goodreads book reviews collected 2016 (Elnagar & Einea, 2016)",
        weight=0.8,
        lang="ar",
        notes="66 k reviews >= 150 words; 11% have `?` for lost characters (dropped); ~5 k repeat LABR "
        "reviews (global dedupe keeps the LABR copy: LABR is earlier in the registry)",
    ),
)


AR_REJECTED: tuple[RejectedSource, ...] = (
    RejectedSource(
        "mohamedemam/Essay-quetions-auto-grading-arabic",
        "essay",
        "unsafe",
        "machine-translated English instruction data (system prompts in English)",
    ),
    RejectedSource(
        "tahaalselwii/arabic-short-stories-collection-5k",
        "creative",
        "unsafe",
        "created 2026, formulaic, LLM-synthetic look",
    ),
    RejectedSource("riotu-lab/ArabicQA_2.1M", "forum_qa", "unsafe", "LLM/instruction rows"),
    RejectedSource("HeshamHaroon/QA_Arabic", "forum_qa", "unsafe", "trivia one-liners / instruction rows"),
    RejectedSource("FreedomIntelligence/Quora-Arabic-GPT4", "forum_qa", "unsafe", "GPT-4 generated"),
    RejectedSource(
        "Omartificial-Intelligence-Space/Arabic-Quora-Duplicates",
        "forum_qa",
        "unsafe",
        "translated Quora questions",
    ),
    RejectedSource(
        "KFUPM-JRCAI/arabic-generated-abstracts",
        "academic",
        "unsafe",
        "LLM abstracts by design; the `original_abstract` column overlaps ASJP and has no per-row date",
    ),
    RejectedSource(
        "Abdelkareem/wikihow-arabic-summarization",
        "homework_answer",
        "unsafe",
        "wikiHow Arabic = translations of English wikiHow",
    ),
    RejectedSource("milistu/AMAZON-Products-2023-Arabic", "business_marketing", "unsafe", "2023, translated"),
    RejectedSource(
        "tripadvisor / hotels.com / booking / starwood pages in crawls",
        "review",
        "unsafe",
        "machine-translated (verified `especillay` leftover); blocked by fineweb_ar.MT_HOSTS",
    ),
    RejectedSource(
        "ClusterlabAi/101_billion_arabic_words_dataset",
        "*",
        "unsafe",
        "sampled rows dated 2021-10 ... 2022-05: mostly after the cutoff; spam",
    ),
    RejectedSource("lightonai/ArabicWeb24", "*", "unsafe", "2024 crawl"),
    RejectedSource("oscar-corpus/OSCAR-2301", "*", "unsafe", "2022-23 crawl; gated"),
    RejectedSource("statmt/cc100", "*", "broken", "loading script, no data files"),
    RejectedSource(
        "abuelkhair-corpus/arabic_billion_words",
        "news",
        "broken",
        "loading script only (the MohamedRashad mirror is used)",
    ),
    RejectedSource("khalidalt/ultimate_arabic_news", "news", "broken", "loading script only"),
    RejectedSource("arbml/Arabic_News", "news", "works_not_used", "broken one-column structure"),
    RejectedSource("arbml/arabic_100k_reviews", "review", "unsafe", "no provenance or date"),
    RejectedSource("sciencialab/arabic-papers", "academic", "broken", "gated, 148 PDFs, created 2026"),
    RejectedSource("mkurman/hindawi-journals-2007-2023", "academic", "works_not_used", "English papers"),
    RejectedSource(
        "mittagessen/openiti-2023.1.8 / Shamela sets",
        "academic",
        "works_not_used",
        "classical Arabic (pre-modern register), not modern genres",
    ),
    RejectedSource("drelhaj/Arabic-news-and-management-corpus", "news", "unsafe", "2025 items, no dates"),
    RejectedSource(
        "arbml/Arabic_Literature", "creative", "works_not_used", "OpenITI tokens, one-word-per-line fragments"
    ),
    RejectedSource(
        "alielfilali01/Hindawi-Books-dataset",
        "creative",
        "works_not_used",
        "same Hindawi books as Bayanat-Labs/open-arabic-books but without author/translator "
        "attribution (translations cannot be filtered); CC BY-NC",
    ),
    RejectedSource(
        "SaiedAlshahrani/Arabic_Wikipedia_20230101_nobots",
        "*",
        "works_not_used",
        "Wikipedia skipped (owner decision): 2023 dump, bot stubs and Content-Translation articles",
    ),
    RejectedSource("Rnghazawi-NLP/AR-AES", "essay", "unsafe", "collection date unverified (paper 2024)"),
    RejectedSource(
        "Ahmadsameh8/QalbPreprocessedAndMergedwithPunct",
        "forum_qa",
        "works_not_used",
        "QALB-2014 Al Jazeera comments: tokenized, short; no per-row date",
    ),
    RejectedSource(
        "mohammed-bahumaish/arabic-reddit",
        "forum_qa",
        "works_not_used",
        "gated (manual approval), created 2026; little pre-2022 Arabic Reddit",
    ),
    RejectedSource("Arabic tweet sets (ASTD, ArSAS ...)", "*", "works_not_used", "too short"),
    RejectedSource(
        "FineWeb-2 dialect configs (arz/ary/ars/apc/aeb/acm_Arab)",
        "*",
        "works_not_used",
        "MSA only (owner decision); usable for a separate dialect slice later",
    ),
)


def register_arabic() -> None:
    """Join the Arabic sources to ``sources.SOURCES`` / ``REJECTED`` (idempotent)."""
    from humanizer_eval.pool import sources as _src

    if not any(s.id == AR_SOURCES[0].id for s in _src.SOURCES):
        _src.SOURCES = _src.SOURCES + AR_SOURCES
        _src.REJECTED = _src.REJECTED + AR_REJECTED


register_arabic()
