"""FineWeb-2 ``arb_Arab`` (MSA web crawl) for the Arabic pool: URL classification, the MT/translation
blocklist and the one-pass *prescan* (design 08, report 15 section 1).

FineWeb-2 has 62 M Arabic pages in 25 parquet files of ~4.8 GB; the genre slices we need (forums, Q&A,
model essays, stories, about-us pages, journals ...) are a few percent of it and spread over every file.
Streaming the whole config once per source would read ~100 GB ten times, so a prescan reads it **once**:
for every row group it reads ``url``/``date``/``id`` first, keeps rows crawled before 2022-01-01 whose
decoded URL falls in a bucket, and only then reads their ``text``. Each bucket goes to
``<prescan_dir>/<bucket>.jsonl`` (``{"id", "url", "date", "text"}``; text cut to ``MAX_TEXT_CHARS``),
ordered by ``sha256(id)`` so any prefix is a uniform sample over all crawl dumps.

Every URL rule works on the *decoded* URL (Arabic slugs are percent-encoded in the crawl). Rows of
blocked hosts/paths (machine-translated travel and product pages, UN/NGO and multinational sites that
publish translations, explicit translation sections) never enter a bucket.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlsplit

FINEWEB_ID = "HuggingFaceFW/fineweb-2"
FINEWEB_CONFIG = "arb_Arab"
FINEWEB_FILES: tuple[str, ...] = tuple(
    f"data/arb_Arab/train/{i:03d}_{j:05d}.parquet" for i in range(5) for j in range(5)
)
CUTOFF_DATE = "2022-01-01"  # ISO strings compare like dates: ``date < CUTOFF_DATE``
MAX_TEXT_CHARS = 20_000  # a candidate is at most a 500-word prefix (~3 k chars); keep headroom for chrome


# --------------------------------------------------------------------------- URLs
def decode_url(url: str) -> str:
    """Percent-decoded URL (twice when the crawl double-encoded it); invalid bytes become U+FFFD."""
    s = unquote(url or "", errors="replace")
    if "%D8" in s or "%d8" in s or "%D9" in s or "%d9" in s:
        s = unquote(s, errors="replace")
    return s


def url_host(url: str) -> str:
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return ""
    return re.sub(r"^(?:www\d?|m|mobile|amp)\.", "", host.lower())


def _host_re(names: str) -> re.Pattern[str]:
    alts = "|".join(re.escape(n) for n in names.split())
    return re.compile(rf"(?:^|\.)(?:{alts})$")


#: machine-translated or localized-template pages (verified MT leftovers on TripAdvisor, report 15)
MT_HOSTS = _host_re(
    """
    tripadvisor.com tripadvisor.com.eg tripadvisor.ae tripadvisor.co.uk ar.tripadvisor.com hotels.com
    booking.com agoda.com expedia.com trivago.com trivago.ae starwoodhotels.com marriott.com hilton.com
    ihg.com accorhotels.com kayak.com skyscanner.net airbnb.com hostelworld.com wego.com almosafer.com
    aliexpress.com alibaba.com amazon.com amazon.ae amazon.sa ebay.com wish.com banggood.com gearbest.com
    souq.com noon.com jumia.com.eg jumia.ma shein.com namshi.com ounass.ae
    wikihow.com jw.org churchofjesuschrist.org lds.org goarch.org biblegateway.com bible.com
    nasainarabic.net rewayat.club kolnovel.com ted.com coursera.org khanacademy.org duolingo.com
    """
)
#: inter-governmental, foreign-government, NGO and multinational sites: their Arabic pages are
#: (mostly) official translations of English/French originals (as ``.gov``/``un.org`` in the English C4)
INTL_HOSTS = _host_re(
    """
    un.org unicef.org who.int fao.org wfp.org unhcr.org undp.org unesco.org ilo.org ohchr.org unfpa.org
    unwomen.org unido.org unep.org unodc.org iaea.org wipo.int wto.org itu.int imo.org icao.int
    worldbank.org albankaldawli.org imf.org ifc.org oecd.org europa.eu nato.int osce.org icrc.org ifrc.org
    amnesty.org hrw.org msf.org oxfam.org savethechildren.org care.org mercycorps.org rescue.org
    usembassy.gov state.gov usaid.gov gov.uk britishcouncil.org fco.gov.uk diplomatie.gouv.fr
    bbc.com bbc.co.uk cnn.com rt.com france24.com dw.com euronews.com sputniknews.com sputnikarabic.ae
    voanews.com independentarabia.com huffpostarabi.com arabic.cnn.com swissinfo.ch mc-doualiya.com
    emirates.com etihad.com qatarairways.com flydubai.com turkishairlines.com lufthansa.com
    microsoft.com apple.com google.com samsung.com nokia.com huawei.com lg.com sony.com hp.com dell.com
    lenovo.com ibm.com oracle.com cisco.com intel.com adobe.com visa.com mastercard.com hsbc.com citi.com
    citibank.com shell.com bp.com totalenergies.com nestle.com unilever.com pg.com ikea.com philips.com
    siemens.com bosch.com toyota.com nissan.com hyundai.com kia.com bmw.com mercedes-benz.com
    coca-cola.com pepsico.com mcdonalds.com kfc.com nivea.com loreal.com pampers.com
    kaspersky.com avast.com norton.com mozilla.org wordreference.com reverso.net
    wikipedia.org wikimedia.org wikibooks.org wikisource.org wikiquote.org wiktionary.org
    """
)
# Google's own pages are translations, but Ejabat (2008-2015, user Q&A in Arabic) is native
_NATIVE_SUBDOMAINS = re.compile(r"(?:^|\.)ejabat\.google\.com$")
#: explicit translation sections / translator sites (sasapost ``/translation/``, tarjama sites)
TRANSLATION_PATH = re.compile(
    r"/translations?/|/translated/|tarjama|tarjma|motarjam|mutarjam|mutarjim|translate|/ترجمات?/"
    r"|مترجم|ترجمة-|ترجمه-",
    re.IGNORECASE,
)
#: localized support/documentation subdomains (translated product manuals)
_SUPPORT_HOST = re.compile(r"^(?:support|help|docs|developer|developers|kb|helpcenter|apps)\.")


def blocked_reason(url: str) -> str | None:
    """Why a (decoded) URL can never give a native human Arabic text, or None."""
    host = url_host(url)
    if not host:
        return "no_host"
    if MT_HOSTS.search(host):
        return "mt_host"
    if INTL_HOSTS.search(host) and not _NATIVE_SUBDOMAINS.search(host):
        return "intl_host"
    if _SUPPORT_HOST.search(host):
        return "support_host"
    if TRANSLATION_PATH.search(url):
        return "translation_path"
    return None


# --------------------------------------------------------------------------- buckets
_A = r"(?<![ء-ي])"  # an Arabic slug keyword must start a word (``البحث-عن`` is "searching for")
_SEP = r"[-_ +]"
BUCKET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Q&A first: their hosts also carry forums/articles
    ("ejabat", re.compile(r"ejabat\.google\.com/ejabat/thread")),
    (
        "fatwa",
        re.compile(
            r"islamweb\.net/.*(?:fatwa|consult)|fatwa\.islamweb|islamqa\.info/ar/answers"
            r"|islamqa\.info/ar/\d|binbaz\.org\.sa/fatwas|alifta\.gov\.sa|dorar\.net/fatawa"
            r"|ar\.islamway\.net/fatwa",
            re.I,
        ),
    ),
    (
        "medical_qa",
        re.compile(
            r"altibbi\.com/اسئلة-طبية|altibbi\.com/questions|webteb\.com/.*(?:question|qa)|consult\.islamweb",
            re.I,
        ),
    ),
    (
        "qa_site",
        re.compile(
            _A
            + r"(?:سؤال"
            + _SEP
            + r"و"
            + _SEP
            + r"جواب|اجابة"
            + _SEP
            + r"سؤال|إجابة"
            + _SEP
            + r"سؤال|حل"
            + _SEP
            + r"سؤال)|/questions?/\d|/ask/|ejaaba\.com|ar\.answers\.com|mawdoo3\.com/ask"
        ),
    ),
    # school-essay-like pages ("موضوع تعبير عن ..."), essay sites
    (
        "essay_slug",
        re.compile(
            _A
            + r"(?:موضوع"
            + _SEP
            + r"تعبير|تعبير"
            + _SEP
            + r"عن|موضوع"
            + _SEP
            + r"عن|مقال"
            + _SEP
            + r"عن|بحث"
            + _SEP
            + r"عن|[اإ]نشاء"
            + _SEP
            + r"عن|مقالة"
            + _SEP
            + r"عن|موضوع"
            + _SEP
            + r"[اإ]نشاء)|kalamalyom\.com"
        ),
    ),
    (
        "creative_slug",
        re.compile(
            _A
            + r"(?:قص[ةه]"
            + _SEP
            + r"قصير[ةه]|قصص"
            + _SEP
            + r"قصير[ةه]|[أا]قصوص[ةه]|خاطر[ةه]|خواطر|نصوص"
            + _SEP
            + r"[أا]دبي[ةه]|نص"
            + _SEP
            + r"[أا]دبي|قصيد[ةه]"
            + _SEP
            + r"نثري[ةه]|نثري[ةه])|diwanalarab\.com|aklaam\.net|qissa|qesas|qisas|kisas"
        ),
    ),
    (
        "forum",
        re.compile(
            r"showthread|/vb/|vb\.|/t\d+-|-topic|viewtopic|/threads?/|forum|montada|muntada|/vb\d"
            r"|ahlamontada|yoo7\.com|forumarabia|own0\.com|hooxs\.com|startimes\.com/\?t=|/f\d+/"
            r"|/showpost|منتدى|منتديات",
            re.I,
        ),
    ),
    # business: company pages, press releases, market announcements
    (
        "about",
        re.compile(
            _A
            + r"(?:من"
            + _SEP
            + r"نحن|عن"
            + _SEP
            + r"الشركة|نبذة"
            + _SEP
            + r"عن|عن"
            + _SEP
            + r"المؤسسة|من"
            + _SEP
            + r"نحن|رؤيتنا|خدماتنا|منتجاتنا)|/about(?:[-_]?us)?(?:/|\.\w+)?$|/about[-_]|/who-we-are"
            r"|/our-company|/company-profile|/our-story|/our-services|/aboutus",
            re.I,
        ),
    ),
    (
        "press",
        re.compile(
            _A
            + r"(?:بيان"
            + _SEP
            + r"صحفي|المركز"
            + _SEP
            + r"الإعلامي|بيانات"
            + _SEP
            + r"صحفية)|press[-_]?releases?|/newsroom|/media[-_]?cent(?:er|re)|/news[-_]?releases?|/pressroom",
            re.I,
        ),
    ),
    (
        "market",
        re.compile(
            r"argaam\.com/ar/article|mubasher\.info/news|zawya\.com/ar/|aleqt\.com|alborsanews\.com"
            r"|amwalalghad\.com|cnbcarabia\.com|tadawul\.com\.sa|alrroya\.com",
            re.I,
        ),
    ),
    # academic: research/journal/university pages
    (
        "academic",
        re.compile(
            r"(?<!majles\.)alukah\.net/(?:library|web|social|literature_language|culture|sharia)/"
            r"|/article/view/|/index\.php/[^/]+/article|/ojs/|journals?\.|/journal/|asjp\.cerist"
            r"|iasj\.net|ajsrp\.com|search\.mandumah|platform\.almanhal|kutub\.info|(?:\.edu"
            r"|\.ac)\.(?:sa|eg|jo|iq|ps|ly|om|kw|ae|lb|sy|ye|sd|qa|bh|ma|dz|tn)$|\.edu\.(?:sa|eg|jo"
            r"|iq|ps|ly|om|kw|ae|lb|sy|ye|sd|qa|bh|ma|dz|tn)/|\.ac\.(?:ae|ma|jo)/|univ-[a-z]+\.dz|"
            + _A
            + r"(?:رسال[ةه]"
            + _SEP
            + r"ماجستير|[أا]طروح[ةه]|دراس[ةه]"
            + _SEP
            + r"(?:تحليلي[ةه]|ميداني[ةه]|مقارن[ةه])|بحث"
            + _SEP
            + r"علمي|ورق[ةه]"
            + _SEP
            + r"بحثي[ةه])",
            re.I,
        ),
    ),
    # opinion columns: argumentative essay proxy
    (
        "opinion",
        re.compile(
            r"/opinions?/|/views/|/columns?/|/columnists?/|/kottab/|/writers?/|/maqalat|/maqal"
            r"|/articles?-opinion|/opinion-|blogs\.aljazeera\.net|/مقالات|/الرأي|/مقال-"
            r"|/كتاب-و-آراء|/آراء|/اراء",
            re.I,
        ),
    ),
    # magazines and blogs
    (
        "magazine",
        re.compile(
            r"(?:^|\.)(?:arageek\.com|noonpost\.com|noonpost\.org|ida2at\.com|sasapost\.com"
            r"|mawdoo3\.com|almrsal\.com|ts3a\.com|hellooha\.com|thaqfya\.com|ultrasawt\.com"
            r"|alaraby\.co\.uk/blogs|raseef22\.net|manshoor\.com|maaal\.com|mominoun\.com"
            r"|hekmah\.org|tabayyun\.com|almasalah\.com|almrsal\.com|mosoah\.com|sotor\.com"
            r"|e3arabi\.com|thaqafnafsak\.com|mhtwyat\.com|hyatoky\.com|kalamalyom\.com)$",
            re.I,
        ),
    ),
    (
        "blog",
        re.compile(
            r"blogspot\.|wordpress\.com|/blog/|/blogs?/|blog\.|maktoobblog|tumblr\.com|medium\.com/@", re.I
        ),
    ),
)
BUCKETS: tuple[str, ...] = tuple(b for b, _ in BUCKET_RULES)
_HOST_BUCKETS = frozenset({"magazine"})


_ARAB_CCTLD = re.compile(r"\.(?:sa|ae|eg|ma|dz|tn|jo|kw|qa|bh|om|iq|sy|lb|ps|ly|sd|ye|mr)$")
_LOCALIZED_PATH = re.compile(r"^https?://[^/]+/(?:[a-z]{2}/)?ar(?:-[a-z]{2})?/", re.I)


def localized_page(url: str) -> bool:
    """A page under ``/ar/`` of a site outside the Arab ccTLDs: the Arabic edition of a site written in
    another language first (multinationals, NGOs, airlines) -- a strong translation signal for company and
    press pages."""
    return bool(_LOCALIZED_PATH.search(url)) and not _ARAB_CCTLD.search(url_host(url))


def classify_url(url: str) -> str | None:
    """Prescan bucket of a raw crawl URL (decoded here), or None (not a target page, or blocked)."""
    u = decode_url(url)
    if blocked_reason(u) is not None:
        return None
    host = url_host(u)
    for bucket, pat in BUCKET_RULES:
        target = host if bucket in _HOST_BUCKETS else u
        if pat.search(target):
            if bucket in ("about", "press") and localized_page(u):
                return None
            return bucket
    return None


#: share of the matching rows kept per bucket (``sha256(id)`` sampling): the big buckets are thinned so a
#: prescan stays at a few GB; the rare ones are kept whole
BUCKET_KEEP_PERMILLE: dict[str, int] = {
    "forum": 250,
    "opinion": 300,
    "blog": 400,
    "magazine": 700,
    "medical_qa": 700,
}


def keep_row(bucket: str, row_id: str) -> bool:
    keep = BUCKET_KEEP_PERMILLE.get(bucket, 1000)
    if keep >= 1000:
        return True
    return int(hashlib.sha256(row_id.encode("utf-8")).hexdigest()[:8], 16) % 1000 < keep


# --------------------------------------------------------------------------- prescan
@dataclass
class PrescanReport:
    file: str
    row_groups: int = 0
    rows: int = 0
    rows_pre2022: int = 0
    kept: Counter = field(default_factory=Counter)
    blocked: Counter = field(default_factory=Counter)
    elapsed_s: float = 0.0
    error: str = ""


def prescan_file(path_in_repo: str, out_dir: str, token: str | None = None) -> PrescanReport:
    """Scan one FineWeb-2 parquet file; write ``<out_dir>/parts/<bucket>.<file>.jsonl``."""
    import time

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    from humanizer_eval.pool.revisions import hf_path

    t0 = time.time()
    name = Path(path_in_repo).stem
    rep = PrescanReport(file=name)
    parts = Path(out_dir) / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    done = parts / f"{name}.done.json"
    if done.exists():
        return PrescanReport(**{**json.loads(done.read_text()), "kept": Counter(), "blocked": Counter()})
    outs = {b: (parts / f"{b}.{name}.jsonl").open("w", encoding="utf-8") for b in BUCKETS}
    try:
        fs = HfFileSystem(token=token)
        with fs.open(f"{hf_path(FINEWEB_ID)}/{path_in_repo}", "rb", block_size=64 * 2**20) as fh:
            pf = pq.ParquetFile(fh)
            for rg in range(pf.metadata.num_row_groups):
                meta = pf.read_row_group(rg, columns=["id", "url", "date"]).to_pydict()
                rep.row_groups += 1
                rep.rows += len(meta["id"])
                picks: list[tuple[int, str]] = []
                for i, (rid, url, date) in enumerate(zip(meta["id"], meta["url"], meta["date"], strict=True)):
                    if not date or date >= CUTOFF_DATE:
                        continue
                    rep.rows_pre2022 += 1
                    u = decode_url(url)
                    why = blocked_reason(u)
                    if why:
                        rep.blocked[why] += 1
                        continue
                    b = classify_url(url)
                    if b and keep_row(b, rid):
                        picks.append((i, b))
                if not picks:
                    continue
                texts = pf.read_row_group(rg, columns=["text"]).column(0)
                for i, b in picks:
                    rec = {
                        "id": meta["id"][i],
                        "url": meta["url"][i],
                        "date": meta["date"][i],
                        "text": str(texts[i].as_py() or "")[:MAX_TEXT_CHARS],
                    }
                    outs[b].write(json.dumps(rec, ensure_ascii=False) + "\n")
                    rep.kept[b] += 1
    except Exception as e:  # reported; a rerun resumes from the files not marked done
        rep.error = f"{type(e).__name__}: {e}"[:500]
    finally:
        for f in outs.values():
            f.close()
    rep.elapsed_s = round(time.time() - t0, 1)
    if not rep.error:
        done.write_text(json.dumps({**rep.__dict__, "kept": dict(rep.kept), "blocked": dict(rep.blocked)}))
    return rep


def merge_parts(out_dir: str | Path, buckets: tuple[str, ...] = BUCKETS) -> dict[str, int]:
    """Merge every bucket's part files into ``<bucket>.jsonl`` ordered by ``sha256(id)``."""
    out = Path(out_dir)
    counts: dict[str, int] = {}
    for b in buckets:
        lines: list[tuple[bytes, str]] = []
        for p in sorted((out / "parts").glob(f"{b}.*.jsonl")):
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rid = json.loads(line)["id"]
                        lines.append((hashlib.sha256(rid.encode("utf-8")).digest(), line))
        lines.sort(key=lambda x: x[0])
        with (out / f"{b}.jsonl").open("w", encoding="utf-8") as f:
            for _, line in lines:
                f.write(line if line.endswith("\n") else line + "\n")
        counts[b] = len(lines)
    (out / "buckets.json").write_text(json.dumps(counts, indent=2))
    return counts


# --------------------------------------------------------------------------- content prescan
# The URL prescan finds scholarly prose only on journal/university hosts (~3 k usable texts); abstracts,
# theses and papers are reposted on every kind of site. The *content* prescan reads the text of every
# pre-2022 row once and keeps two buckets by what the text looks like (filtering happens in the sources):
#   * ``academic_text``: an abstract or a research paper -- an abstract heading or abstract sentence
#     ("هدفت الدراسة", "يهدف البحث", "عينة الدراسة" ...), or research vocabulary plus citations
#     ``(الكاتب، 2010)`` / section headings (مقدمة، الإطار النظري، الدراسات السابقة، المراجع);
#   * ``narrative_text``: long narrative prose (short stories): dialogue (``«»``, quotes, dash lines),
#     past-tense narrative verbs (قال، قالت، نظر، ابتسم ...), few headings and links.
# Each row costs a few substring tests; regexes run only on rows that pass them.
CONTENT_BUCKETS: tuple[str, ...] = ("academic_text", "narrative_text")

_ACAD_PREFILTER = ("الدراس", "البحث", "الباحث", "المراجع", "المصادر", "ملخص", "مستخلص")
_ABSTRACT_SENT = re.compile(
    r"(?:هدفت|تهدف|يهدف|هدف|يسعى|تسعى|يتناول|تتناول) (?:هذه |هذا )?(?:الدراس[ةه]|البحث|الورق[ةه]|المقال[ةه]?"
    r"|الرسال[ةه]|الأطروح[ةه])|مشكل[ةه] (?:الدراس[ةه]|البحث)|عين[ةه] (?:الدراس[ةه]|البحث)"
    r"|(?:منهج|فرضيات|فروض|[أا]سئل[ةه]|نتائج|توصيات) (?:الدراس[ةه]|البحث)"
    r"|(?:توصلت|خلصت) (?:الدراس[ةه]|الباحث)"
)
_ABSTRACT_HEADING = re.compile(r"^[\s\-–—•*:]*(?:ال)?(?:مستخلص|ملخص)(?:\s\S+){0,3}\s*[:：.]?\s*$", re.M)
_SECTION_HEADING = re.compile(
    r"^[\s\-–—•*:0-9٠-٩.)(]*(?:ال)?(?:مقدم[ةه]|تمهيد|الإطار النظري|الاطار النظري|الدراسات السابق[ةه]"
    r"|منهج(?:ي[ةه])? (?:الدراس[ةه]|البحث)|النتائج|الخاتم[ةه]|التوصيات|المراجع|المصادر والمراجع"
    r"|قائم[ةه] المراجع|الهوامش)\s*[:：]?\s*$",
    re.M,
)
#: an author-year citation: ``(الكيلاني، 1990)``, ``(عبيدات وآخرون، 2005: 34)``, ``(Smith, 2001)``
_CITATION = re.compile(r"\([^()\n]{2,60}[،,]\s?(?:19|20)\d\d[^()\n]{0,15}\)")
_RESEARCH_WORDS = (
    "الدراسة",
    "البحث",
    "الباحث",
    "النتائج",
    "الفرضية",
    "العينة",
    "المنهج",
    "الإحصائية",
    "المتغيرات",
    "الإطار النظري",
    "الدراسات السابقة",
    "التحليل",
    "الإشكالية",
    "دلالة إحصائية",
    "الاستبانة",
    "المفاهيم",
)

_NARR_PREFILTER = ("قال", "نظر", "ابتسم", "ضحك")
_NARR_VERB = re.compile(
    r"(?<![ء-ي])[وف]?(?:قال|قالت|نظر|نظرت|ابتسم|ابتسمت|صرخ|صرخت|همس|همست|ضحك|ضحكت|أجاب|أجابت|سألت|سأل"
    r"|التفت|التفتت|تنهد|تنهدت|ردت|مشى|مشت|جلس|جلست|وقف|وقفت|عاد|عادت|بكى|بكت|أحس|أحست|شعر|شعرت)(?![ء-ي])"
)
_DIALOGUE = re.compile(r"«[^»\n]{2,200}»|\"[^\"\n]{2,200}\"|“[^”\n]{2,200}”|^\s*[-–—]\s?[ء-ي]", re.M)
_LINKISH = re.compile(r"https?://|www\.|@")
#: news and religious-sermon wording (a news item or a hadith quotes speech too)
_NEWSY = re.compile(
    r"وكال[ةه]|صحيف[ةه]|[أا]علنت|[أا]فاد|رويترز|مراسل|بيان|رضي الله عنه|صلى الله عليه|رواه|قال تعالى"
)


def content_bucket(text: str) -> str | None:
    """Content prescan bucket of a page text: ``academic_text``, ``narrative_text`` or None."""
    if not text or len(text) < 1000:
        return None
    head = text[:12000]
    if sum(1 for s in _ACAD_PREFILTER if s in head) >= 2:
        if _ABSTRACT_SENT.search(head) or _ABSTRACT_HEADING.search(head):
            return "academic_text"
        vocab = sum(1 for w in _RESEARCH_WORDS if w in head)
        if vocab >= 6 and (len(_CITATION.findall(head)) >= 3 or len(_SECTION_HEADING.findall(head)) >= 2):
            return "academic_text"
    if (
        any(s in head for s in _NARR_PREFILTER)
        and len(head.split()) >= 400
        and len(_NARR_VERB.findall(head)) >= max(8, len(head.split()) // 100)
        and len(_DIALOGUE.findall(head)) >= 5
        and len(_LINKISH.findall(head)) <= 2
        and len(_NEWSY.findall(head)) <= 1
        and sum(c.isdigit() for c in head) < len(head) / 150
    ):
        lines = [ln for ln in head.split("\n") if ln.strip()]
        short = sum(1 for ln in lines if len(ln.split()) <= 5 and not _DIALOGUE.search(ln))
        if short <= max(3, len(lines) // 4):
            return "narrative_text"
    return None


def prescan_content_file(path_in_repo: str, out_dir: str, token: str | None = None) -> PrescanReport:
    """Content prescan of one FineWeb-2 parquet file -> ``<out_dir>/parts/<bucket>.<file>.jsonl``; a file
    marked done is skipped (resumable). Same date and blocklist rules as ``prescan_file``."""
    import time

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    from humanizer_eval.pool.revisions import hf_path

    t0 = time.time()
    name = Path(path_in_repo).stem
    rep = PrescanReport(file=name)
    parts = Path(out_dir) / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    done = parts / f"{name}.done.json"
    if done.exists():
        return PrescanReport(**{**json.loads(done.read_text()), "kept": Counter(), "blocked": Counter()})
    outs = {b: (parts / f"{b}.{name}.jsonl").open("w", encoding="utf-8") for b in CONTENT_BUCKETS}
    try:
        fs = HfFileSystem(token=token)
        with fs.open(f"{hf_path(FINEWEB_ID)}/{path_in_repo}", "rb", block_size=64 * 2**20) as fh:
            pf = pq.ParquetFile(fh)
            for rg in range(pf.metadata.num_row_groups):
                tab = pf.read_row_group(rg, columns=["id", "url", "date", "text"]).to_pydict()
                rep.row_groups += 1
                rep.rows += len(tab["id"])
                for rid, url, date, text in zip(tab["id"], tab["url"], tab["date"], tab["text"], strict=True):
                    if not date or date >= CUTOFF_DATE:
                        continue
                    rep.rows_pre2022 += 1
                    b = content_bucket(text or "")
                    if b is None:
                        continue
                    why = blocked_reason(decode_url(url))
                    if why:
                        rep.blocked[why] += 1
                        continue
                    rec = {"id": rid, "url": url, "date": date, "text": str(text)[:MAX_TEXT_CHARS]}
                    outs[b].write(json.dumps(rec, ensure_ascii=False) + "\n")
                    rep.kept[b] += 1
                for f in outs.values():
                    f.flush()
                if rep.row_groups % 20 == 0:
                    print(f"  {name} rg={rep.row_groups} rows={rep.rows} kept={dict(rep.kept)}", flush=True)
    except Exception as e:  # reported; a rerun resumes from the files not marked done
        rep.error = f"{type(e).__name__}: {e}"[:500]
    finally:
        for f in outs.values():
            f.close()
    rep.elapsed_s = round(time.time() - t0, 1)
    if not rep.error:
        done.write_text(json.dumps({**rep.__dict__, "kept": dict(rep.kept), "blocked": dict(rep.blocked)}))
    return rep
