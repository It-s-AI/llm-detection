"""Extra Arabic prescan buckets (report 16, "Native sources, 2026-12-11"): sources that are not FineWeb-2 rows
or plain HF datasets, written once as JSON lines that ``build_pool_ar.py build`` reads like a prescan bucket
(``<prescan>/../prescan-extra/<name>.jsonl``, fields ``id``, ``text``, ``date``, ``url``).

The subset rules are the ones the blind translation review of 2026-12-11 was run on (200 texts per source,
<= 3% confirmed translations):

* ``hespress``: Darija/hespress_all_not_darija_only_151k (Moroccan site Hespress), local sections, a Moroccan
  place in the lead, no wire/foreign-outlet credit, no year >= 2022 mentioned.
* ``saudinewsnet``: SaudiNewsNet (14 Saudi papers, 2015-07-21..08-11; github.com/parallelfold/SaudiNewsNet):
  bylines filed from a Saudi city by staff (no agency), or Al-Watan's local/opinion sections; no wire credit.
* ``kalimat_econ``: drelhaj/KALIMAT (Omani daily Alwatan, 2004), economy desk, >= 2 Omani markers, no wire
  credit, no foreign dateline.
* ``openalex_{kuwait,egypt,iraq}``: Arabic abstracts (OpenAlex ``language == 'ar'``, year < 2022) of Kuwait
  University journals (DOI 10.34120), Egyptian university journals on EKB (10.21608) and Iraqi journals;
  headers, section labels and keyword lines removed.
* ``arstories``: arbml/Arabic_Stories_Corpus (stories by named Gulf/Arab writers), passages of 150-350 words,
  <= 12 per story, no translator credit.
* ``hindawi_novels``: Hindawi original novels (Bayanat-Labs/open-arabic-books) by an allowlist of authors of
  original Arabic fiction; one passage per chapter, not the chapter's opening.

Usage: ``uv run python scripts/prescan_ar_extra.py --out var/pool-ar-v1/prescan-extra --hespress DIR
--saudi DIR --kalimat FILE --openalex FILE`` (local copies of the raw downloads; see each function).
"""

from __future__ import annotations

import argparse
import collections
import glob
import html
import json
import random
import re
from pathlib import Path

WIRE = re.compile(
    r"رويترز|فرانس برس|فرانس بريس|أ ف ب|ا ف ب|أ\.ف\.ب|د ب أ|د\.ب\.أ|وكالة الأنباء الفرنسية|الألمانية للأنباء"
    r"|أسوشيتد|اسوشيتد|أسوشييتد|الأناضول|شينخوا|سبوتنيك|بي بي سي|سي إن إن|يو بي آي|إفي|يونايتد برس"
    r"|نيويورك تايمز|واشنطن بوست|وول ستريت|الغارديان|غارديان|التايمز|لوموند|لوفيغارو|الباييس|إل باييس"
    r"|ترجمة|مترجم|وكالات|بحسب الفرنسية|بحسب الألمانية"
    r"|(?:صحيفة|جريدة|موقع|مجلة|وكالة)\s+[«\"“]?[^\s»\"”]+(?:\s+[^\s»\"”]+)?[»\"”]?\s+(?:الإسبانية|الاسبانية"
    r"|الفرنسية|الأمريكية|الأميركية|البريطانية|الألمانية|الإيطالية|الروسية|الإسباني|الفرنسي|الأمريكي|الأميركي"
    r"|البريطاني|الألماني|الإيطالي|الروسي|الدولية)"
)
YEAR_LATE = re.compile(r"\b20(?:2[2-9]|[3-9]\d)\b")
SENT_END = re.compile(r"[.!?؟…][\"»”)]*$")


def write(out: Path, name: str, rows: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name:18} {len(rows)}")


def hespress(src: str) -> list[dict]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    keep = {"Regions", "Society", "Policy", "Events", "Sport", "Culture", "Business", "Tamazight"}
    mor = re.compile(
        r"مغرب|المملكة|الرباط|الدار البيضاء|البيضاء|فاس|مراكش|طنجة|أكادير|اكادير|مكناس|وجدة|تطوان|القنيطرة"
        r"|الناظور|العيون|الحسيمة|آسفي|الجديدة|بني ملال|تازة|سلا|الصويرة|ورزازات|الرشيدية|خريبكة|سطات|العرائش"
        r"|إقليم|جهة"
    )
    rows = pa.concat_tables([pq.read_table(f) for f in sorted(glob.glob(f"{src}/*.parquet"))]).to_pylist()
    out = []
    for i, r in enumerate(rows):
        b = (r["Body"] or "").strip()
        if r["Category"] not in keep or WIRE.search(b) or YEAR_LATE.search(b) or not mor.search(b[:1500]):
            continue
        out.append({"id": f"hespress-{i}", "text": b, "date": "", "url": f"hespress:{r['Category']}"})
    return out


def saudinewsnet(src: str) -> list[dict]:
    agency = re.compile(
        r"واس|رويترز|ف ب|د ب أ|وكالات|أ ش أ|ش أ|الأناضول|أونلاين|متابعة|يو بي آي|كونا|وام|بنا|قنا|الإلكتروني"
        r"|الالكتروني|الإلكترونية|أ\.ف\.ب|وكالة|لندن|واشنطن|باريس|بيروت|القاهرة|دبي|عمان|بغداد|دمشق|صنعاء|عدن"
        r"|غزة|القدس|رام الله|أنقرة|اسطنبول|إسطنبول|طهران|موسكو|بروكسل|جنيف|نيويورك|برلين"
    )
    ksa = re.compile(
        r"الرياض|جدة|مكة|المدينة المنورة|الدمام|الخبر|الظهران|الأحساء|الاحساء|القطيف|أبها|ابها|تبوك|حائل|بريدة"
        r"|القصيم|جازان|جيزان|نجران|الباحة|الطائف|ينبع|عرعر|سكاكا|الجوف|خميس مشيط|الجبيل|حفر الباطن|عنيزة"
        r"|القريات|بيشة|محايل|صبيا|المجمعة|الخرج|الدوادمي|رابغ|القنفذة|الليث|الشرقية|المحليات|الرس|شرورة"
        r"|الدرعية|سيهات|صفوى|تاروت|بقيق|العلا|الوجه|أملج|المخواة|بلجرشي|النماص|سراة عبيدة|ظهران الجنوب"
        r"|رجال ألمع|فرسان|الزلفي|شقراء|وادي الدواسر|الأفلاج|المذنب|البكيرية|الخفجي|النعيرية|رفحاء|طريف|تيماء"
        r"|ضباء|حقل"
    )
    alwatan_ok = {"Articles", "Local", "Nation", "Culture", "Citizen_Journalist", "Discussion"}
    out = []
    for f in sorted(glob.glob(f"{src}/*.json")):
        for i, r in enumerate(json.loads(Path(f).read_text(encoding="utf-8"))):
            a, c = (r["author"] or "").strip(), (r["content"] or "").strip()
            sec = r["url"].split("/")[3] if r["url"].count("/") >= 3 else ""
            local = a and not agency.search(a) and ksa.search(a)
            watan = r["source"] == "alwatan" and sec in alwatan_ok and not agency.search(a)
            if not (local or watan) or WIRE.search(c):
                continue
            paras = [p.strip() for p in re.split(r"\n+", c) if p.strip()]
            if paras and len(paras[0].split()) < 8:  # a stray dateline/heading line
                paras = paras[1:]
            out.append(
                {
                    "id": f"saudinewsnet-{Path(f).stem}-{i}",
                    "text": "\n\n".join(paras),
                    "date": str(r.get("date_extracted") or ""),
                    "url": r["url"],
                }
            )
    return out


_KALIMAT_LEAD = re.compile(
    r"^(?:(?:كتب|كتبت|تحقيق|متابعة|تغطية|إعداد|اعداد)\s[^:：]{2,40}[:：]\s*"
    r"|[^:：\s]{2,15}\s?[-–]\s?العمانية\s?[:：]\s*|(?:مسقط|صلالة|صحار|نزوى)\s?[-–:]\s*)+"
)


def kalimat(src: str) -> list[dict]:
    wire = re.compile(
        r"رويترز|ا ف ب|أ ف ب|د ب ا|وكالات|كونا|ا ش ا|يو بي|اسوشيتد|بلومبرغ|بلومبيرغ|داو ?جونز|عواصم"
    )
    local = re.compile(r"السلطنة|مسقط|العماني|عمانية|ريال عماني|صلالة|صحار|نزوى")
    foreign_open = re.compile(
        r"^(لندن|واشنطن|نيويورك|باريس|طوكيو|بكين|برلين|جنيف|فيينا|القاهرة|الرياض|دبي|الكويت|الدوحة|المنامة"
        r"|ابوظبي|أبوظبي|بيروت|عمان|موسكو|سيدني|بروكسل|فرانكفورت|سنغافورة|نيودلهي|هونج|هونغ|دمشق)"
    )
    out = []
    for line in Path(src).read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        if x["category"] not in ("economy", "economyco"):
            continue
        t = re.sub(r"\s+", " ", x["text"].replace("﻿", "")).strip()
        t = _KALIMAT_LEAD.sub("", t)  # byline / agency dateline before the story
        if wire.search(t) or foreign_open.search(t) or len(local.findall(t)) < 2:
            continue
        out.append(
            {"id": "kalimat-" + x["filename"].replace(".txt", ""), "text": t, "date": "2004", "url": ""}
        )
    return out


_KW = re.compile(
    r"^\s*(الكلمات المفتاحية|كلمات مفتاحية|الكلمات الدالة|كلمات دالة|الكلمات المفتاحيّة|مفتاح الكلمات"
    r"|key ?words?)",
    re.I,
)
_HEAD = re.compile(
    r"^\s*(الملخص|ملخص البحث|ملخص الدراسة|ملخص|المستخلص|مستخلص البحث|مستخلص|الخلاصة)\s*[:：\-–]?\s*"
)
_LAB = re.compile(r"^\s*[؀-ۿ]+(?:\s+[؀-ۿ]+){0,2}\s*[:：]\s*")
OA_GROUPS = {
    "openalex_kuwait": {"10.34120"},
    "openalex_egypt": {"10.21608"},
    "openalex_iraq": {"10.31185", "10.33095", "10.25130", "10.31973", "10.36325", "10.36041"},
}


def _oa_clean(a: str) -> str:
    a = html.unescape(re.sub(r"<[^>]+>", " ", a)).replace("\r", "\n")
    out = []
    for ln in a.split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        if _KW.match(ln):
            break
        ln = _LAB.sub("", _HEAD.sub("", ln))
        if ln:
            out.append(ln)
    t = re.sub(r"[ \t]+", " ", " ".join(out)).strip().replace("ک", "ك").replace("ی", "ي")
    t = re.split(r"(?:الكلمات المفتاحية|كلمات مفتاحية|الكلمات الدالة|كلمات دالة)\s*[:：]", t)[0].strip()
    return re.sub(r"\(?\[\d+\]\)?", "", t)


def openalex(src: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = collections.defaultdict(list)
    seen = set()
    for line in Path(src).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        prefix = (r.get("doi") or "").replace("https://doi.org/", "").split("/")[0]
        group = next((g for g, ps in OA_GROUPS.items() if prefix in ps), None)
        if group is None or int(r.get("year") or 9999) >= 2022:
            continue
        t = _oa_clean(r.get("abstract") or "")
        lat, arb = len(re.findall(r"[A-Za-z]", t)), len(re.findall(r"[؀-ۿ]", t))
        if not arb or lat / (lat + arb) >= 0.05 or t[:200] in seen:
            continue
        seen.add(t[:200])
        out[group].append(
            {"id": r["id"].split("/")[-1], "text": t, "date": str(r["year"]), "url": r.get("doi")}
        )
    return out


def _chunks(text: str, lo: int = 150, hi: int = 350, soft: bool = False) -> list[str]:
    words, out, start = re.sub(r"\s+", " ", text.replace("﻿", "")).strip().split(), [], 0
    while start < len(words):
        best = None
        for end in range(start + lo, min(start + hi, len(words)) + 1):
            if SENT_END.search(words[end - 1]):
                best = end
        if best is None and soft:
            for end in range(start + lo, min(start + hi, len(words)) + 1):
                if words[end - 1].endswith(("،", ",")):
                    best = end
        if best is None:
            break
        out.append(" ".join(words[start:best]))
        start = best
    return out


def arstories() -> list[dict]:
    from datasets import load_dataset

    from humanizer_eval.pool.revisions import revision

    rng = random.Random(32)
    out = []
    stories = load_dataset(
        "arbml/Arabic_Stories_Corpus", split="train", revision=revision("arbml/Arabic_Stories_Corpus")
    )
    for i, r in enumerate(stories):
        if "ترجمة" in (r["author"] or ""):
            continue
        cs = _chunks(r["body"], soft=True)
        rng.shuffle(cs)
        cs = [c for c in cs if "ٿ" not in c]  # ف/ك/و lost to one glyph: unrecoverable
        for j, c in enumerate(cs[:12]):
            out.append(
                {
                    "id": f"arstories-{i}-{j}",
                    "text": c,
                    "date": str(r.get("date") or ""),
                    "url": f"{r['author']} | {r['title']}",
                }
            )
    return out


HINDAWI_NOVEL_AUTHORS = frozenset(
    {
        "جُرجي زيدان",
        "علي الجارم",
        "محمد فريد أبو حديد",
        "محمد سعيد العريان",
        "إبراهيم عبد القادر المازني",
        "إبراهيم عبد القادر المازنى",
        "محمد حسين هيكل",
        "الدكتور محمد حسين هيكل",
        "مارون عبود",
        "أحمد رضا حوحو",
        "محمود طاهر حقي",
        "عفيفة كرم",
        "زينب فواز",
        "لبيبة ماضي هاشم",
        "محمد لطفي جمعة",
    }
)


def hindawi_novels() -> list[dict]:
    from datasets import load_dataset

    from humanizer_eval.pool.revisions import revision

    BOOKS_REV = revision("Bayanat-Labs/open-arabic-books")

    rng = random.Random(32)
    keep = {}
    for r in load_dataset("Bayanat-Labs/open-arabic-books", "metadata", split="train", revision=BOOKS_REV):
        if r["is_translation"] or r["original_author"] or "novels" not in (r["categories"] or []):
            continue
        if len(r["authors"] or []) == 1 and r["authors"][0] in HINDAWI_NOVEL_AUTHORS:
            keep[r["book_id"]] = (r["authors"][0], r.get("original_year"))
    out = []
    for r in load_dataset(
        "Bayanat-Labs/open-arabic-books", "chapters", split="train", streaming=True, revision=BOOKS_REV
    ):
        if r["book_id"] not in keep:
            continue
        cs = _chunks(r.get("text") or r.get("text_raw") or "")
        cs = cs[1:] if len(cs) >= 2 else cs  # skip the chapter opening (headings)
        if cs:
            out.append(
                {
                    "id": f"hindawi-novel-{r['chapter_id']}",
                    "text": rng.choice(cs),
                    "date": str(keep[r["book_id"]][1] or ""),
                    "url": r["book_id"],
                }
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hespress", help="dir of the hespress parquet files")
    ap.add_argument("--saudi", help="dir of the SaudiNewsNet daily JSON files")
    ap.add_argument("--kalimat", help="drelhaj/KALIMAT kalimat.jsonl")
    ap.add_argument("--openalex", help="JSON lines of OpenAlex Arabic works (id, doi, year, abstract)")
    ap.add_argument("--only", default="", help="comma-separated bucket names")
    a = ap.parse_args()
    out, only = Path(a.out), set(filter(None, a.only.split(",")))

    def want(n: str) -> bool:
        return not only or n in only

    if a.hespress and want("hespress"):
        write(out, "hespress", hespress(a.hespress))
    if a.saudi and want("saudinewsnet"):
        write(out, "saudinewsnet", saudinewsnet(a.saudi))
    if a.kalimat and want("kalimat_econ"):
        write(out, "kalimat_econ", kalimat(a.kalimat))
    if a.openalex:
        for name, rows in openalex(a.openalex).items():
            if want(name):
                write(out, name, rows)
    if want("arstories"):
        write(out, "arstories", arstories())
    if want("hindawi_novels"):
        write(out, "hindawi_novels", hindawi_novels())


if __name__ == "__main__":
    main()
