# Arabic human pool (pre-2022): source research

Date: 2026-12-08. Read-only research. No repo files were changed, no money was spent and no auth tokens were used.
Method: HF Hub API (`/api/datasets/<id>`), and datasets-server `/splits`, `/first-rows`, `/size`, `/statistics`, `/filter`,
`/rows`. Helper scripts are in this folder (`inspect_ds.py`, `filtcount.py`, `pats*.txt`).

Legend: **[V]** means verified here through the API or the viewer. **[I]** means inferred from the paper, the card or
my own knowledge, and not checked here. Verdicts: ✅ use, 🟡 maybe or second choice, ❌ reject.

---

## 0. TL;DR

1. **Backbone: `HuggingFaceFW/fineweb-2`, config `arb_Arab` (MSA).** [V] It is plain parquet with no script, ODC-BY, and
   not gated. Every row has `dump` (CC-MAIN-YYYY-WW), `date` (the crawl timestamp) and `url`. There are 62.0 M rows in
   total [V]. In the viewer's partial index (2.69 M rows), 73.6% have `dump < CC-MAIN-2022` [V], which gives
   **≈45 M MSA documents crawled before 2022** [extrapolated]. The dialect configs carry the same fields: `arz_Arab`
   0.86 M, `ary_Arab` 2.38 M, `ars_Arab` 0.30 M, `apc_Arab` 70 k, `aeb_Arab` 20 k, `acm_Arab` 7 k [V].
   - Second choice / cross-check: **mC4 `ar`** = `allenai/c4` `multilingual/c4-ar.*.json.gz` [V]. It has per-row
     `timestamp` and `url` [V]. Every row is pre-2021 by construction (crawls up to Aug 2020) [I]. The data is gz jsonl
     and loads with `data_files=`.
2. **News is easy.** Abu El-Khair "1.5 Billion Words" (`MohamedRashad/arabic-billion-words`, 5.2 M articles,
   per-row `date` and `url`, 2000s–2014) [V], plus SANAD/Khaleej (2004–2019).
3. **Reviews are possible but mostly short and dialectal.** LABR (2013) and BRAD (Goodreads) books are the sources.
   Hotel reviews (HARD) exist only off HF. **TripAdvisor Arabic in crawls is machine-translated and must be rejected.**
4. **Hard genres:** academic (paper sections), school essays, homework answers, business_marketing and email_letter.
   No large dated human dataset exists for these. Fallbacks:
   - academic → `DarjaCore/asjp-cerist` (Algerian journal PDFs with a per-row `publication_date`: 7.7 k pre-2022 records)
     and crawl journal/OJS/`alukah` pages;
   - essay → the small learner/AES corpora (ZAEBUC, QALB-L2/ALC, AR-AES ≈ 2–3 k texts in total) plus crawl
     "موضوع تعبير / مقال عن / بحث عن" pages;
   - forum_qa and homework → crawl vBulletin/phpBB forums (very large) and `ejabat.google.com`, islamweb fatwa and altibbi;
   - business → crawl about-us and press-release URL patterns, plus argaam/zawya. The volumes are moderate, and the
     translation risk is high.
5. **The main contamination risk for Arabic is translation, not LLMs.** Before 2022 the Arabic web already held many
   machine-translated pages (TripAdvisor, hotels.com, product and support pages, some Wikipedia) and human-translated
   ones (sasapost `/translation/`, Hindawi books, BBC/CNN Arabic). The pre-2022 cut removes LLM text but not MT, so an
   **MT/translationese filter** is needed: a URL blocklist plus a classifier or heuristics.

---

## 1. Crawls as a backbone

| Source (HF) | Text / date fields | Date evidence | License | Size (ar) | Loads with `datasets>=4`? | MSA / dialect | MT/LLM risk | Verdict |
|---|---|---|---|---|---|---|---|---|
| `HuggingFaceFW/fineweb-2` `arb_Arab` | `text`, `url`, `dump`, `date`, `language_score`, `minhash_cluster_size` [V] | **row**: `date` = CC fetch time, 2013-05 … 2024-04 [V]. Filter `date < 2022-01-01` (or `dump < CC-MAIN-2022`) | ODC-BY (+ CC ToU) | 62.0 M docs, 106 GB parquet, 25 files [V]; ≈45 M pre-2022 [extrapolated] | ✅ parquet, `data/arb_Arab/train/*.parquet`, streaming | GlotLID `arb` = MSA; dialects in separate configs | MT pages present (see §5); no LLM text when date < 2022 | ✅ **backbone** |
| FineWeb-2 dialect configs `arz/ary/ars/apc/aeb/acm_Arab` | same [V] | same | same | 0.86 M / 2.38 M / 0.30 M / 70 k / 20 k / 7 k [V] | ✅ | dialect (Egyptian, Moroccan, Najdi, Levantine, Tunisian, Iraqi) | same | 🟡 for a separate dialect slice only |
| `allenai/c4` mC4 `ar` (`multilingual/c4-ar.tfrecord-*-of-01024.json.gz`) | `text`, `timestamp`, `url` [V] (e.g. 2017-07, 2018-06, 2018-11) | **row** `timestamp`; mC4 used the CC dumps up to 2020-08 [I] | ODC-BY | ≈53 M pages / 57 B tokens per the mC4 paper [I]; ≥918 shard files seen in the listing [V] | ✅ json.gz with `data_files=` (no script in `allenai/c4`) [V] | MSA + some dialect (CLD3 `ar`) | same as above, plus weaker cleaning (boilerplate lines) | 🟡 second backbone / for dedup or cross-check |
| `uonlp/CulturaX` `ar/*.parquet` | `text`, `timestamp`, `url`, `source` (mC4 / OSCAR) [I from the card/paper; gated] | row `timestamp`, but the OSCAR 22.01/23.01 parts are 2022–2023 crawls, so it must be filtered | mixed (mC4 ODC-BY, OSCAR CC0) | ≈74 B tokens ar [I] | 🟡 parquet exists alongside a loading script → `data_files="ar/*.parquet"` works; gated (auto-accept) [V] | MSA + dialect | same | 🟡 redundant with mC4 + FineWeb-2 |
| `oscar-corpus/OSCAR-2109` | `packaged/ar/ar.txt.gz` + `ar_meta.jsonl.gz` (WARC headers incl. date) [V files; I fields] | CC Feb/Mar 2021, all pre-2022 [I] | CC0 (metadata) | large | ❌/🟡 script repo, **gated manual**; raw txt.gz + meta are present [V] | MSA + dialect | same | 🟡 not needed |
| `oscar-corpus/OSCAR-2301` | jsonl.zst | 2022–23 crawl | | | script, gated manual [V] | | post-2022 | ❌ |
| `statmt/cc100` | — | 2018 CC [I] | unknown | | ❌ script only, no data files [V] | | | ❌ |
| `ClusterlabAi/101_billion_arabic_words_dataset` | `text`, `url`, `date` [V] | sampled rows dated **2021-10 … 2022-05** [V, 5 offsets] | apache-2.0 | 33 M rows [V] | ✅ parquet | MSA + dialect | spam seen (binary-options page in row 1) [V]; mostly post-cutoff | ❌ / at most a small pre-2022 slice, redundant |
| `lightonai/ArabicWeb24` | arrow | 2024 crawl [I] | ODC-BY | | gated (auto), arrow [V] | | post-2022 | ❌ |
| `wissamantoun/ArabicWeb16`, `ArabicText22` | jsonl.tar.gz / tar | ArabicWeb16 = 2016 crawl [I] | none | 150 M pages [I] | ❌ tar archives, **gated manual** [V] | MSA + dialect | | 🟡 only if FineWeb-2 is short; no date/url known per row |
| `omarkamali/fineweb-arabic` | repackaged FineWeb-2 | | | | gated [V] | | | ❌ redundant |

**Answer to (2), backbone + URL classification:** yes, with caveats. FineWeb-2 `arb_Arab` is the best: per-row date and
URL, about 45 M pre-2022 docs, parquet, no gating. URL/domain patterns give usable genre slices (counts below are from
the viewer's partial index of 2.69 M rows. **Multiply by ≈23 for the full config**; that rough extrapolation assumes the
partial index is a random sample, and its dump histogram suggests it covers all dumps).

| Pattern (pre-2022 only) | Partial count [V] | ≈Full [extrap.] | What it is / note |
|---|---|---|---|
| `showthread` (vBulletin) | 14,026 | ~320 k | forum threads (MSA + dialect, signatures and boilerplate) |
| `-topic`, `viewtopic`, `/threads/` | 39,776 | ~900 k | forums (ahlamontada, phpBB, XenForo) |
| `ejabat.google` | 962 | ~22 k | Google Ejabat Q&A 2008–2015; good for homework/forum_qa |
| `ejaaba`, `almrsal`, `mosoah`, `sotor`, `e3arabi`… | 3,867 | ~90 k | Q&A and "article" content farms (human, SEO style) |
| `islamweb fatwa`, `islamqa` | 3,008 | ~70 k | explanatory Q&A (religion only: domain skew) |
| `altibbi`, `webteb` | 4,287 | ~100 k | medical Q&A + articles (answers are often short) |
| `/opinion`, `/views/`, `/columns/`, `/articles/`… | 48,506 | ~1.1 M | op-ed columns + news (needs a domain allowlist) → article_blog / argumentative essay proxy |
| `blogspot.` | 26,087 | ~600 k | personal blogs → article_blog, creative (خواطر) |
| `arageek`, `noonpost`, `sasapost`, `ida2at` | 3,940 | ~90 k | blogs/magazines; **exclude `sasapost.com/translation/`** |
| `mawdoo3.com` | 3,484 | ~80 k | crowd-written encyclopedic articles incl. "موضوع تعبير" pages |
| URL slug `موضوع-تعبير / مقال-عن / بحث-عن …` | 1,611 | ~37 k | school-essay-like pages (many are articles, not essays) |
| slug `تعبير` | 489 | ~11 k | mixed: real essay pages + false positives |
| slug `قصة-قصيرة / خاطرة / خواطر` | 340 | ~8 k | short stories, prose poems |
| `about-us`, `/about/`, `من-نحن` | 3,349 | ~77 k | company/org pages (emirates.com/etihad: possibly translated) |
| `press-release`, `/press/`, `/newsroom/`, `بيان-صحفي` | 3,477 | ~80 k | mostly NGO/IGO (Amnesty, World Bank, FAO = **translations**); few corporate |
| `argaam`, `zawya`, `mubasher` | 2,255 | ~50 k | Gulf business news; argaam carries Tadawul company announcements |
| `/article/view/`, `asjp.cerist`, `رسالة-ماجستير`… | 560 | ~13 k | mostly false positives (alquds.com uses `/article/view/`); weak for academic |
| `alukah.net` | 880 | ~20 k | Islamic/humanities articles, includes research papers and thesis excerpts |
| `tripadvisor` | 9,573 | ~220 k | ❌ **MT** (e.g. "especillay" left untranslated in an "Arabic" review) [V] |
| `ar.hotels.com`, `starwoodhotels` | 381 | ~9 k | ❌ MT/localized templates |
| `booking.com/reviews` | 105 | ~2 k | page chrome only in sample |
| `ar.wikipedia` | 11,348 | ~260 k | dated wiki snapshots; bot stubs + content-translation risk |
| `/translation/`, `tarjama`, `motarjam` | 646 | ~15 k | human translations → blocklist |

Technical note: Arabic URLs are percent-encoded in FineWeb-2, and `%` is a LIKE wildcard. Encode the Arabic slug and
replace `%` with `_`, or decode the URL in Python before matching. My first try with raw `%` returned meaningless counts.

---

## 2. Sources by genre

### academic (target 39%: 85% sections, 12% abstracts): HARD

| Source | Field | Date | License | Size | Loadability | Risk | Verdict |
|---|---|---|---|---|---|---|---|
| `DarjaCore/asjp-cerist` (Algerian Scientific Journal Platform) | metadata jsonl: `title`, `abstract`, `keywords`, `publication_date`, `journal_title`, `local_pdf_path`; **37.8 k PDFs (50 GB)** [V] | **row** `publication_date`; 7,668 records < 2022, 13,936 ≥ 2022 [V]; about 1.9 k pre-2022 with an Arabic abstract [V, rough regex] | "other": rights per publisher, the card disclaims [V] | ~7.7 k papers pre-2022 (AR/FR/EN mixed) | metadata via viewer ✅; sections need **PDF text extraction** (Arabic PDF extraction often breaks letter order or ligatures; some scans need OCR) | human; repo created 2026, but dates are per paper | 🟡 **best available for sections and abstracts**; expect ~1–3 k Arabic papers × several sections |
| `KFUPM-JRCAI/arabic-generated-abstracts`, `original_abstract` column | human abstracts from ASJP | corpus: "2010–2022" per card [V], no per-row date | none on card | ~2.5–3 k unique human abstracts [V] | ✅ parquet | the other columns are LLM text (by design) | 🟡 abstracts only; overlaps with ASJP; partly 2022 → ⛔ unless joined to ASJP dates |
| `sciencialab/arabic-papers` | 148 PDFs | ? | none | tiny | gated manual [V] | | ❌ |
| Crawl: `alukah.net`, Arab journal OJS sites, `.edu.sa`/`.edu.eg`, `/article/view/` | text | row date | © | ~10–30 k pages | ✅ via FineWeb-2 | journal landing pages = abstracts; full-text rare | 🟡 abstracts + humanities essays |
| `mkurman/hindawi-journals-2007-2023` | — | — | — | — | — | **English** (Hindawi the publisher) | ❌ |
| Shamela / OpenITI (`mittagessen/openiti-2023.1.8`, `ieasybooks-org/shamela-waqfeya-library`) | text | classical, pre-modern | — | huge | ✅ parquet | classical Arabic, not modern academic prose | ❌ for academic (style mismatch); at most a "classical" register |
| Not on HF: Shamra Academia (Syrian theses), Mandumah, KACST corpora, Arab journals (Damascus Univ., Jordan JJ*), AJSRP (`ajsrp.com`, the DOI 10.26389 pattern) | | papers have publication dates | mostly ©, some OA | 10k+ | scraping needed | | 🟡 second choice: scrape OA journals with dates (ASJP site itself, Iraqi `iasj.net`, `ajsrp.com`) |

Realistic outcome: academic **cannot reach 30 k excerpts from a clean dated dataset**. Plan: ASJP PDFs (sections),
ASJP/KFUPM abstracts, plus crawl academic pages from FineWeb-2 (alukah, `.edu` domains, journal sites), with a
paragraph rule like `paper_paragraph_ok`. A few thousand to roughly 10 k excerpts is feasible.

### essay (target 15%): HARD (no large school-essay corpus)

| Source | Field | Date | License | Size | Loadability | MSA/dialect | Verdict |
|---|---|---|---|---|---|---|---|
| `UniversalCEFR/zaebuc_ar` (ZAEBUC, Zayed Univ. students, 2020 paper) | `text`, `cefr_level` [V] | corpus: collected 2019–2020 [I] | CC BY-NC-SA 4.0 (card), CC BY-SA per row [V] | **215** essays [V] | ✅ json | MSA by L1 students, with errors | ✅ tiny, argumentative (social media topic) |
| `RanaGaber/QALB-2015-L2` (= ALC, Arabic Learner Corpus, 2012–2013) | `original` / `corrected` [V] | corpus: ALC collected 2012–13 [I] | none on card (ALC is free for research) | **622** [V] | ✅ parquet | L2/L1 learner MSA; **tokenized** (spaces before punctuation); IDs prefixed | 🟡 detokenize; narrative/expository school topics ("رحلة إلى أبها") |
| `Rnghazawi-NLP/AR-AES` (Arab Open Univ. exam answers) | `Essay`, rubric scores [V] | corpus: collected 2022–23? (paper 2024) [I] **unclear** | CC BY 4.0 [V] | ~2 k [I] | ✅ csv | MSA, short exam answers | 🟡/⛔ date unverified; short; closer to homework_answer |
| `Ahmadsameh8/QalbPreprocessedAndMergedwithPunct` (QALB-2014 L1 = Al Jazeera reader comments 2012–14 + L2) | `correct` / `incorrect` [V] | corpus: QALB 2014 [I] | none | 22.9 k [V] | ✅ | MSA-ish comments, tokenized | 🟡 → forum/comment genre rather than essay |
| `mohamedemam/Essay-quetions-auto-grading-arabic` | — | — | gpl | 96 k | ✅ | **machine-translated Orca/FLAN prompts** [V] | ❌ MT |
| Crawl: `mawdoo3.com` "موضوع تعبير عن…", `kalamalyom`, slug patterns "موضوع-تعبير / مقال-عن / بحث-عن / تعبير" | text | row date | © | ~40–50 k pages [extrap.] | ✅ FineWeb-2 | MSA | 🟡 **main fallback**: these are "model school essays" written by content writers (expository/argumentative/narrative) |
| Crawl: op-ed columns (`/views/`, `/opinion`, `/kottab/`) | | row date | © | large | ✅ | MSA | 🟡 argumentative essay proxy (adult columnists, like CMV in English) |
| Not on HF: KACST/KSU learner corpora, BAREC is a readability corpus (sentences, not essays) | | | | | | | — |

### business_marketing (7%): HARD, translation risk

| Source | Notes | Verdict |
|---|---|---|
| FineWeb-2 `about-us / من-نحن / who-we-are` | ~77 k pages; airlines and multinationals are often translated from English; local SMEs are native | 🟡 with a domain allowlist (`.sa .ae .eg .jo .ma .dz .kw .qa` ccTLD) and an MT filter |
| FineWeb-2 press releases (`press-release`, `/press/`, `/newsroom/`, `بيان-صحفي`, `media-center`), argaam/zawya/mubasher | ~80 k + 50 k; NGO/UN/World Bank releases are official **translations** → exclude IGO hosts (as with `.gov`/`un.org` in English C4) | 🟡 keep Gulf corporate and government-of-Arab-state releases (these are often native Arabic) |
| Product descriptions (`souq.com`, `noon.com`, `jumia`, `/product/`) | mostly MT or English-first localization; `milistu/AMAZON-Products-2023-Arabic` is a 2023 translation | ❌/🟡 weak |
| Business reports: Tadawul/ADX annual reports and board reports (Arabic originals required by law) | non-HF PDFs, dated | 🟡 second choice (scrape) |

### forum_qa (6%): FEASIBLE via crawl

| Source | Notes | Verdict |
|---|---|---|
| FineWeb-2 forums (`showthread`, `/vb/`, `-topic`, `viewtopic`, `/threads/`) | ≈1 M+ pre-2022 thread pages; vBulletin boilerplate ("أدوات الموضوع", signatures, quoted posts) needs stripping; FineWeb-2 text concatenates posts | ✅ main source; mixed MSA/dialect, so tag dialect with a classifier |
| `ejabat.google.com` (FineWeb-2) | ~22 k Q&A threads 2008–2015 | ✅ |
| QALB L1 (Al Jazeera comments 2012–14) | 20 k, tokenized, short | 🟡 |
| `mohammed-bahumaish/arabic-reddit` | 427 subreddit jsonl.gz, ODC-BY, **gated manual**, created 2026 [V]; Reddit rows usually carry `created_utc` [I]; Arabic Reddit volume pre-2022 is small and mostly dialect/English | 🟡 request access and check |
| Arabic StackExchange | does not exist (Arabic SE is in English) | — |
| `riotu-lab/ArabicQA_2.1M`, `HeshamHaroon/QA_Arabic`, `FreedomIntelligence/Quora-Arabic-GPT4`, `Omartificial-…/Arabic-Quora-Duplicates` | LLM/system-prompt rows [V] / GPT-4 / translated Quora | ❌ |

### homework_answer (6%): HARD

There is no Arabic ELI5 or StackExchange equivalent. Fallbacks, all from the FineWeb-2 crawl:

- `ejabat.google.com` answers.
- islamweb/islamqa fatwas: long explanatory answers, about 70 k, but religious only.
- altibbi: doctor answers, often short.
- Arabic homework-answer sites ("حل سؤال", "اجابة سؤال", al3nan, mawdoo3 "ask"). The URL pattern caught only 17 partial
  hits [V]; these sites mostly took off in 2020–22 and give one-line answers.

Expect a few thousand ≥150-word answers outside the religious domain. AR-AES exam answers could fill a small part if
their collection date can be confirmed before 2022. 🟡

### article_blog (4.5%): EASY

FineWeb-2: blogspot (~600 k), wordpress, arageek/noonpost/ida2at/sasapost (minus `/translation/`), mawdoo3, almrsal,
opinion columns. ✅

### creative (2.2%): MEDIUM

| Source | Notes | Verdict |
|---|---|---|
| `Bayanat-Labs/open-arabic-books` (Hindawi chapters, `text_raw`, CC BY 4.0, 30.6 k chapters) [V] / `alielfilali01/Hindawi-Books-dataset` (49.8 k chapters, CC BY-NC) [V] | no per-row date; **a large share of Hindawi books are translations** (sample rows: Mishima, Sherlock Holmes) [V]; native Nahḍa-era authors (Manfaluti, Jurji Zaydan, Taha Hussein, Mahmud Taymur) are certainly pre-2022 but use an old register | 🟡 only with an allowlist of native authors who died before ~2000 (public domain) |
| `arbml/Arabic_Stories_Corpus` | 58 stories [V] | 🟡 tiny |
| `tahaalselwii/arabic-short-stories-collection-5k` | created 2026, formulaic "في قرية صغيرة…" [V] → **LLM-synthetic** | ❌ |
| FineWeb-2 `قصة-قصيرة`, `خاطرة/خواطر`, blogspot literary blogs, forum literary sections ("منتدى القصة") | ~8 k+ pages | 🟡 |
| Poetry (`arabicpoetry`, Ashaar, classical_arabic_poetry) | verse, mostly classical; 150–350-word prose excerpts don't fit | ❌ (note only) |

### review (0.9%): MEDIUM (short texts; book reviews dialectal)

| Source | Field | Date | License | Size | Verdict |
|---|---|---|---|---|---|
| `elsheikhams/labr-ar` (LABR, Goodreads, Aly & Atiya 2013) | `review`, `rating`, ids [V] | corpus 2013 | GPL-2.0 (card) | 63 k [V] | ✅ tsv; ≥150 words is a minority; MSA + Egyptian |
| `mohamedadaly/labr` | `text`, `label` [V] | 2013 | unknown | 14.7 k | 🟡 duplicate of the above |
| `arbml/BRAD` (BRAD 1.0, Goodreads, Elnagar 2016) | `review` [V] | corpus 2016 [I] | none | 510 k [V] | ✅ the largest; length filter will cut most |
| HARD (hotel reviews, Booking.com 2016, 490 k) | — | 2016 | — | not on HF; GitHub `elnagara/HARD-Arabic-Dataset` [I] | 🟡 second choice (direct download) |
| `arbml/arabic_100k_reviews` | `text`, label [V]; mixture without source/date | — | — | 100 k | ⛔ no provenance |
| `srinivasbilla/semeval-2016-absa-reviews-arabic` | sentence-level | 2016 | MIT | 13 k sentences | ❌ sentences |
| `Ruqiya/Arabic_Reviews_of_SHEIN` | 2024, short | | | 2.4 k | ❌ |
| `qandos0/AFRD…`, `IbrahimAmin/egyptian-arabic-fake-reviews` | "fake reviews" sets (some generated) | | | | ❌ |
| Crawl TripAdvisor Arabic | **MT** [V] | | | | ❌ |

### news (0.7%): EASY

| Source | Field | Date | License | Size | Loadability | Verdict |
|---|---|---|---|---|---|---|
| `MohamedRashad/arabic-billion-words` (Abu El-Khair 2016 corpus: Al-Ittihad, Al-Ahram, Al-Riyadh, Youm7, Echorouk…) | `text`, `head_line`, `url`, `date` (Arabic string, e.g. "تاريخ النشر: الثلاثاء 01 يناير 2008") [V] | **row** date string + corpus 2016 | none on the mirror (original: research use) | 5.22 M [V] | ✅ parquet | ✅ |
| `abuelkhair-corpus/arabic_billion_words` | script only [V] | | | | ❌ | ❌ (use the mirror) |
| `arbml/SANAD` / `khalidalt/SANAD` (Akhbarona, Khaleej, Arabiya; 2019 paper) | `Article`/`article`, `label`/`category` [V] | corpus 2019 | CC BY 4.0 (khalidalt) | 142 k / 111 k [V] | ✅ parquet / json | ✅ |
| `arbml/khaleej_2004` | `Text`, label [V] | 2004 | none | 5.7 k | ✅ |
| `Darija/hespress_all_not_darija_only_151k` | Title/Body/Category [V], no date | Hespress, created 2023 | none | 152 k | 🟡 no date (it can be dated through FineWeb-2 hespress URLs instead) |
| `arbml/news_articles_aljazeera` | `published` (2019) [V] | row | none | 5.9 k | ✅ small |
| `arbml/Arabic_News` | single `Text` column with titles and dates split across rows [V] | — | — | 7.3 M | ❌ broken structure |
| `khalidalt/ultimate_arabic_news` | script only [V] | | | | ❌ |
| `drelhaj/Arabic-news-and-management-corpus` | 3.6 k, uploaded 2025, includes 2025 Investing.com items [V] | | CC BY 4.0 | | ⛔ no dates |
| OSIAN (3.5 M articles, 2019) | not on HF; CLARIN download [I] | | CC BY-NC | | 🟡 second choice |

### email_letter (outside the mix): IMPOSSIBLE from clean data

There is no Arabic email corpus. A proxy is crawl pages with "رسالة إلى…" (~6 k extrapolated) [V], open letters and
forum letters. Model official-letter templates (خطاب رسمي) are template text. ❌ / 🟡 small.

### Wikipedia (not a target genre, but a candidate "expository" filler)

- `SaiedAlshahrani/Arabic_Wikipedia_20230101_nobots` [V]: the dump is dated 2023-01-01, which is after the cutoff. The
  text is plain and flattened (with "ملف يسار تصغير" leftovers).
- `ffatty/plaintext-wikipedia-full-arabic` [V]: a 2026 dump.
- Pre-2022 alternative: ar.wikipedia pages inside FineWeb-2 with crawl date < 2022 (~260 k).
- Risk: Arabic Wikipedia has large numbers of bot stubs and Content-Translation (MT-assisted) articles. 🟡, low priority.

---

## 3. Rejected / flagged (for `REJECTED`)

| id | Genre | Status | Reason |
|---|---|---|---|
| `mohamedemam/Essay-quetions-auto-grading-arabic` | essay | ⛔ | machine-translated English instruction data (system prompts in English) [V] |
| `tahaalselwii/arabic-short-stories-collection-5k` | creative | ⛔ | created 2026, formulaic, LLM-synthetic look [V] |
| `riotu-lab/ArabicQA_2.1M`, `HeshamHaroon/QA_Arabic` | forum_qa | ⛔ | LLM/instruction rows / trivia one-liners [V] |
| `FreedomIntelligence/Quora-Arabic-GPT4`, `Omartificial-Intelligence-Space/Arabic-Quora-Duplicates` | forum_qa | ⛔ | GPT-4 / translated [I from names/cards] |
| `KFUPM-JRCAI/arabic-generated-abstracts` (non-`original_abstract` columns) | academic | ⛔ | LLM by design; the original column is only 🟡 |
| `Abdelkareem/wikihow-arabic-summarization` | homework/article | ⛔ | wikiHow Arabic = translations of English wikiHow [I] |
| `milistu/AMAZON-Products-2023-Arabic` | business | ⛔ | 2023, translated |
| TripAdvisor / hotels.com / starwood Arabic pages in crawls | review | ⛔ | MT (verified "especillay" leftover) [V] |
| `ClusterlabAi/101_billion_arabic_words_dataset` | * | ⚪/⛔ | rows dated 2021-10…2022-05; mostly after the cutoff; spam [V] |
| `lightonai/ArabicWeb24`, `oscar-corpus/OSCAR-2301` | * | ⛔ | 2023–24 crawls |
| `statmt/cc100`, `abuelkhair-corpus/arabic_billion_words`, `khalidalt/ultimate_arabic_news` | * | ❌ | loading scripts, no data files [V] |
| `arbml/Arabic_News` | news | ⚪ | broken one-column structure [V] |
| `arbml/arabic_100k_reviews` | review | ⛔ | no provenance or date |
| `sciencialab/arabic-papers` | academic | ❌ | gated, 148 PDFs, created 2026 |
| `mkurman/hindawi-journals-2007-2023` | academic | ⚪ | English |
| Shamela / OpenITI sets | academic/creative | ⚪ | classical Arabic (pre-modern register), not modern genres |
| `drelhaj/Arabic-news-and-management-corpus` | news | ⛔ | 2025 items, no dates |
| `arbml/Arabic_Literature` | creative | ⚪ | OpenITI tokens, one-word-per-line fragments [V] |
| Arabic tweet sets (ASTD, ArSAS…) | — | ⚪ | too short |

---

## 4. Answers

**(1) Hard or impossible genres and their fallbacks**

- **academic (39%), the biggest gap.** No dated, licensed, text-form corpus of modern Arabic paper sections exists on HF.
  Fallbacks:
  1. `DarjaCore/asjp-cerist`: per-paper `publication_date`, about 7.7 k pre-2022 papers (only part in Arabic); PDF→text
     is needed.
  2. Scrape OA Arab journals with publication dates (ASJP site, iasj.net, ajsrp.com, university journals).
  3. Crawl pages from FineWeb-2: alukah, `.edu.*` and journal hosts, plus "بحث عن…" pages. These are school research
     papers (بحوث مدرسية), which match the "student paper" production style.

  Realistic yield: under 10–15 k excerpts. Either lower the academic share for Arabic or accept heavy reuse.
- **essay (15%).** The real learner corpora together give under 3 k texts (ZAEBUC 215, ALC 622, AR-AES ~2 k with an
  unconfirmed date). The fallback is crawl "موضوع تعبير / مقال عن" model-essay pages: ~40–50 k, MSA, written by content
  writers rather than students. Op-ed columns can stand in for argumentative essays.
- **homework_answer (6%).** Fallbacks are Ejabat Google, islamweb/islamqa (religious skew), altibbi (medical) and
  homework sites. Yield: a few thousand long answers.
- **business_marketing (7%).** About-us and press-release URL patterns plus argaam/zawya work, but the share of
  translations is high. Exclude IGO and multinational hosts, prefer Arab ccTLDs, and apply an MT filter. Product
  descriptions are mostly MT, so treat them as unavailable.
- **email_letter.** Effectively unavailable; "رسالة إلى" open letters are a weak proxy.
- **creative.** Usable at a small scale (blog prose, خواطر, forum stories, native public-domain Hindawi authors).
  Poetry doesn't fit the format.
- **Easy:** news (Abu El-Khair 5 M, SANAD), article_blog (crawl), forum_qa (crawl forums), review (LABR + BRAD, after
  a length filter).

**(2) A crawl backbone with URL classification.** Yes. FineWeb-2 `arb_Arab` (row `date` and `dump`, `url`, parquet,
ODC-BY, ~45 M pre-2022 docs) can serve as a general backbone; mC4 `ar` is a secondary all-pre-2021 source. Requirements:

1. Strict filter `date < 2022-01-01`.
2. A URL/domain genre classifier with Arabic slugs decoded.
3. A host blocklist for MT and translation sources: tripadvisor, hotels.com, booking chrome, `/translation/`, IGOs
   (un.org, fao.org, worldbank/albankaldawli, amnesty), multinational support pages (nokia, emirates, …).
4. Boilerplate stripping for forums.
5. A dialect tagger (for example CAMeL / ALDi) to keep MSA and note dialect separately.
6. An MT detector or heuristics: Latin tokens left untranslated mid-sentence, literal calques. A classifier score is
   preferable.

Per-row dates guarantee no LLM text. They do **not** guarantee native, non-translated text; that is the main residual
risk for Arabic.

## 5. Verified vs inferred (summary)

- **Verified here:** FineWeb-2 fields, row counts per Arabic config, date range and pre-2022 share (partial index), all
  URL-pattern counts (partial index); mC4-ar fields and sample timestamps; file formats, scripts and gating for every
  listed repo; fields and sample rows of Abu El-Khair, SANAD, Khaleej, LABR, BRAD, ZAEBUC, QALB, AR-AES, ASJP (incl.
  date counts), KFUPM abstracts card, Hindawi sets, 101B (sampled dates), the MT TripAdvisor sample.
- **Inferred (not checked):** mC4 Arabic size and crawl range; CulturaX and OSCAR-2109 field contents (gated); HARD and
  OSIAN availability; collection years of ZAEBUC/ALC/AR-AES/BRAD; the ×23 extrapolation (assumes the viewer's partial
  index is representative); wikiHow/Quora-GPT4 translation status (from names and cards).
