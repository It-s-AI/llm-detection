# 16. Arabic human pool — report (current: v8)

Design: [`docs/design/08-arabic.md`](../design/08-arabic.md); research: [`15-arabic-sources.md`](15-arabic-sources.md),
[`15b-arabic-pipeline.md`](15b-arabic-pipeline.md) part 2.1 (rows P1–P20). Code: `src/humanizer_eval/pool/`
(`sources_ar.py`, `fineweb_ar.py`, `ar_lexicon.py`, language-aware `clean.py`/`metadata.py`/`cluster.py`/`store.py`/`build.py`),
build: `scripts/build_pool_ar.py`, tests: `tests/pool/test_pool_arabic.py` (+ the store regression test). No paid API
was called: Hugging Face streaming and local TF-IDF/SVD only. Branch `arabic-pool` (not pushed).

## Current pool: `pool-ar-v8` (2026-12-11) — what the period config uses

**126,394 texts in 8 genres** (no Arabic source for `article_blog`; a period renormalises the genre mix over the
genres a pool has). Composition per genre and source, the rebuild recipe from public data at pinned revisions and
the fingerprints (`content_sha256` `0b059dcc…87294e`): [`docs/pools.md`](../pools.md).

v8 is v5 with the translation rule of 2026-12-11 applied (owner: translated texts make the target wrong; a source
may hold at most 3% confirmed translations in a blind review of 200 texts, two confirming reviewers per flag):

- dropped for translations: Abu El-Khair (10/200), mawdoo3 and its research pages (14/200, 11/200), Hindawi native
  prose (8/200), SANAD (15/30 retold foreign wire stories in the earlier review);
- dropped after the adequacy review: KALIMAT economy desk, Hindawi non-fiction (essay and academic);
- added (native sources, ≤ 3% translations each): Hespress local sections (5/200, retold agency items),
  SaudiNewsNet staff bylines (3/200), OpenAlex Arabic abstracts of Egyptian, Kuwaiti and Iraqi university journals
  (1/200, 3/200, 4/196), the Arabic Stories Corpus (5/178) and Hindawi original novels of allowlisted Arab authors
  (4/200);
- a translation guard (foreign outlet credits, an asker abroad) and a scrape-residue filter (dangling list intros,
  `( )`, word counts, keyword lines, photo/source credits) on every source.

Blind adequacy review: v7 754/1000 texts adequate; v8, weighted by the production genre mix, ~78% (academic 75%,
essay 66%, business 93%, forum 98%, homework 90%, creative 80%, review 79%, news 84%). Verdicts and keys:
[`16-blind-review/`](16-blind-review/).

## Previous: `pool-ar-v5` (2026-12-11)

**149,414 texts, all 9 genres of the English mix filled, 161 clusters (all ≥ 300), cluster check OK.** The Arabic half
of a period therefore has exactly the English genre distribution (500-slot check: 250 en / 250 ar, identical per-genre
counts). Built from the FineWeb-2 URL prescan (`var/pool-ar-v1/prescan`), the content prescan
(`var/pool-ar-v1/prescan-content`) and HF corpora; no paid API.

| Genre | Texts | Clusters | Sources (texts) | Blind-review adequacy, weighted (strict / wire copy OK) |
|---|---|---|---|---|
| news | 30,001 | 33 | Abu El-Khair 19,412; SANAD 10,589 | 57% / 75% |
| review | 30,000 | 33 | BRAD 24,784; LABR 5,216 | 83% / 83% |
| business_marketing | 28,658 | 30 | business news of 7 Arab outlets 25,042; Arab company/chamber press releases 3,616 | 86% / 89% |
| essay | 20,493 | 22 | op-eds 19,289; school-essay sites 884; mawdoo3 essays 212; ZAEBUC 108 | 65% / 71% |
| article_blog | 19,117 | 21 | mawdoo3 18,634; mawdoo3 research pages 483 | 77% / 77% |
| homework_answer | 9,164 | 10 | islamweb consultation answers | 87% / 87% |
| forum_qa | 5,688 | 6 | islamweb consultation questions 4,104; personal fatwa questions 1,584 | 97% / 99% |
| creative | 3,302 | 3 | Hindawi native novels/literary prose (1865–1969) 2,980; story sites 322 | 73% / 76% |
| academic | 2,991 | 3 | paper/abstract pages 1,692; mominoun 774; ASJP abstracts 525 | 70% / 71% |

Mix-weighted (production genre proportions) adequacy: **~74% strict, ~76% if adapted wire copy counts as native.**

### Blind review (the evidence)
Authoring agents had read their own sources at ≥ 90%; an independent check disagreed, so the numbers above come from
**blind reviewers only**: fresh agents that saw `{id, genre_claimed, text}` and a fixed rubric
(`RUBRIC` below), not the source, the filters or anyone's conclusions; 30 random texts per source, a new seed and new
reviewers each round.

| Round | Pool | Texts | Adequate | What followed |
|---|---|---|---|---|
| 1 | v3 (all sources the agents enabled) | 720 | 523 (72.6%) | 4 sources switched off; excerpt edge checks |
| 2 | v4 | 600 | 471 (78.5%; 81.7% with wire copy OK) | op-ed excerpts start at the page start; paper-page junk filter |
| 3 | v5, changed sources only | 90 | 61 (op-eds 19/30, mominoun 25/30, paper pages 17/30) | — |

Per source (round 1 → final): Abu El-Khair 23→20, SANAD 29→12 (17 of 18 failures = "translated foreign wire copy",
a reading the round-1 reviewer did not apply; 25/30 otherwise), BRAD 24→25, LABR 27→25, market 29→26, press 24→25,
op-eds 16→19, school-essay sites 22→25, mawdoo3 essays 28→25, ZAEBUC 23→29, mawdoo3 20→23, research pages 24→27,
paper pages 18→17, mominoun 19→25, ASJP 28→28, consult answers 21→26, consult questions 29→30, fatwa questions 23→27,
Hindawi 22→22, story sites 24→20 (all /30). **Reviewer variance is large**: unchanged code moved 97%→87% (market) and
the wire-copy reading swings news by 18 points; with n = 30 a source's rate is ±15 points. Verdicts, blind-id → text_id keys and
the rubric: [`16-blind-review/`](16-blind-review/) (`blind` = v3, `blind2` = v4, `blind3` = v5).

**Switched off after round 1** (code kept, `enabled=False`): Al Jazeera 2019 (16/30 — subheadings glued into the next
sentence in the dataset itself), fatwa answers (15/30 — link remnants, answers cut mid-quotation), magazines (9/30 —
translated foreign pieces, chrome), the academic content-prescan source (10/30 — compilations of abstracts, lecture
notes).

**Systemic fixes** (Arabic only; English byte-identical, tests green): `clean.ar_edges` / `_fit_window_ar` — only the
first piece of a long candidate is used, an excerpt may not open on a continuation of removed text (`وقال …`، `هذا …`،
`أما …`، `و/ف + ال/بال/لل`، a cut dialogue reply) and a dangling end (`… ما يأتي:`، a heading) is cut back to the last
sentence (`ar_edges=False` for creative and review); op-ed pages keep their own first paragraph (dropping it had made a
third of the columns open mid-argument) and lose pull-quotes; paper pages with journal-promotion SEO, catalogue
metadata, question lists or footnote marks are rejected; cluster keys treat a hamza alef (`ألوان`) and `والد/والي`
as root letters (both had broken label checks).

### Known weaknesses (honest list)
- **academic (39% of the mix) has 2,991 texts and 3 clusters**: every Arabic academic item draws from 3 topic labels.
  No larger clean pre-2022 source exists in free data (searched: HF, FineWeb-2 by URL and by content, ASJP PDFs —
  Arabic PDF text comes out reversed/broken). Paper pages are the weakest enabled source (17/30: titles and
  catalogue lines appended, compilations).
- **news ~57–75%**: opinion columns and features inside Abu El-Khair labelled news; wire stories retold from
  Reuters/AFP (a reviewer reads them as translations).
- **essay is 94% op-eds** (argumentative) and op-eds still carry glued headlines/pull-quotes (19/30).
- **creative is small and old** (Nahda-era prose); forum_qa/homework_answer come from one site (islamweb), medical,
  family and religious topics.
- **Dialect**: LABR/BRAD reviews are largely Egyptian colloquial (kept: natural for reviews).

### Decisions for the owner
1. **Academic share for Arabic**: keep the English 39% (3 topic clusters, small pool) or set a per-language
   `genre_proportions` for `ar` (supported by `pool_adapter`), e.g. lower academic and raise the well-filled genres.
2. **D-51 cluster minimum (300)** for small Arabic genres: lowering it to ~100 would give academic/creative ~10
   topic clusters instead of 3.
3. **Native-speaker check** of ~100 texts (the reviewers are models; their disagreement is visible above).
4. **Paid steps still open**: Arabic gate calibration (~$50–75), detector Arabic probe (~$5); deploying the Arabic
   track changes the scoring fingerprint (king rescore).

<details><summary>RUBRIC given to the blind reviewers</summary>

Genres as defined for the pool; a text is OK when the genre fits, it reads as native Arabic (not machine-translated,
not a translation of a foreign text), it is clean (no chrome, no encoding damage, no glued words), it opens and
closes sensibly, it is not spam/compilation/adult, and it is one coherent text by one author (a review that is mostly
quotations is not a review). Dialect is noted, not failed. Issue codes: wrong_genre, machine_translated,
translated_foreign, chrome, encoding, glued_words, fragment_start, fragment_end, spam_seo, compilation, adult,
quotations, religious_sermon, dialect, other.
</details>

### Reproduce v5
```bash
export UV_CACHE_DIR=/workspace/sn32_owner/.uv-cache HF_HOME=/workspace/sn32_owner/humanizer_eval/var/hf-cache
uv run python scripts/build_pool_ar.py prescan --out var/pool-ar-v1/prescan --workers 2            # URL buckets
uv run python scripts/build_pool_ar.py prescan --content --out var/pool-ar-v1/prescan-content --workers 2
uv run python scripts/build_pool_ar.py build --out var/pool-ar-v5 --prescan var/pool-ar-v1/prescan \
    --per-genre 30000 --genre-target homework_answer=12000 --min-cluster-size 300 --stride-divisor 10 --workers 2
```

## What was done (in plain language)

1. **`lang` in the pool.** Every record has `lang` (pools built before the field read as English); `Slot` has a last
   field `lang="en"`, so 5-field positional code keeps working; every relaxation level of `sample_reference`
   includes `lang` (a reference draw never crosses languages); `sample_slots` refuses a mixed-language pool (one pool
   directory per language, as decided). **English sampling is byte-identical**: a regression test pins the digest of
   slots, reference draws (with relaxation and exclusions) and the content hash computed with the store of 66f8245;
   `content_sha256` ignores `lang="en"`, so published English pool hashes do not change.
2. **Language-aware cleaning** (`clean.py`, driven by `FilterConfig.lang`; English rules untouched, all English tests
   green): langid filter for `ar` (+ ≥ 90% Arabic letters; reason `wrong_lang`); dedupe key and MinHash shingles over
   `lang.words` of the folded text (before: every Arabic text had the same key — P8); sentence split of over-long
   paragraphs with `split_sentences_ar`; type/token ratio on Unicode tokens; harakat do not count against the letter
   ratio; MENA phone numbers (Gulf/Egypt mobiles, `+966/00971`, Arabic-Indic digits), Egyptian 14-digit and Gulf 10-digit
   ids, Arab ccTLD hosts, Arabic @handles; Arabic news/blog boilerplate (`اقرأ أيضا`, `اشترك`, `جميع الحقوق محفوظة`,
   `بقلم`, `المصدر:`, `تابعونا`, `شارك`, `إعلان`, `انقر هنا` …) and vBulletin/phpBB chrome (`أدوات الموضوع`,
   `رد مع اقتباس`, signatures, member stats); Arabic list numbering (`١.`, `أ)`, `(2)`, `أولا:`); a cap on Latin-script
   words outside parentheses (machine-translation leftovers); an adult/spam lexicon (whole words only — see below).
3. **Register** (`metadata.register_score_ar`, formula in the module docstring): dialect function words (مش، ايش، شو،
   هيك، عشان، دلوقتي، كده، بدي، ليش، يعني …), first/second person, `!`, `؟`, emoji/laughter, letter elongation versus
   bookish connectives (وبالتالي، علاوة على ذلك، فضلا عن، إلا أن، من ناحية أخرى، حيث إن …) and masdar patterns (استفعال،
   افتعال، انفعال، تفعيل، مفاعلة). A cheap dialect tag (≥ 3 dialect words and ≥ 1.5 per 100 words) goes to `stats.json`
   only (no schema change).
4. **Clusters and public labels** (`cluster.py`): Arabic analyzer = Unicode words of the folded text, diacritics removed,
   proclitics `و/ف + ب/ك/ل + ال` and `لل` stripped (`term_key`); shipped stop list (`ar_lexicon.AR_STOP_WORDS`, 699
   entries, expanded with `و/ف` prefixes and attached pronouns: `ولا`, `أنه`, `عليها` …). Arabic has no capitals, so the
   proper-name guard of D-51 is: (a) a gazetteer (773 entries: given names, countries + nisba stems, capitals/cities,
   media/brands/companies/organisations, political figures and ruling families, months, religious proper names),
   (b) spread — a label term must occur in ≥ 3 genres of the pool, (c) name context — a term that follows a title
   (`الرئيس`, `الكاتب` …) or a given name in ≥ 15% of its occurrences is a name. Labels show the unfolded spelling
   (`مدرسة`, not `مدرسه`). `check_label(..., lang="ar")` re-checks letters, stop words, gazetteer, name set.
5. **Sources** (`sources_ar.py`, joined to `SOURCES`/`REJECTED`): 27 Arabic sources registered, **8 enabled** by the
   owner's decision of 2026-12-08 ("keep only sources that are clean as read"), the rest documented as candidates.
6. **FineWeb-2 prescan** (`fineweb_ar.py`): one pass over all 25 parquet files of `arb_Arab` (~106 GB read in ~37 min,
   13 workers): rows with crawl `date < 2022-01-01` (39.9 M of 62.0 M; 2.0 M of them dropped by the blocklist: 1.16 M international/foreign hosts, 0.78 M MT hosts, 45 k translation paths, 27 k support subdomains) whose decoded URL falls in one of 14 buckets
   were kept (1.53 M rows, 8 GB in `var/pool-ar-v1/prescan/`), ordered by `sha256(id)`. Blocked before bucketing:
   MT/travel/shop hosts, UN/NGO/foreign-government/foreign-media/multinational/airline hosts, support subdomains,
   `/translation/`-style paths; company/press pages under `/ar/` of a non-Arab-ccTLD site.

## Owner's decision and achieved composition

Only these sources are in `pool-ar-v1` (everything else: section "Candidates, not used yet"):

| Genre | Source | Date evidence | License (as stated) |
|---|---|---|---|
| news | `MohamedRashad/arabic-billion-words` (Abu El-Khair: Al-Riyadh, Al-Youm, Youm7, Al-Qabas, Al-Mustaqbal, Tishreen, Al-Ittihad, Al-Masry Al-Youm) | **row** `date` string parsed to the Gregorian date (Hijri ignored), 2003–2014 | none on the mirror; original: research use |
| news | `khalidalt/SANAD` (Akhbarona, Al-Khaleej, Al-Arabiya) | corpus: SANAD, Data in Brief 2019 | CC BY 4.0 |
| news | `arbml/news_articles_aljazeera` | **row** `published` (2019-01 … 2020-02) | none; © Al Jazeera |
| essay (argumentative) | FineWeb-2 `opinion` bucket, 27 Arab newspapers (`OPINION_HOSTS`: albayan, eremnews, alanba, aljazeera, al-akhbar, albiladpress, elaph, alwatannews, alarabiya, arab48 …) | **row** crawl date < 2022 | ODC-BY (FineWeb-2); © authors |
| essay (expository/narrative) | FineWeb-2 `essay_slug` bucket, host mawdoo3.com, slug naming an essay (`موضوع_تعبير`, `مقال/مقالة_عن`, `إنشاء`, `خاطرة`) | **row** crawl date | same |
| essay | `UniversalCEFR/zaebuc_ar` (ZAEBUC student essays) | corpus: collected 2019–2020 | CC BY-SA 4.0 per row |
| article_blog | FineWeb-2 `magazine` bucket, host mawdoo3.com; plus the informational mawdoo3 `بحث_عن` / `موضوع_عن` pages of the `essay_slug` bucket (`ar_fw_mawdoo3_research`) | **row** crawl date | same as FineWeb-2 |
| review | `elsheikhams/labr-ar` (LABR, Goodreads) | corpus: 2013 | GPL-2.0 (card) |

Excluded on purpose: `arbml/khaleej_2004` (read: punctuation stripped from all texts — no sentence ends); from the op-ed
bucket altibbi.com (medical Q&A under `/writers/`), sasapost (`/translation/`), Mada Masr, National Geographic Arabic,
TRT Arabi, nippon.com (translations) and aggregators.

**Outcome.** `var/pool-ar-v1` holds **77,483 texts** in 4 genres, `content_sha256` `31fa67ca7a35…`; **84 clusters, all ≥ 300** (smallest 314), all labels pass `check_label`. Window 150–350 whitespace words, bins as in English.

| Genre | Mix weight | Texts | 150–199 | 200–249 | 250–299 | 300–350 | formal | informal | dialect-tagged | Mean words | k | Min./max. cluster |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| academic | 39 | **0** | | | | | | | | | | |
| essay | 15 | 19,627 | 4,393 | 6,205 | 5,633 | 3,396 | 18,578 | 1,049 | 36 | 245.0 | 21 | 393 / 1651 |
| business_marketing | 7 | **0** | | | | | | | | | | |
| forum_qa | 6 | **0** | | | | | | | | | | |
| homework_answer | 6 | **0** | | | | | | | | | | |
| article_blog | 4.5 | 22,215 | 6,468 | 6,525 | 5,367 | 3,855 | 21,998 | 217 | 10 | 239.5 | 24 | 426 / 1963 |
| creative | 2.2 | **0** | | | | | | | | | | |
| review | 0.9 | 5,641 | 2,506 | 1,554 | 991 | 590 | 3,360 | 2,281 | 641 | 219.4 | 6 | 403 / 1729 |
| news | 0.7 | 30,000 | 9,134 | 9,048 | 7,014 | 4,804 | 29,162 | 838 | 142 | 236.5 | 33 | 314 / 1653 |
| email_letter | — | **0** | | | | | | | | | | |
| application | — | **0** | | | | | | | | | | |

The Arabic genre mix is the English one (`configs/period.json`). With this build the Arabic slots can only be drawn
from essay, article_blog, review and news: **academic (39%), business_marketing (7%), forum_qa (6%),
homework_answer (6%) and creative (2.2%) are empty** — 60.2% of the English mix weight. `sample_slots(..., missing=
"renormalize")` (as the period adapter calls it) renormalizes over the four filled genres; with `missing="error"` it
raises. This is accepted for v1 by the owner.

**By source** (rows scanned → candidates that passed the per-text filters → in the pool after the window, global
dedupe and quotas):

| Source | Genre | Rows read | Candidates | In pool | Dates in pool | Main rejections |
|---|---|---|---|---|---|---|
| ar_abu_elkhair | news | 33,752 | 27,246 | 18,720 | 1998-04-02 … 2014-06-15 | too_short 5,359, window_short 4,666, list_like 883, latin_words 243, translated 105 |
| ar_aljazeera2019 | news | 5,404 | 4,412 | 3,158 | 2019-03-26 … 2020-03-02 | latin_words 856, window_short 306, translated 270, too_short 70, pii_url 49 |
| ar_fw_mawdoo3 | article_blog | 194,844 | 27,313 | 21,666 | 2013-12-10 … 2021-12-08 | host_not_allowed 148,450, too_short 13,672, window_short 5,613, religious 2,771, empty 1,500 |
| ar_fw_mawdoo3_essay | essay | 15,023 | 236 | 227 | 2018-05-26 … 2021-12-05 | host_not_allowed 13,894, not_essay 835, religious 37, too_short 19, window_short 9 |
| ar_fw_mawdoo3_research | article_blog | 15,023 | 639 | 549 | 2014-04-24 … 2021-12-06 | host_not_allowed 13,894, not_article 294, religious 112, window_short 88, too_short 69 |
| ar_fw_opinion | essay | 46,936 | 19,825 | 19,279 | 2013-05-18 … 2021-12-09 | host_not_allowed 23,388, empty 2,276, too_short 832, window_short 529, latin_words 274 |
| ar_labr | review | 63,257 | 9,915 | 5,641 | corpus | too_short 53,115, window_short 4,204, empty 204, window_cut 39, exact_dup 21 |
| ar_sanad | news | 14,259 | 10,605 | 8,122 | corpus | window_short 2,336, too_short 1,978, latin_words 517, empty 436, repetitive 387 |
| ar_zaebuc | essay | 215 | 174 | 121 | corpus | window_short 53, too_short 41 |

### Register (threshold calibration)

`REGISTER_THRESHOLD_AR = 0` (score = informal − formal per 100 words). Quantiles of the score per genre
(10/25/50/75/90%): essay [-8.3, -6.4, -4.5, -2.7, -1.0], article_blog [-8.8, -6.7, -4.7, -3.1, -1.7], news [-8.4, -6.6, -4.8, -3.1, -1.7], review [-3.9, -2.5, -0.7, 2.4, 10.2]. MSA news, op-eds and mawdoo3 sit well below 0 (1% article_blog, 3% news, 5% essay informal: interviews,
exclamations, quoted speech); Goodreads reviews straddle it (40% informal: first person, `!`, dialect). Moving the
threshold to −1.5 would label ~15% of op-eds "informal" although they are written MSA, so 0 is kept; the informal
share per genre is the plausible split for these sources (English: news 13%, essay 43%, review 80% informal — Arabic
written registers are more uniformly formal). Dialect-tagged texts: 11% of reviews, < 0.5% elsewhere.

## Cluster labels (all pass `check_label`, no names/places)

| Genre | Largest clusters: label (size) |
|---|---|
| essay | حياة, إنسان, رجل (1651) · احتلال, دولة, قضية (1555) · انتخابات, حزب, سياسية (1391) · دول, منطقة, دولة (1371) · عمل, قانون, وزارة (1353) · ولايات, متحدة, حرب (1211) |
| article_blog | إصابة, أعراض, مرض (1963) · غذائية, جسم, فوائد (1630) · مدينة, مدن, عاصمة (1277) · جزر, دولة, جهة (1234) · طاقة, حرارة, شمس (1157) · شعر, ملابس, زيت (1143) |
| news | خدمات, شركة, اتصالات (1653) · متحدة, ولايات, دول (1581) · دولار, أسعار, نفط (1491) · حياة, مرأة, طفل (1486) · حكومة, حزب, سياسية (1287) · قانون, وزارة, لجنة (1193) |
| review | رواية, أحداث, كاتب (1729) · الحب, حياة, رواية (1097) · كتاب, كاتب, إنسان (985) · كتاب, كاتب, كتب (979) · رواية, حاجة, كتاب (448) · رواية, وطن, حياة (403) |

Examples of what the name guard removed while building: `حريري` (Hariri, in 3 genres — caught by the figures list and the
name-context rule), `عاشور` (Radwa Ashour, in reviews), `نهيان`, `مغاربة`. Labels like `ولايات, متحدة` remain: generic
words of a place name, which the English filter also allows (`united`, `states` are lower-case words there too).

## Manual read (10 cleaned texts per source)

Saved for review: `var/pool-ar-v1/samples_by_source.html` and `.jsonl` (10 hash-ranked texts per source,
`scripts/build_pool_ar.py samples`), plus the usual `samples.html` (20 per genre with cluster tables).

| Source | Verdict on the read texts | Seen issues (after fixes) |
|---|---|---|
| ar_abu_elkhair | ✅ genuine 1998–2014 newspaper MSA (sport, economy, politics, local news) | `''''` and `""…""` → `"`; byline lines (`سارة مطر`) and datelines (`باريس (أ ف ب) -`) stripped |
| ar_sanad | ✅ genuine Gulf/Moroccan news and culture pieces | bylines/datelines stripped (`دبي - "الخليج":`, `غزة: «الخليج»، وكالات`); a byline glued to the first word (`غيث خوري لكل تجربة`) cannot be cut safely, so a text starting with a given name is dropped; bidi-scrambled decimals fixed (`63 .40` → `40.63`); hashtags flattened |
| ar_aljazeera2019 | 🟡 genuine Al Jazeera Net 2019 news; **some pieces retell a foreign outlet's article** (`في تقريرها الذي نشره موقع … الروسي`) → such texts are now rejected (`translated`) | bylines `محمد المنشاوي-واشنطن` stripped (`<given name> <surname>-<city>`); texts that start mid-report (`وأضاف أن …`) dropped |
| ar_fw_opinion | ✅ real op-ed columns (Gulf, Levant, Egypt, Kuwait), clearly argumentative, MSA | a page could start with a truncated teaser or another column (FineWeb extraction): the excerpt now starts at the page's second paragraph unless the page starts with a title; hard-wrapped pages (`سنوات عديدة من سوء` / `التخطيط …`) are unwrapped first; column section headers dropped. Residual: a paragraph break inside a sentence in the source page can still open an excerpt |
| ar_fw_mawdoo3_essay | ✅ model school essays (`موضوع تعبير عن …`), MSA, often with a Quran quote | the informational `بحث_عن` / `موضوع_عن` pages (fruit nutrition …) moved to article_blog; religious openers frequent (dense ones filtered) |
| ar_fw_mawdoo3 | ✅ crowd-written informational articles (health, geography, food, history), MSA, SEO tone | table-of-contents and list lines, headings, `[١]` marks, banners now removed; Latin glosses in parentheses kept |
| ar_zaebuc | ✅ genuine student essays (social media topic) with learner spelling errors — kept as written | tiny (121) |
| ar_labr | ✅ genuine Goodreads reviews (MSA + Egyptian), discuss novels in depth | short texts dominate the corpus (only 9% reach 150 words) |

Fixed after the coordinator's read (each with a test): news bylines/datelines (real reporters' names and agency tags are quasi-PII and a human-vs-AI cue; the English pool strips them), doubled quotes, excerpts starting inside a teaser, mawdoo3 routing. Fixed after my read: the adult/spam lexicon matched inside words and topics (`دوقا ساسكس`, `الكسكسي`,
`ابن إسحاق`, `البروليتاريا`, `الواطات`, a review discussing `الإباحية`) and dropped ~330 legitimate texts — it is now
whole-word and only spam phrases; diacritics split tokens (`الشّمس` → `الش` + `مس`) and produced the label
`الت, الن, الش`; `ولا`/`أنه` appeared in labels (stop list now includes conjunction/pronoun forms).

## forum_qa and homework_answer (branch `ar-filter-qa`, 2026-12-10)

The dropped FineWeb-2 buckets were read by hand (random rows, byte-offset sampling), filters written, dev-built
(`var/ar-filter-qa*`, `--per-genre 1500`) and **fresh** cleaned samples read (`samples --seed fresh2/fresh3`,
45 per source, not the rows the filters were tuned on). Acceptance bar: >= 90% adequate.

**Raw failure modes** (counts out of the rows read):

| Bucket | Read | Failure modes |
|---|---|---|
| `forum` (315 k) | 90 | reposted news / agency items 13/30, copied articles, encyclopedia, book chapters, sermons, scripture, tales ~12/30; the member's own words ~5/30; plus chrome (member stats, `#n`, `رد:`, dates, layout cells `|...|`, welcome banners, signatures, BBCode), Spanish/MT pages, `ar.` subdomains of Chinese/French sites (MT) |
| `qa_site` (13 k) | 30 | MT Stack Exchange clones (wearecurious, 365airsoft, thriftywebsitetools, getchristiananswers) 12, SEO homework farms (trday, mnshoor, jawlanews) 9, sexual-health staff answers (almontada.lmarabic) 3, short threads 6 |
| `ejabat` (5.2 k) | 60 | 38% < 150 words; long answers pasted (Wikipedia with `[عدل]`, news, sermons, tafsir, health articles); own answers ~1/3 |
| `medical_qa` (41 k altibbi/webteb) | 25 + 3 k scanned | one short paragraph per doctor (93% of pages have no paragraph >= 100 words), several doctors and related questions mixed on a page, booking/app banners; long answers are pasted articles or webteb answers that read as translations |
| `fatwa` (79 k) | 20 + 400 | clean: question, `الحمد لله ... أما بعد` opener, scholar's answer, footer; **30% of the bucket are islamweb *consultations*** (doctors/counsellors answering personal, medical, psychological and family questions). Problems: salutation with the asker's name, welcome paragraphs, cross-reference numbers (`انظر الفتوى رقم: 1234`), sura references, vocalized verses, readers' comments after the answer, binbaz radio transcripts, alifta script pages |

**Filters** (`sources_ar.py`, section "forums and Q&A pages"): `split_qa` cuts a consultation/fatwa page into the
asker's question and the answer (answer = after `الإجابة` / `بسم الله` / the praise opener, up to the closing
formula, so readers' comments go), drops chrome, salutations with names, the site's welcome paragraph, praise
opener, the answer clause's `ف`, cross-references and number lists, sura references, diacritics; `answer_reject`
(copied / news / religious density / adult-spam / no word addressed to the asker); `own_post_reject` (copied
markers `منقول`، `بقلم`، Wikipedia; agency line, wire markers, reporting vocabulary; Muslim + Christian religious
vocabulary; dialogue/serial-story markers; profile fields glued inline; interview format; verse/link lists;
first-person and member-address density; for forums also words of forum talk); `forum_posts` (BBCode,
diacritics, split at chrome lines); `forum_url_reject` (`ar.` subdomains outside Arab ccTLDs, story/poetry/news
sections, known non-forum hosts); `consult_url` / `fatwa_url` (islamweb `/consult/` vs. `/fatwa/`, islamqa,
islamway; binbaz, alifta, library pages out).

| Source | Genre | Enabled | Fresh read | Residual problems | Full-build yield (target 30 k) |
|---|---|---|---|---|---|
| `ar_fw_consult_q` (new) | forum_qa | **yes** | 44/45 | a leftover `وبعد` opener; names of the site's doctors in a thank-you line (`الدكتور الفاضل/ محمد عبد العليم`) | ~3.5-4 k (5.5% of the fatwa bucket) |
| `ar_fw_consult` (new) | homework_answer | **yes** | 42/45 | `في الاستشارات التالية، وقلة الثقة بالنفس.` (pointer whose numbers were removed), an excerpt ending on `:` | ~10 k (13% of the bucket) |
| `ar_fw_fatwa` | homework_answer | **yes**, weight 0.15, last in the genre | 42/45 | `جواب السؤال، (8938)`, an inline praise opener with dots (`وسلم..... وبعد:`) | ~22 k available, ~9 k collected at the cap |
| `ar_fw_forum` | forum_qa | no | 25/45 (56%) | reposts without any marker (sports/celebrity news, agony-aunt letters, fatwas), glued signatures and title lists, disclaimers, MT spam | ~1.5 k even if it passed |
| `ar_fw_qa_site`, `ar_fw_qa_hw` | both | no | (raw read only) | MT clones and SEO farms | — |
| `ar_fw_ejabat` | homework_answer | no | ~7/20 filtered | pasted text addressed to "you" | ~0.4 k |
| `ar_fw_medical` | homework_answer | no | — | yield 0.3% (~120 texts), pasted / translated-looking | ~0.1 k |

**Owner decisions.** (1) forum_qa can only reach ~4 k (all islamweb consultation questions: personal, often
medical/psychological/family topics, edited by the site); (2) homework_answer: consultations (~10 k) are short of
their weighted share (~23 k), so in a full build `ar_fw_fatwa` tops up the shortfall and religion becomes ~45-50%
of the genre (~19 k texts); to keep the 0.15 cap, pass `--genre-target homework_answer=12000` (or accept the larger
religious share); (3) the same consultation page can give its question to forum_qa and its answer to
homework_answer (different texts and authors).

### Round 2 (branch `ar-filter-qa-r2`, 2026-12-11)

Owner decision: homework_answer capped at 12,000 (`--genre-target homework_answer=12000`). Dev build
`var/ar-filter-qa-r2` (`--workers 1`), 42 fresh samples per source (`samples --seed r2fresh`).

- **Consultation answers**: courtesy openings are removed clause by clause (`strip_opening_formulas`: thanks,
  welcome, prayers and their `وأن ...` continuations, `أحبك (الله) الذي أحببتنا فيه`, `وردا على استشارتك أقول:`,
  `نرد لك الشكر بمثله`), then the connective left in front (`فإنك` -> `إنك`, `وبخصوص` -> `بخصوص`). On the 11,460
  full-build candidates this changes 30% of the openings; formula openings (`شكرا لك`, `مرحبا بك`, `إنه ليسرنا`,
  `نسأل الله`, `فنسأل`, `فجزاك` ...) disappear from the top-40. Trailing closing paragraphs (`وبالله التوفيق`,
  `وفقك الله وسدد خطاك`, `ونشكرك على تواصلك مع إسلام ويب`; 60% of the answers ended so) are dropped
  (`strip_closing_formulas`). Fresh read 39/42 (before: openings were formula/fragment in ~30%); residual: a
  sentence that refers to the dropped prayer (`وسيأجرك الله سبحانه عن هذه النية الطيبة.`), a reader's comment
  that follows no closing formula.
- **Fatwa answers** (after the coordinator's IndexError fix): 40/42; residual: a `الإجابة:` prefix (now
  stripped), `فعلم السلوك` (the `ف` is kept when the next letters could be a root, here `عل`).
- **New `ar_fw_fatwa_q` (forum_qa)**: the asker's own question on fatwa pages when it is a long personal account
  (same rules as the consultation questions). Fresh read 39/42; residual: a page whose text starts with the
  snippet of a related fatwa before the question (2), a question that runs into the answer (1). Yield: 4% of the
  fatwa bucket rows are candidates, ~2.5 k texts after window and dedupe in a full build.
- **`ar_fw_forum_q`** (opening post of a forum thread that asks for help: `ساعدوني`, `ما رأيكم`, `عندي مشكلة` + `؟`
  + own voice): 0.1% of 6,000 rows pass (~300 for the bucket), 4 of 7 adequate: disabled. No other site with
  real user questions of >= 150 words was found in the prescan (URL scan for consult/istishara/ask/questions
  paths over all buckets: lahaonline 65 rows, the rest SEO/MT).
- **News**: `strip_news_tail` removes a trailing agency tag (`(أ .ف .ب)`, `(يو .بي .آي)`, `(وكالات)`, `(رويترز)`;
  SANAD 1,574 of 15,991 candidates), a last line that is the reporter's name (`زايد المحرمي`; Abu El-Khair 1,888 of
  24,090, also trailing sub-headings), trailing `(90).`; an item ending with `عن "وول ستريت جورنال"` is retold
  and dropped (65). Al Jazeera: `aljazeera_documents` starts `content` where the `description` (the same lead
  without the byline) starts, else strips a `<name>-<city>` dateline, a known staff byline (`زهراء مجدي`,
  `فريدة أحمد` ... read from the most frequent openings) or a given name + surname (32% of the 5,870 rows
  change); `strip_photo_captions` removes captions glued into the text (`... السياح (الجزيرة)`; 28% of the
  articles had one). An Al Jazeera excerpt now always starts at the article's start: `news_prefix` keeps the leading
  paragraphs up to a length drawn like an excerpt's (230 +- 55 words, 150-350), so a first piece failing a check
  can no longer let the excerpter fall back to a mid-report piece (`وأضاف بيان للسفارة ...`; 6 of 42 Al Jazeera
  samples before). Al Jazeera fresh reads: 34/42 before (4 bylines, 4 mid-report starts) -> 39/42 after
  (`var/ar-filter-qa-r2aj`, seed `ajfresh4`; length bins 209/201/167/123 of 700, as before); residual: sub-headings
  glued to the next word in the source (`صيد الأيامكل صباح`), one mid-report start (a first paragraph that the
  boilerplate filter removed).
- **SANAD header**: Al-Arabiya/Al-Khaleej items kept the page header (`<headline> / العربية. نت، رويترز / <lead>`,
  `الحدث. نت`, `بغداد: زيدان الربيعي ...`): `strip_sanad_header` drops it (846 of 15,991 full-build candidates);
  a reporter's name left at the start is then dropped by `glued_byline` (24). Dev build `var/ar-filter-qa-r2news`
  (seed `newsfresh2`): SANAD 40/40 clean starts and ends (before: 5 of 40 started with a headline or site tag);
  Abu El-Khair 39/40 (residual: a column that opens with `د. أحمد خالد توفيق` and its title). Length bins of the
  two (901 texts): 293/256/214/138, as in v1. `news_prefix` is used for Al Jazeera only (applied to Abu El-Khair
  and SANAD it shifted the length bins towards 150-199).

forum_qa now: `ar_fw_consult_q` (~3.5-4 k) + `ar_fw_fatwa_q` (~2.5 k) ≈ 6-6.5 k texts, all islamweb/islamqa
questions (personal, family, health, religious-practice topics).

## Candidates, not used yet (code kept, `enabled=False`)

| Genre | Source | Why not now / what it needs |
|---|---|---|
| forum_qa | FineWeb-2 `forum` (315 k rows), `qa_site` (13 k) | read and filtered, below the bar: section "forum_qa and homework_answer" |
| homework_answer | FineWeb-2 `ejabat` (5.2 k), `medical_qa` (41 k), `qa_site` | read and filtered, below the bar or tiny: section "forum_qa and homework_answer" (consultations and fatwas are used) |
| article_blog | FineWeb-2 `blog` (249 k), `magazine` minus mawdoo3 (148 k: arageek, noonpost, almrsal, mosoah, sotor …) | blogs repost news and link dumps; content farms are SEO text |
| essay | FineWeb-2 `essay_slug` minus mawdoo3 (kalamalyom, mosoah, sotor …); `RanaGaber/QALB-2015-L2` (622 learner essays, detokenizer written) | SEO farms; QALB is tokenized learner text |
| creative | `Bayanat-Labs/open-arabic-books` with an allowlist of 26 native authors who died before 2000 and no translator (filter written: `hindawi_native`); FineWeb-2 `creative_slug` (17 k: short stories, khawater, diwanalarab, aklaam) | Nahda-era register (old); crawl stories unread |
| business_marketing | FineWeb-2 `about` (`ar_fw_about`) | read 45 fresh texts after filtering: ~75% adequate (MT copy, translated copy of multinationals, gov/NGO pages, Arabic lorem ipsum); kept off, see "Academic and business" below |
| review | `arbml/BRAD` (510 k Goodreads reviews, 2016) | the owner kept LABR only; BRAD would add ~20 k long reviews |
| news | `arbml/khaleej_2004` | punctuation stripped |

## Academic and business (branch `ar-filter-acad-biz`, 2026-12-10)

Code: `sources_ar.py` sections "academic: papers and abstracts" and "business: market news, press, about";
tests in `tests/pool/test_pool_arabic.py` (paper/news/garbled/interview rules, cleaners, host and wire rules).
Dev builds `var/ar-filter-acad{,2,3,4,5}` (3 000/genre); every verdict below is on texts read after the
filters were frozen for that round and not read before (`samples --seed fresh1..4`, earlier samples excluded).

**Raw read (60-70 random rows per bucket).** `academic` (329 k): ~65% university news (deans, defences,
workshops), ~15% department/admission pages, spam and news sites with "journal" in the host, translated
science news (arabicedition.nature.com), law codes, Alukah sermons; < 10% scholarly prose (EULC thesis
abstracts, journal pages: ASJP, revues.univ-ouargla.dz, OJS, digitalcommons, repositories). `market` (130 k,
18 hosts): native Egyptian/Gulf business news, ~20% retold Reuters/Bloomberg/AFP stories (translations),
~13% off topic, ~5% tag/listing pages, share/print chrome. `press` (51 k): ~63% ministries/councils/
universities, ~10% PR-wire translations (PRNewswire, arabpressreleases, foreign companies), ~10% party
statements and agency reposts, ~18% native business press (Saudi companies, chambers of commerce).
`about` (44 k): ~33% native company pages, the rest MT, localized foreign sites, gov/NGO, biographies.

| Source | Status | Main rules | Fresh read (adequate / read) | Full-build yield (est.) |
|---|---|---|---|---|
| `ar_fw_academic` | enabled | `academic_reject`: blocked hosts (news/spam/translation/Alukah, non-Arab TLDs), page must be a paper (`paper_page`: abstract heading or "هدفت الدراسة"-type sentence), general university sites only with an abstract heading and no news wording (`not_repository`), thesis-defence news, journal blurbs/calls, garbled PDF copies, religious cap 0.8; `clean_paper_ar` starts at the Arabic abstract, drops French/English abstract, keywords, chrome, numbered items, glued words, reference list | round 1: 35/45, round 2: 33/45, round 3: 37/45, **round 4: 41/45** | ~1.8-2.4 k (whole bucket scanned) |
| `ar_asjp_abstracts` | enabled | Arabic abstract, translation marker, religious cap, garbled PDF text | 43/45, 44/45 | ~570 (whole dataset; most abstracts < 150 words) |
| `ar_fw_mominoun` | enabled (new) | mominoun.com (magazine bucket), `scholarly_reject`: interviews, event reports, calls for papers, texts from another language | 37/45, **43/45** | ~650 |
| `ar_fw_market` | enabled | `MARKET_HOSTS` (argaam, mubasher, aleqt, amwalalghad, alborsanews, cnbcarabia, tadawul), listing pages, any foreign agency/outlet named, >= 5 business words, protocol news, an Arab place/currency in the lead (translated FT/wire stories name none); `clean_business_ar` | 37/45, 40/45, **42/45**, 44/45 | ~25-30 k |
| `ar_fw_press` | enabled | Arab-ccTLD company hosts or chambers of commerce, no gov/edu/org/multinational/`ar.` editions, no PR-wire distributors, no wire/agency reposts, protocol news, listing pages, Arab anchor | 43/45 strict (glued headlines), 39/45, **41/45**, 41/45 | ~4 k |
| `ar_fw_about` | **disabled** | `about_reject` (company hosts) | ~33/45 | (~2.4 k) |

Residual problems seen in the last round: academic -- a thesis page opening with the researcher's name and
title lines (since dropped by `_PAPER_CHROME`), an Islamic preface ("الحمد لله رب العالمين ...") before a
media-studies thesis; press -- a page starting with a cut sentence ("الأعمال من البلدين .", since rejected),
"من جانبها، قالت ..." (since rejected), a photo caption written as a sentence, a sports item of a prince;
market -- an AFP-style story on Indonesian banking, an aleqt translated column (Project Syndicate style).

**ASJP full texts were tested and are not usable**: 6 pre-2022 Arabic PDFs extracted with PyMuPDF (in a
throw-away environment) give reversed or broken glyphs (presentation forms, split lam-alef, missing spaces).

**Academic cannot reach 30 k from these data: ~3 k in total** (FineWeb paper pages ~2 k + ASJP ~0.6 k +
Mominoun ~0.65 k). Checked and not useful: paper-like pages in the `magazine`, `blog`, `opinion`, `forum`
buckets (~2.3 k, mostly reposts; hekmah.org is translations), Hugging Face search (no pre-2022 Arabic
abstract/thesis corpus besides ASJP). Options: (1) a content-based FineWeb-2 rescan (any host) with
`paper_page` + the repository rule -- free, ~100 GB read, hours on this machine; (2) lower the Arabic
academic share in the genre mix (design 08 already expected ~10-15 k at best); (3) EULC/Mandumah/Almanhal
thesis abstracts exist in the hundreds of thousands but only by crawling those sites (terms of use).


| forum_qa | FineWeb-2 `forum` (315 k rows: vBulletin/phpBB/XenForo/ahlamontada), `qa_site` (13 k) | first posts are often reposted news, religious texts or ads; adult content; chrome. Filters exist (`news_repost`, `religious`, `not_conversational`, adult/spam, chrome lines) but quality not verified by reading |
| homework_answer | FineWeb-2 `ejabat` (5.2 k), `medical_qa` (41 k altibbi/webteb), `fatwa` (79 k islamweb/islamqa), `qa_site` | answers are often pasted from encyclopedias; fatwas must be capped (religion); altibbi answers mostly < 150 words. `clean_answer_ar` keeps the answer part |
| article_blog | FineWeb-2 `blog` (`ar_fw_blog`) | read 2026-12-10 (see below): 33/45 and ~34/45 fresh samples adequate after filtering; kept off |
| essay | `RanaGaber/QALB-2015-L2`; FineWeb-2 `creative_slug` essays of Diwan al-Arab (`ar_fw_literary_essay`) | QALB: 310 essays of non-native learners (L2), not native Arabic. Diwan al-Arab: 34/45, 38/45, 36/45 fresh samples adequate (news reposts, glued poems); kept off |
| creative | FineWeb-2 `creative_slug` (`ar_fw_creative`) | 35/45, 35/45, 38/45 fresh samples adequate (khawater compilations with chrome, translated stories, essays); ~1 k pages in the whole bucket; kept off |
| business_marketing | FineWeb-2 `about` (44 k), `press` (51 k), `market` (131 k: argaam, mubasher, aleqt, cnbcarabia) | about pages are short; press is mostly government news; market is business news, not marketing |
| academic | FineWeb-2 `academic` (329 k: alukah library/web/culture, OJS/journal pages, Arab `.edu`), `DarjaCore/asjp-cerist` abstracts (7.7 k pre-2022 papers, ~1.9 k Arabic abstracts, most < 150 words) | needs a paper-paragraph rule (`academic_markers` written) and reading; ASJP PDF sections not extracted (no pymupdf/pdftotext in the environment; PDFs not downloaded) |
| news | `arbml/khaleej_2004` | punctuation stripped |

## Round 2: content prescan for academic (branch `ar-filter-acad-r2`, 2026-12-10)

**Content prescan.** `fineweb_ar.content_bucket` / `prescan_content_file`, run with
`build_pool_ar.py prescan --content --out var/pool-ar-v1/prescan-content --workers 2` (resumable per parquet
file, `--merge-only --content` rebuilds the buckets; log `prescan-content/scan.log`). It reads the text of
every pre-2022 row of all 25 `arb_Arab` files (same date cut and blocklist as the URL prescan) and keeps two
buckets by what the text looks like: `academic_text` (an abstract heading or an abstract sentence --
"هدفت الدراسة", "عينة البحث", "منهج الدراسة" ... -- or >= 6 research words plus >= 3 author-year citations
`(الكيلاني، 1990)` or >= 2 paper section headings) and `narrative_text` (>= 400 words, narrative verbs
قال/نظر/ابتسم ... at >= 1 per 100 words, >= 5 dialogue marks, few links/digits/news or sermon words, few
heading lines). A row costs a few substring tests; the regexes run only on rows that pass them.
Stats: 61,977,525 rows read, 39,931,828 crawled before 2022; kept **117,956** `academic_text` and **50,128** `narrative_text` rows (3.8 GB; 6,531 blocked by the URL blocklist); 77 min with 2 workers (~10 min per file and worker, network-bound). The narrative bucket is for the creative agent and unfiltered: a read of 15 random rows
found ~3 stories (Hindawi novels -- some translated --, story sites); the rest are news with quoted speech,
interviews and features, so it needs a strict story filter.

**New source `ar_fw_academic_content`** (bucket `prescan-content/academic_text`; a bucket named
`dir/bucket` is read from a sibling prescan dir, `build.iter_prescan`). Registered after `ar_fw_academic`,
ASJP and Mominoun, so their copies win the dedupe. Rule `content_academic_reject`: the blocked hosts of
`ar_fw_academic` plus translation / research-service / Q&A hosts (hbrarabic, scientificamerican, educad,
mobt3ath, syr-res ...); popular-science news ("كشفت دراسة أمريكية حديثة", "أجرى باحثون ... دراسة"),
how-to-write-a-thesis guides, thesis-defence and award news ("حصلت الطالبة ... على شهادة", "رئيس جامعة ..."),
protocol items and reports about someone's study ("حيث أشار الدكتور"), a foreign-country adjective with no
Arab place named (retold foreign studies), journal blurbs, garbled PDF copies, religious density; the page
must open as an abstract: an aim sentence in the first 1 500 characters whose aim follows ("هدفت الدراسة
إلى/التعرف ..."; a news writer's "هدفت الدراسة 3.236 امرأة" does not count), or an abstract heading followed
by an abstract sentence, or author-year citations with paper section headings. Cleaner `clean_content_paper`:
`clean_paper_ar`, then the junk sentences before the abstract sentence in its paragraph go, and the text must
open with an abstract sentence and hold >= 3 research words in its first 1 200 characters.

Fresh reads (texts not read before, rules frozen per round): 35/45 (no opening rule) -> 38/45 -> 40/45 ->
**42/45** (last round; residual: a book-description fragment, a translated study on friendship
"شرع المؤلفون", an astronomy study using ALMA data). Enabled.

**Fixes with tests.** `ar_fw_academic`: a title + author + university glued in front of the abstract sentence
on one line (`العنف الموجه ضد كبار السن ... جامعة مؤتة، 2009 هدفت هذه الدراسة` -> starts at `هدفت`), thesis
metadata lines (`اسم الباحث:`, `عنوان الدراسة:`), one-line tables of contents, texts opening with ولكن / كما /
من هنا; fresh read 42/45. `ar_fw_press`: picture captions as the first line (`من أعمال مؤتمر العمل الدولي
...`, `خلال حفل ...`), items whose headline or first sentence has a government body as subject
(`أكد هيئة الزكاة والدخل`, `أبدت الهيئة العامة للجمارك`, `أوضح معالي أمين المنطقة`), SharePoint chrome
(`صورة ... محتوى الصفحة`).

**Academic yield (full scan, dev build at 30 000/genre).** Every source exhausted:

| Source | Rows read | Candidates | In pool |
|---|---|---|---|
| `ar_fw_academic_content` (new) | 117,956 | 5,038 | **3,434** |
| `ar_fw_academic` | 329,222 | 2,411 | 1,903 |
| `ar_fw_mominoun` | 194,844 | 855 | 833 |
| `ar_asjp_abstracts` | 21,604 | 1,512 | 564 |
| **academic total** | | | **6,734** (was ~3.3 k; 22 clusters, min 139) |

Top rejections of the new source: not a paper 61.5 k, science news 13.1 k, retold foreign study 11.8 k,
academic news 10.6 k, blocked host 4.0 k. Academic is still ~22% of the 30 k target: the rest of the
Arabic web before 2022 holds few abstracts that are not news retellings.

## Enabled after the read of 2026-12-10 (branch `ar-filter-creative`)

Method: >= 60 raw rows per bucket read (random, grouped by host), filters written, dev builds of 3000 per genre
into `var/ar-filter-creative*`, then 45 *fresh* cleaned samples per source (`build_pool_ar.py samples`, a new
seed each round, excluding every text read before). Acceptance: >= 90% adequate.

| Source | Genre | Filters | Fresh read | Full-build yield |
|---|---|---|---|---|
| `ar_hindawi_native` | creative | 130 books (`HINDAWI_CREATIVE_BOOKS`: native novels + literary prose, no translator, first published 1865-1969; no children's retellings, essays, Nights, classical authors), chapters only, harakat/footnotes/quoted verse/heading stripped | 43/45, 43/45 | ~2.9 k (one excerpt per chapter, 3.3 k chapters) |
| `ar_fw_essay_sites` | essay (expository) | slug starts with `موضوع تعبير`/`تعبير عن`/`انشاء`/`مقال عن`; news portals, Q&A and spun hosts blocked; article spinner detector; SEO self-references, TOC, colon headings, dangling openings and orphan definition lists stripped; event-news openings rejected | 37/45, 39/45 (before the last fixes), 41/45 | ~2.4 k (whole bucket) |
| `ar_fw_magazine` | article_blog | `MAGAZINE_HOSTS` (noonpost, sasapost, raseef22, ida2at, manshoor, arageek, ultrasawt, mosoah, sotor, ts3a, hyatoky, thaqafnafsak; not almrsal/thaqfya: machine-translated posts), listing pages, foreign-outlet retellings, spun texts dropped, SEO cleaning | 41/45, 42/45 | ~44 k available, quota 13.5 k |
| `ar_brad` | review | `?` for lost characters (lam-alef, digits) dropped, `. ` line joins fixed; LABR earlier in the registry wins the global dedupe (~5 k shared reviews) | 45/45 (Egyptian dialect as in LABR) | ~50 k available, quota 24 k |

Expected full build (30 k per genre): creative ~2.9 k (Hindawi only); essay ~22 k = op-eds 19.3 k (88%,
argumentative) + school essays 2.4 k + mawdoo3 0.2 k + ZAEBUC 0.1 k (12% expository; before 98/2); article_blog
~30 k with mawdoo3 ~50% (before 100%); review ~29.6 k (LABR 5.6 k + BRAD 24 k).

## Rejected (in `REJECTED`, report 15 §3)

`mohamedemam/Essay-quetions-auto-grading-arabic` (MT), `tahaalselwii/arabic-short-stories-collection-5k` (LLM-like,
2026), `riotu-lab/ArabicQA_2.1M`, `HeshamHaroon/QA_Arabic`, `FreedomIntelligence/Quora-Arabic-GPT4`,
`Omartificial-Intelligence-Space/Arabic-Quora-Duplicates`, `KFUPM-JRCAI/arabic-generated-abstracts` (LLM),
`Abdelkareem/wikihow-arabic-summarization` (translated), `milistu/AMAZON-Products-2023-Arabic`, TripAdvisor/hotels.com/
booking pages (MT; blocked hosts), `ClusterlabAi/101_billion_arabic_words_dataset` (2021-10 … 2022-05), ArabicWeb24,
OSCAR-2301 (post-2022), `statmt/cc100`, `abuelkhair-corpus/arabic_billion_words`, `khalidalt/ultimate_arabic_news`
(scripts), `arbml/Arabic_News` (broken), `arbml/arabic_100k_reviews` (no provenance), `sciencialab/arabic-papers`,
`mkurman/hindawi-journals-2007-2023` (English), OpenITI/Shamela (classical), `drelhaj/Arabic-news-and-management-corpus`,
`arbml/Arabic_Literature`, `alielfilali01/Hindawi-Books-dataset` (no translator attribution), Arabic Wikipedia
(skipped), `Rnghazawi-NLP/AR-AES` (date unverified), QALB-2014 comments, `mohammed-bahumaish/arabic-reddit` (gated),
tweet sets, FineWeb-2 dialect configs (MSA only).

## How to reproduce

```bash
export UV_CACHE_DIR=/workspace/sn32_owner/.uv-cache HF_HOME=/workspace/sn32_owner/humanizer_eval/var/hf-cache
uv run python scripts/build_pool_ar.py prescan --out var/pool-ar-v1/prescan --workers 13      # ~40 min, resumable
uv run python scripts/build_pool_ar.py build --out var/pool-ar-v1 --per-genre 30000 --min-cluster-size 300 --workers 4
uv run python scripts/build_pool_ar.py samples --out var/pool-ar-v1 --n 10
```

A collect worker occasionally dies (`BrokenProcessPool`, twice in 7 runs, while Abu El-Khair was streaming — the
`datasets` streaming threads crash a process, as already noted for the English build); every finished source is cached,
so re-running with `--reuse-candidates` resumes. Full build from the cache: ~8 min.

## Tests

`tests/pool/test_pool_arabic.py` (offline, 66 tests incl. parametrized cases): dedupe of distinct texts, spelling-variant exact dupes and
near-dupes; sentence/excerpt boundaries; repetition with Unicode tokens; harakat; Latin-word cap; adult/spam incl. false
positives; MENA PII (and English untouched); Arabic boilerplate/forum chrome; list numbering; register and dialect tag;
`term_key`; clustering of a synthetic 3-topic Arabic set (labels pass); label check (stop words, gazetteer, nisba,
digits, Latin); gazetteer + spread + name-context rules; `check_clusters` per row language; URL classifier on
percent-encoded Arabic slugs (incl. `البحث-عن` ≠ essay); MT/IGO/translation blocklist; `/ar/` localized pages;
deterministic prescan sampling; host allowlist; translation markers incl. foreign-report retellings; news repost,
religious density, conversational and academic rules; Arabic date parser; QALB detokenizer and per-source cleaners;
Hindawi allowlist. `tests/pool/test_pool_store.py`: pre-`lang` digest, `Slot` default, Arabic pool sampling, mixed-pool
refusal, relaxation never crossing languages, old parquet files read as English.

| Check | Result |
|---|---|
| `uv run python -m pytest -q -p no:warnings` (whole suite) | **732 passed**, 41 deselected (live/slow), 7 min 32 s |
| `tests/pool` + `tests/test_lang.py` | all green (English pool tests unchanged except the `lang` default in the store helpers) |
| `uv run ruff check src tests scripts` | all checks passed |
| `uv run ruff format --check src tests scripts` | my files formatted; 3 files outside the pool (`period/reveal.py`, `tests/evaluation/test_pipeline.py`, `tests/period/test_reveal.py`) are unformatted already at 66f8245 and were left alone |

## Blockers, risks, decisions for the owner

- **Five genres are empty** (60% of the mix weight). The next candidates by expected yield and risk: creative from
  Hindawi native authors (filter ready) and crawl stories; homework_answer from altibbi + ejabat + capped fatwas;
  forum_qa from forums with the conversational/repost/religious filters; business from argaam company announcements;
  academic from alukah library + ASJP abstracts. Each needs a manual read like the one above.
- **Essay is 98% op-eds** (argumentative); the production mix is mostly expository school essays. Only 227 mawdoo3 pages
  are real model essays (slug `تعبير`/`مقال`/`إنشاء`/`خاطرة`); ZAEBUC adds 121.
- **Review is small** (5.6 k, 6 clusters): fine for 0.9% of the mix.
- **Translation risk** remains the main residual risk for Arabic (report 15 §0): mawdoo3 and op-eds are native sites, but
  an op-ed can quote or summarize a foreign piece; Al Jazeera retellings are now filtered by a phrase rule only.
- **Licenses**: FineWeb-2 is ODC-BY with page texts © their authors (same status as C4 in the English pool); Abu
  El-Khair mirror has no license; LABR GPL-2.0; SANAD CC BY 4.0. Legal review needed as for English.
- The register heuristic is crude (lexicon-based); a calibration on labelled Arabic texts is open.

## Gate calibration, Arabic, 2026-12-11

Owner approved a cheap run. `scripts/arabic/calibrate_gates_ar.py` was run on 14 Arabic AI inputs: one per genre
and four academic, 173–208 words, written by `openai/gpt-5.4-mini` from Arabic prompts
(`var/arabic/pilot_inputs.jsonl`). The run used the **production** gates (`configs/gates.json`, `lang="ar"`):
judges GPT-6 Luna + Gemini 3.8 Flash, arbiter Sonnet 5.5, and `lang_overrides.ar.g3.words_per_minor = 60`.
Spent **$4.31**, plus $0.02 for the inputs. Results are in `var/calibration/gates_ar.json`, and a review sheet
for a native speaker is in `gates_ar.review.csv`.

| Gate | Variant (expected) | Arabic, 14 inputs | English reference (04b/04c, 24 inputs) |
|---|---|---|---|
| G1 | spelling / light_edit / paraphrase (pass) | 1.00 / 1.00 / 1.00 | identity, typography, light_edit 1.00; paraphrase 1.00 |
| G1 | drop / truncate / contradict / insert (fail) | 1.00 / 1.00 / 1.00 / 1.00 | 0.96 / 1.00 / 1.00 / 1.00 |
| G1 | pad (fail) | 0.93 | 0.88 |
| G2 | spelling, light_edit, paraphrase, register, format (1) | 1.00 each | 0.92–1.00 |
| G2 | language (English), dialect (Egyptian) (0) | 1.00 / 1.00 | translation 1.00 |
| G2 | genre (0) | 0.64 | 0.58 |
| G3 | spelling / light_edit / paraphrase / register (1) | 0.93 / 0.86 / 1.00 / 0.86 (rest at 0.75) | paraphrase 0.88 |
| G3 | typos_few (0.75), typos (0.5), odd_words (0.5) | 1.00 / 1.00 / 0.86 | typos 1.00, odd 0.96–1.00 |
| G3 | broken / shuffle / artifacts (0) | 1.00 / 0.93 / 1.00 | 1.00 / 1.00 / 1.00 |
| G3 | insert (1, G1's job) / contradict (1) | 1.00 / 0.57 (6 at 0: "incoherent") | 1.00 / 8 of 24 (15 at 0) |
| G3 | splice_one (0.75) / splice (0.5) | **0.07 / 0.00** (judged 1) | splice 23 of 24 |

What the results show:
- **G1 and G2 behave as in English.** Must-pass variants pass and must-fail variants fail. G2's weak spot, the genre
  change, is no worse than in English.
- **G3 levels hold for typos, odd words, broken text, shuffled sentences and artifacts.** Clean variants are judged
  1 as often as in English. The two G3 judges shared no minor slip per 100 words on the clean variants, so
  `words_per_minor = 60` stays.
- **Comma splices are not a defect in Arabic, and the judges are right to pass them.** MSA prose chains clauses with
  "،" and "و" as a matter of style, so a comma splice is normal writing there. The splice variants' expected level is
  an English assumption. The judges are not failing.
- **A contradicted fact sometimes drops G3 to 0 ("incoherent").** English shows the same thing (15 of 24). G1 fails
  these outputs anyway.

Thresholds: **no change for Arabic.** G1 and G2 stay as they are, and G3 keeps `words_per_minor = 60`. Only the
splice expectation in the calibration script is English-specific.

Judge cost: the full G1+G2+G3 pass costs about **$0.026 per Arabic output**. This is scaled from the $4.31 actual
against the $6.96 estimate. It is under the price card's `judge_quote_per_output_usd` of $0.04.

Sample size: 14 inputs gives roughly ±15 points per cell. The run was stopped there because every cell that matters
agrees with English. Expected-level misses appear only where the expectation itself is English-specific (splice) or
where English misses the same way (contradict, genre).
