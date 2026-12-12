# Arabic track: research for the pipeline (detectors, code audit, generation/gates)

Date: 2026-12-08. Repo `he-integ`, branch `arabic` (same as main at 9b617f2). This was read-only research: no paid API calls were made and no repo files were changed.
Labels: **VERIFIED** means checked in a source or by running code. **INFERRED** means reasoning or a third-party claim. Probe script: `scripts/arabic/probe_english_assumptions.py` (local functions only).

## TL;DR

1. **Detectors.** The three crown detectors (GPTZero, Pangram, Originality) officially support Arabic.
   - None of them has a language parameter; each auto-detects the language and routes non-English text to a multilingual model.
   - Winston does **not** support Arabic, and `ar` is not a valid code for it. Our code hardcodes `"language":"en"`.
   - ZeroGPT has no official documentation on Arabic. It's AI supports Arabic officially (its-ai.org main page: "99% average accuracy across English, Arabic, Spanish, French and German"; Arabic site its-ai.org/ar) — the first pass missed it, see the note under the table.
   - Billing is per whitespace word for GPTZero, Pangram (rounded up per 100) and Winston. It is "1 credit per 100 words" for Originality, which is our observation and is not documented. That matches our `word_count`. We still need to measure the vendors' Arabic word counts (`credits` / `credits_used`).
   - Vendor accuracy claims are around 99.9%. The only independent Arabic study (arXiv 2511.16690, Nov 2025) shows Originality falls from 92% to **12%** on human Arabic text that an LLM lightly polished.
2. **Code.** Several pieces break on Arabic today (all **VERIFIED** with the probe):
   - Dedup: every Arabic text gets the same hash, so the 2nd and later texts are flagged `exact_dup`. A pool build would yield about one text.
   - Clustering crashes with `empty vocabulary`.
   - Proper-noun filtering relies on capitalization, which Arabic lacks.
   - Both sentence splitters return a whole Arabic paragraph as one sentence. That breaks the G1 v2 anchors and the padding guard.
   - The G3 judge-agreement check (`_same_spot`) never matches Arabic, so G3 can only give levels 1 or 0 on Arabic.
   - The register heuristic labels every Arabic text "formal".
   - G0 already has an Arabic mode, but it is never called with `lang`.
   - `harness_items` hardcodes `lang:"en"`.
   - Winston hardcodes `language:"en"`.
3. **Scoring.** The stratum key is `genre|length_bin`.
   - Recommendation: add `lang` to the stratum key and allocate exactly 50% of slots per language. That gives a 50/50 weight by construction for both the AUROC term and the P term, and the bootstrap preserves it.
   - H, the canaries, the D-31 admission test and the 1% H-drop budget must all be per language.
4. **Models.** Jais, ALLaM, Fanar, SILMA and AceGPT are **not on OpenRouter** (**VERIFIED** in the public catalog of 471 models).
   - Cohere `command-a` and `command-a-plus` are available, but the `cohere` provider is not in our `TRUSTED_PROVIDERS`.
   - All 12 of our current generators exist on OpenRouter, and frontier models write good MSA (**INFERRED**). Keep the same generator mix, which also keeps comparability with English.
   - Topics: translate or re-generate from the English cluster labels as an interim step. The proper approach is to cluster an Arabic pool once the text normalization and stop words are fixed.

---

## Part 1: Detectors

| Detector | Official Arabic? | Claimed Arabic accuracy | Language param in API | Length limits / counting | Metering | Our code |
|---|---|---|---|---|---|---|
| **GPTZero** (crown) | Yes. 26 languages including Arabic, support page **VERIFIED** https://support.gptzero.me/articles/1682612063-what-languages-does-gptzero-support | Self-reported: FPR 0.08% and AI recall 99.98% for Arabic. Taken from a search summary of gptzero.me/news/multilingualdetection, which now returns 404, so this is **INFERRED/weak**. | **None.** Docs say "The language is detected automatically… non-English text is scanned with the multilingual model" (**VERIFIED** https://docs.gptzero.me/api-reference/). Versions are passed as `modelVersion`; we send `version:"2026-11-04-base"` (vendors.py:180,194). | Max 150,000 characters (else 400). No documented minimum. | 1 credit per word, per support article (**VERIFIED** per agent https://support.gptzero.me/articles/8011707113-how-are-credits-used-calculated). Our card: $0.15 / 1000 words. | **Must test:** does the pinned `-base` version apply to Arabic, or does Arabic go to a multilingual model that reports another `version`? The version check (conditions.py:185-195) compares the run's version set with H's, so mixed-language runs are fine as long as both languages appear in H. |
| **Pangram** (crown) | Yes. 24 languages including Arabic (**VERIFIED** https://www.pangram.com/knowledge-hub/what-languages-does-pangram-work-on) | Self-reported for Arabic (**VERIFIED** https://pangram.com/blog/pangram-multilingual-v2): accuracy 99.95%, FPR 0.10%, FNR 0%. Human FPR per corpus: AR-AES 0%, Wikilingua 0.58%, XL-SUM 0%. The AI test texts were 2024 GPT-4o/Claude 3 texts, with no paraphrase or humanizer, so this is an easy test (**INFERRED**). | **None.** `POST /task {text, model, public_dashboard_link}` (**VERIFIED** https://docs.pangram.com/api-reference/ai-detection.md). A third-party summary (unverified) says unsupported languages return "Unsupported Language". | Windowed scoring; no documented minimum. | $0.05 per 100 words, rounded up per text (matches price_card). | Pangram's window `token_length` weighting (vendors.py:417) is language-neutral. |
| **Originality.ai** (crown) | Yes. 31 languages including "Modern Standard Arabic" (**VERIFIED** https://help.originality.ai/en/article/multiple-languages-how-to-use-multi-language-ai-detection-13e5plo/) | Vendor study, 2025-11 (https://originality.ai/blog/ai-detection-arabic-study): near 100% on academic abstracts from ALLaM, Jais, Llama 3.1 and GPT-4; human FPR 1.09% (academic) and 4.37% (social). Independent (arXiv 2511.16690): 92% on unpolished text, **12%** on lightly LLM-polished human text. | `aiModelVersion`: `model-5.0` and `model-5.0-max` include automatic language detection. `multilang` is being retired around **2026-12-11** (**VERIFIED** https://docs.originality.ai/llms.txt). Our `model-5.0` is correct. | No documented minimum. | 1 credit per started 100 words (our observation, vendors.py:38). Pricing page not verified. | Fine. Check that `ai.model` in the answer is still `model-5.0` for Arabic, otherwise the answer is treated as an error. |
| **Winston AI** (not in crown) | **No.** The 23 supported languages exclude Arabic. Unlisted languages "may be scanned" but are "not a validated detection result" (**VERIFIED** https://help.gowinston.ai/article/which-languages-does-winston-ai-work-with) | none | `language`: default `auto`, 23 codes, `ar` is invalid (**VERIFIED** https://docs.gowinston.ai/api-reference/v2/ai-content-detection/post.md). `version` now defaults to 5.3; we pin 5.2. | Minimum 300 characters; under 600 characters is "unreliable". | 1 credit per word (`credits_used`). | vendors.py:336 hardcodes `"language":"en"`. Winston is unusable for Arabic. |
| **ZeroGPT** (dropped from crown) | No official source. A third-party claim says "50+ languages". | none official. Evaluated on Arabic in arXiv 2511.16690 (worse than Originality). | none documented | 5k–15k characters on the web plan (conflicting sources) | API price "on request". | n/a |
| **It's AI** (sim proxy only, D-33) | **Yes** (VERIFIED 2026-12-08 on its-ai.org/en: "Multilingual Support — 99% average accuracy across English, Arabic, Spanish, French and German"; Arabic site its-ai.org/ar; footer link "Arabic AI Detector" → /en-ae) | 99% average over 5 languages (vendor) | not visible: the API docs (docs.its-ai.org, Postman) render only with JavaScript | unknown | per word (web plans) | Proxy for Arabic simulations is available; calibrate on Arabic H. |

*Why the first pass missed It's AI's Arabic support:* the web search found only third-party reviews (its-ai.org pages did not rank for "its-ai.org Arabic support"); docs.its-ai.org is a Postman page whose HTML holds only the title, so a fetcher without JavaScript sees no content; the sitemap has french/german/spanish-ai-detector pages but no arabic-ai-detector page (the footer link goes to /en-ae); the statement sits in one line of the main page, not on a "supported languages" page.

**Pricing for Arabic.** All the crown vendors bill per whitespace word, which is the same unit as our `word_count` and the price card.

Arabic attaches clitics (و، ف، ب، ل، ال and pronoun suffixes) to words, so the same content takes about 20–30% fewer whitespace words (**INFERRED**, standard estimate). An Arabic text of N words is therefore slightly cheaper per unit of content.

Risk: a vendor might count Arabic words differently from `split()`, for example by splitting on clitics or punctuation. Winston already over-counts English by 1.5–3.4% (vendors.py:43-45). **Action:** score about 10 Arabic H texts on each crown vendor (a few cents) and compare `credits` / `credits_used` with `word_count`.

Judge tokens are a separate issue. Arabic produces about 1.5–3x more tokens per word than English (**INFERRED**, tokenizer-dependent). Check that `judge_quote_per_output_usd: 0.04` (configs/price_card.json) still bounds an Arabic output.

**Refusal risk (code).** pipeline.py:310-327 treats a text-level 400/404/413/415/422 from a detector as the miner's fault, so the output counts as **caught**. Pangram reportedly answers "Unsupported Language", and any vendor may reject dialect-heavy or short Arabic. If that happens on Arabic outputs they would all count as caught, and refused H texts would push past the 1% H-drop budget (context.py:116-120). This needs a smoke test on each crown vendor before launch.

**Public studies on detector performance in Arabic, 2023–2026**
- arXiv **2511.16690** (King Saud University, Nov 2025), *AI Text Detectors and the Misclassification of Slightly Polished Arabic Text*. **VERIFIED** abstract.
  - Setup: 800 articles, plus Ar-APT (400 human articles polished by 10 LLMs under 4 settings).
  - Best LLM detector: Claude-4 Sonnet, 83.51%, dropping to 57.63% on LLaMA-3-polished text.
  - Originality: 92%, dropping to **12%** on Mistral- or Gemma-3-polished text.
  - Also evaluated: ZeroGPT, Smodin, Isgen. GPTZero and Pangram were not tested.
  - Relevance: Arabic detectors are very sensitive to light LLM editing, in both directions.
- **AraGenEval / ARATECT** shared task (ArabicNLP 2025), https://aclanthology.org/2025.arabicnlp-sharedtasks.1.
  - 72 teams.
  - The 5th-place team reached F1 0.77 with XLM-R and 0.73 with CAMeLBERT (https://arxiv.org/abs/2510.20610).
  - Conclusion: open Arabic detection is far from solved.
- **ALHD** (arXiv 2510.03502): fine-tuned BERTs often score above 90% in-domain. The cross-generator drop was not verified.
- **M4 / M4GT-Bench** (arXiv 2402.11175) includes Arabic. Per-language numbers were not extracted.
- Review arXiv 2505.08004 (2023-era data): GPTZero reached about 60% on Arabic human text, and **diacritized human text lowered accuracy**. This matters for the G0 diacritic stripping (N1 below).
- Turnitin added Arabic AI detection (press release), but it is not one of our detectors.
- Not read: AbjadNLP 2026 papers (aclanthology 2026.abjadnlp-1.60 and 1.68).

**Implication.** The vendors' Arabic claims come from easy, old test sets. The D-31 admission test (AUROC ≥ 0.9 on raw AI vs H) **must be run on Arabic** with our generators and our Arabic H before the track opens. Spec D-59 already requires "≥ 2 detectors admitted".

## Part 2 — Code audit: English-specific assumptions (branch `arabic`, identical to main as of 9b617f2)

Context: spec D-59 (docs/spec.md:175) says "English only in v1. Arabic is a separate track later, after >= 2 detectors are admitted". D-31 (spec:87) admission = AUROC(raw AI vs human) >= 0.9, so it must be re-run **on Arabic** per detector.
Crown detectors today: `CROWN_DETECTORS = ("gptzero", "pangram", "originality")` (detectors/registry.py:24).

All "VERIFIED" rows were checked by running a probe on Arabic text (scripts/arabic/probe_english_assumptions.py) or by reading the code; "INFERRED" = from reading only.

### 2.1 Pool (human reference H)

| # | file:line | What it does now | Arabic problem | What Arabic needs | Effort |
|---|---|---|---|---|---|
| P1 | pool/clean.py:32-33, 243-245, 463-464 | `FilterConfig.lang="en"`, `is_english()` uses langid, reject reason `not_english` | langid supports `ar` (verified: `detect_language` -> `('ar', 1.0)`), so only config | Set `lang="ar"` per source; rename `is_english`->`is_lang`; reason `wrong_lang`. Watch: langid tags dialectal Arabic as `ar` too — MSA-vs-dialect filter is NOT provided (would need e.g. CAMeL/ADI dialect ID if we want MSA only) | S (M with dialect filter) |
| P2 | pool/clean.py:64, metadata.py:64, detectors/base.py:14, context.py:73, generate.py:258, normalize.py:185 | `word_count = len(text.split())` everywhere (pool window 150-350, length bins, generation length check, G0 cap, billing) | Works mechanically (Arabic is space-separated) but Arabic words carry clitics (و، ب، ال، ل + pronoun suffixes): same content = roughly 20-30% fewer whitespace words than English (INFERRED; standard estimate). 150-350 "words" Arabic ~= 190-450 English-equivalent | Keep whitespace words as the single unit (detectors bill by whitespace words too) but define a language-specific window/bins, e.g. Arabic 120-280 or keep 150-350 and accept longer texts. Decide once, before pool build | S |
| P3 | pool/clean.py:249, 266-267 (`_SENT_SPLIT` needs `[A-Z0-9]` after `.!?`) | splits over-long paragraphs into sentences for excerpting | VERIFIED: Arabic paragraph -> 1 sentence; Arabic `؟` (U+061F) not a terminator | `(?<=[.!?؟…])\s+` without the capital-letter lookahead for `ar` (Arabic has no case); optionally `؛` | S |
| P4 | pool/clean.py:224-226 | type/token ratio over `[a-z']+` | VERIFIED: Arabic -> no tokens -> check skipped (a 12x repeated paragraph passed `check_quality`) | Tokenize with `\w+` (Unicode) for `ar`, ideally after light normalization (P8) | S |
| P5 | pool/clean.py:215-216 | caps ratio `max_caps_ratio` | Arabic letters never `isupper` -> always passes (harmless, but no "shouting" filter) | nothing (or skip) | — |
| P6 | pool/clean.py:211-214 | alpha ratio | Arabic letters are `isalpha` (OK). Diacritics (harakat, Mn) are NOT alpha -> heavily vocalized text (Quran/poetry) is penalized — acceptable/desired | none | — |
| P7 | pool/clean.py:69-91 (PII) | email/URL/US phone/SSN/@handle regexes | Arabic-Indic digits `٠-٩` not matched by `\d`? — Python `\d` DOES match Unicode digits, so US-format phones in Arabic digits match; Gulf/Egypt formats (+971 5x xxx xxxx, 01x xxxx xxxx) mostly caught by the `\+\d{1,3}` branch only when `+` is present. Arabic "national ID" formats absent | Add MENA phone patterns (e.g. `0\d{9,10}`, `05\d{8}`), Egyptian 14-digit national ID, Saudi 10-digit ID | S |
| P8 | pool/clean.py:377-386 (`_dedupe_key`, `_shingles`) | exact-dup key over `[^a-z0-9]`, MinHash shingles over `[a-z0-9']+` | **VERIFIED CRITICAL**: every Arabic text gets the same key (empty) and the shingle set `{''}` -> 2nd Arabic text onward rejected as `exact_dup`/`near_dup`. An Arabic pool build would produce ~1 text | `ar` normalization: remove tatweel U+0640 and harakat U+064B-065F/U+0670, unify alef أإآٱ->ا, ى->ي, ة->ه (dedupe only), Arabic-Indic digits->ASCII, then tokenize `\w+`. Reuse gates/normalize.py `_AR_*` tables | S |
| P9 | pool/clean.py:125-143 (`_BOILERPLATE_LINE`, `_BYLINE`, `_WIDGET_LINE`) | English boilerplate: "click here", "By Jane Doe", "subscribe", "all rights reserved" | Arabic equivalents never stripped: "اقرأ أيضا", "اشترك", "جميع الحقوق محفوظة", "بقلم ...", "المصدر:", "تابعونا على", "شارك", "إعلان", "انقر هنا" | Add an Arabic list per source family (news sites esp.) | S-M |
| P10 | pool/clean.py:162-185 | placeholders, markup, code, identifiers, list lines | Language-neutral mostly. `_LIST_LINE` misses Arabic-Indic numbering `١.` / `أ)` | add `[٠-٩]{1,2}[.)]` and Arabic letter bullets | S |
| P11 | pool/clean.py:47, 58 | zero-width removal incl. ZWNJ/ZWJ | fine for Arabic (ZWNJ matters for Persian, not Arabic) | — | — |
| P12 | pool/metadata.py:1-12, 81-127 (`register_score`) | English contractions, I/you, colloquial list, -tion nominalizations, connectors, `[A-Za-z']+` | **VERIFIED**: Arabic -> score 0.0 -> every Arabic text "formal" (threshold `> 0`, l.169). Register stratum degenerates; generation always appends "Use a formal tone." | Arabic heuristic: dialect markers (مش، ايش، شو، هيك، عشان، دلوقتي، كده، يعني، بدي) -> informal; first/second person (أنا، أنت، نحن، ـني، ـك) ; `!`/`؟`/emoji; formal: masdar patterns (تفعيل/استفعال/مفاعلة), connectors (إلا أن، وبالتالي، علاوة على ذلك، فضلا عن، حيث، كما أن، من ناحية أخرى). Or: LLM label once at pool build (cheap, public metadata only) | M |
| P13 | pool/metadata.py:21-58 | `LENGTH_BINS` 150-199…300-350; `DEFAULT_GENRE_PROPORTIONS` measured on 2000 English prod texts | Bins are word-based (see P2). Genre mix is English prod data; Arabic prod mix unknown | per-language `length_bins` and `genre_proportions` in config (configs/period.json) | S |
| P14 | pool/cluster.py:24-26 (`_LABEL_TERM=^[a-z]{3,}$`, `_TOKEN_PATTERN` ASCII) | TF-IDF tokens and label terms ASCII-only | **VERIFIED**: Arabic -> `ValueError: empty vocabulary` (both `TfidfSvdEmbedder` and `cluster_terms`) — clustering crashes | Unicode token pattern `(?u)\b\w\w\w+\b` after Arabic normalization (+ optional light stemming: strip ال/و/ب/ل prefixes, ة/ات/ين/ون suffixes, or ISRI stemmer from nltk; or CAMeL Tools lemmatizer) | M |
| P15 | pool/cluster.py:29-49 (`stop_words`) | sklearn ENGLISH_STOP_WORDS + `_EXTRA_STOP` | no Arabic stop list | Arabic stop list (nltk `stopwords.words('arabic')`, ~700 words, or `arabicstopwords` package) + Arabic generic extras (قال، كان، يمكن، أيضا، جدا، بعض، كل، هذا، هذه، التي، الذي، عام، سنة، يوم) | S |
| P16 | pool/cluster.py:114-156, build.py:496-498 (`capitalization_ratios`, `proper_terms`) | proper-noun filter by capitalization (names/places/brands excluded from public cluster labels — a privacy/leak guard of D-51) | **Arabic has no case** -> `capitalization_ratios` returns {} (verified: 0 entries) -> with the default `caps.get(t, 1.0)` every Arabic term is treated as proper -> all labels "general" (after P14 fixed) | Replace with an Arabic NER pass (CAMeL Tools NER, or Stanza `ar` NER, or an LLM "is this a generic word?" filter over the candidate label terms only — labels are public anyway) and/or a document-frequency rule (a term in many clusters/genres is generic). Simplest robust option: let the label be produced by the LLM from top terms with an explicit "no proper names" rule, then check against NER | M-L |
| P17 | pool/cluster.py:314-337 (`check_label`) | label must be `^[a-z]{3,}$` terms, no uppercase/digits | Arabic labels fail `non_generic_term` | language-aware `_LABEL_TERM` (`^[ء-ي]{3,}$` for ar) | S |
| P18 | pool/build.py:463-499, store.py:34-40 (`Slot`) | strata = (genre, cluster_id, cluster_label, length_bin, register); clustering per genre | no `lang` dimension; records have no `lang` field (metadata.py:131-145); `Source` has no `lang` (sources.py:1060) | Add `lang` to `Source`, `TextRecord`, `Slot`, `SLOT_FIELDS`, `_LEVELS` (store.py:127-131) and `context.stratum()`; cluster per (lang, genre). Simplest operationally: a **separate Arabic pool directory** with the same schema + `lang` column, and `sample_slots` per language | M |
| P19 | pool/sources.py:38 (`CUTOFF=2022-01-01`) | pre-ChatGPT cutoff | applies equally; Arabic sources must have row dates or be pre-2022 datasets | new Arabic sources (see Part 3.4) | L (data work) |
| P20 | pool/viewer.py:63 | `<html lang='en'>` | RTL display | `dir="auto"` | S |

### 2.2 Period generation (AI inputs)

| # | file:line | What | Arabic needs | Effort |
|---|---|---|---|---|
| G1 | period/generate.py:40-44, 204-222 (`TOPIC_SYSTEM`, `propose_topics`) | English topic prompt, input = English cluster label | Arabic topics should be in Arabic (topic/audience/stance strings are spliced into the template). Add "Write topics in Modern Standard Arabic, relevant to Arabic-speaking readers (Arab world contexts)". See Part 3.3 for label source | S |
| G2 | period/generate.py:50-117 (`GENRE_TEMPLATES`) | English user-like requests, incl. "for school", "my dissertation", "Q&A site" | Need Arabic templates written by a native speaker in the way Arab users actually prompt (most ask in Arabic; many mix English terms). Decide: Arabic prompt -> Arabic text (realistic) vs English prompt "write in Arabic" (less realistic, worse quality). Recommend Arabic prompts, genre-equivalent (مقال، بحث/ورقة علمية، مقدمة بحث، ملخص، منشور مدونة، رد في منتدى، إجابة واجب، وصف منتج، رسالة) | M |
| G3 | period/generate.py:118 (`REGISTER_HINT`) | " Use a formal tone." / " Keep it casual." | Arabic: "استخدم الفصحى بأسلوب رسمي" / "بأسلوب بسيط غير رسمي" — note "casual" Arabic tends to drift to dialect; decide whether informal = simple MSA or dialect (detector support is MSA-centric; G2 STYLE gate checks "same register") | S |
| G4 | period/generate.py:120-133 (`_PREAMBLE`, `_TITLE`, `_OUTRO`) | strips "Sure, here's…", "Hope this helps", markdown titles | Arabic wrappers not stripped: "بالتأكيد! إليك…", "إليك مقالاً…", "بالطبع،", "حسناً،", "آمل أن يكون هذا مفيداً", "أتمنى أن…", "لا تتردد في…", "إذا كنت بحاجة إلى…". Models also put English preambles before Arabic text. Title regex works (markdown) but Arabic "العنوان:" missing | S |
| G5 | period/generate.py:179-184, 256-262 | target words from length bin; accept if 0.7-1.4x; retry appends " Keep it to about {words} words." | Word target in Arabic prompt ("في حدود {words} كلمة"); LLMs count Arabic words less accurately (INFERRED) — expect more retries; English retry suffix must be Arabic | S |
| G6 | period/generate.py:143, configs/period.json:max_tokens 4000 | token budget | Arabic costs ~1.5-3x tokens per word vs English depending on tokenizer (o200k/Gemini/Claude better, Llama-2-era worse) — 350 Arabic words ~ 600-1100 tokens + reasoning; 4000 is fine; the default 1200 (GenConfig) would be tight | S |
| G7 | period/build.py:130-150 | item dict has no `lang`; `id` = sha of text | add `"lang"` to item and slot; manifest `lang_counts` | S |
| G8 | evaluation/context.py:78 | `harness_items` hardcodes `"lang": "en"` | pass `it["lang"]` (the miner contract already has a `lang` key: harness/run.py:100) | S |
| G9 | period/build.py:108-119 (facts at build) | facts extracted by `facts_model` + 2 validators (G1 v2) with sentence numbers from `meaning.split_sentences` | see J1: Arabic sentences are not split -> anchors = whole paragraphs | depends on J1 |

### 2.3 Gates

| # | file:line | What | Arabic problem | Needs | Effort |
|---|---|---|---|---|---|
| N1 | gates/normalize.py:107-111, 132-150 | G0 already has an `lang=="ar"` branch: strips tatweel, ALL harakat, maps Persian look-alikes, Arabic-Indic digits -> ASCII | **Not wired**: evaluation/pipeline.py:274 calls `normalize(raw)` without `lang` -> Arabic outputs get the English path (verified: tatweel and diacritics survive). Also: (a) in `ar` mode the Latin homoglyph fix is skipped entirely (a mixed text with Cyrillic-in-Latin words escapes) — run both; (b) `_AR_LOOKALIKES` has a no-op entry `"ي": "ي"` (normalize.py:110); Farsi yeh/keheh are covered, but not `ى`/`ي` final-yeh swaps (legit spelling variation in Egypt) — fine to leave; (c) digit conversion + diacritic stripping changes what detectors see: **the AI inputs and H must get the same `ar` normalization** (at period build / H scoring), otherwise "has ASCII digits, no harakat" becomes a signal that separates outputs from H | Pass `it["lang"]`; normalize H and inputs with the same function at build; decide if stripping all harakat is desired (detectors may score vocalized text differently; humans rarely vocalize except shadda/tanwin-alef) | S |
| N2 | gates/normalize.py:159, 181-194 (`apply_length_limit`) | 1.3x input words, `_SENT_END` `[.!?…]` | `؟` missing -> truncation falls back to mid-sentence | add `؟` | S |
| J1 | gates/meaning.py:43-74 (`split_sentences`: `_END` + `_NEXT_OK=[A-Z0-9]`, English `_ABBREV`) | sentence anchors for G1 v2, the "unchanged sentence" shortcut, `embellished_allowed(n_src_sentences)`, `MAX_SENTENCE_RATIO` (judges.py:253, 482-484) | **VERIFIED**: an Arabic paragraph is ONE sentence. Effects: facts anchored to whole paragraphs; padding guard `max(2, ceil(0.2*n_sentences))` collapses to 2 for most texts; precision judge labels whole paragraphs (one added fact -> whole paragraph "added"); output-sentence-ratio guard is meaningless | Arabic splitter: split after `[.!؟?…]` (+ optionally `؛`) followed by whitespace, no case lookahead; Arabic abbreviations are rare (د. = Dr., م. = AD/engineer, هـ = AH, ص. = page, ق.م) — handle `د.`, `أ.د.`, `م.`, `هـ.`, `ق.م.` | S-M |
| J2 | gates/judges.py:217-224 (`_WORD=[a-z0-9']+`, `_same_spot`) | G3 consensus: a defect counts only if both judges quote the same spot (>= half shared words) | **VERIFIED**: Arabic quotes -> empty word sets -> `_same_spot` always False -> no shared defects -> Arabic outputs can never get 0.75/0.5 from G3, only 1 or 0 (severe/incoherent). Systematically lenient vs English | `\w+` Unicode + Arabic normalization (strip harakat, unify alef/yeh/teh-marbuta) before comparing | S |
| J3 | gates/judges.py:226-283 (`_PUNCT_MAP`, `_norm_ws`, `quote_in`) | verbatim-quote check for G1 grounding/injection quotes | VERIFIED: a judge quote that drops the Arabic comma `،` fails (`quote_in('قال الوزير إن المشروع', 'قال الوزير، إن …') == False`). Judges frequently drop/alter harakat, use `,` vs `،`, `?` vs `؟`, `«»` vs `""`, hamza/alef variants | for `ar`: strip harakat+tatweel, map `، ؛ ؟ « »` to ASCII equivalents, unify alef forms in both haystack and quote; add `،؛؟` to the strip set (judges.py:273) | S |
| J4 | gates/judges.py:286 (`_SENT_SPLIT` in `expand_to_sentences`) | widen a quote to full sentences | no `؟`; fine otherwise | add `؟` | S |
| J5 | gates/judges.py:147-215, meaning.py:131-205 (all system prompts) | English prompts; FACTS: "Opinions become 'The author argues that ...'"; NATURAL: English defect taxonomy (spelling, run_on, thesaurus-like word) | Strong judges handle Arabic input with English instructions well (INFERRED from multilingual benchmarks; must be calibrated). Add explicit lines: "Facts must be written in the document's language" (otherwise the fact list is English and grounding quotes must be found cross-lingually -> more 'omitted' errors); for G3: "Text may be in Modern Standard Arabic; judge by MSA conventions; do not flag missing diacritics, alef-hamza variation (ا/أ/إ), ى/ي or ه/ة spelling variation, Arabic vs Latin punctuation, Western vs Arabic-Indic digits as errors" (these are ubiquitous in human Arabic writing and would otherwise produce floods of 'introduced_error' minors). STYLE: "same language" — also "same variety (MSA vs dialect)" | M (incl. a re-calibration like report 04b/04c on ~100 Arabic pairs) |
| J6 | configs/gates.json:g3 (`words_per_minor: 75`) | minor slips allowed = max(3, ceil(words/75)) | fewer Arabic words per content -> ~20-30% fewer allowed minors | per-language `words_per_minor` (~60 for ar) or calibrate | S |
| J7 | judges.py:649, meaning.py:560 (`len(s.split()) >= 4`, `len(output.split())`) | word heuristics | fine mechanically | — | — |

### 2.4 Detectors, billing, conditions

| # | file:line | What | Arabic issue | Needs | Effort |
|---|---|---|---|---|---|
| D1 | detectors/vendors.py:336 | Winston body hardcodes `"language": "en"` | would score Arabic as English (Winston not in crown now) | pass `lang` per text (vendor API needs per-request language) | S |
| D2 | detectors/vendors.py:194, 275-277, 394, 486, 231 | GPTZero `{"document","version"}`, Originality `aiModelVersion=model-5.0`, Pangram `model=pangram-4.1`, It's AI, ZeroGPT: no language field | Whether the pinned model versions score Arabic at all/which model routes it — see Part 1. If a vendor needs a different model name for non-English (e.g. a multilingual model), the detector must be **per-language configured** (`config`/`VERSION` per lang) and versions pinned per language | `VendorDetector.score(texts, lang)` or one detector instance per (vendor, lang) — e.g. names `gptzero`/`gptzero_ar` | M |
| D3 | detectors/vendors.py:27-50 (cost fns), configs/price_card.json, billing/prices.py:55-60, 140-160 | everything metered in whitespace words (`word_count`) | If a vendor bills Arabic by its own word count (tokenizer/char based) our quotes may undercharge; Winston docstring already notes +1.5-3.4% word discrepancy in English. Must measure Arabic credits used vs `word_count` on a few texts (Originality returns `credits`, Winston `credits_used`) | measure; add per-language multiplier on the card if needed (a card change = new version/sha) | S |
| D4 | billing/prices.py:146-148, price_card.json `judge_quote_per_output_usd: 0.04` | judge cost cap per output | Arabic tokenizes to ~1.5-3x more tokens per word -> judge cost per output higher (INFERRED). Check that 0.04 still bounds an Arabic output; else per-language cap | S |
| D5 | evaluation/pipeline.py:310-327 (`_TEXT_REFUSALS = 400/404/413/415/422` -> output counts as caught) | a text-level 4xx = miner's fault -> score +inf | **Risk**: a vendor that answers 400/422 "unsupported language" or "not enough words" for an Arabic text would make every Arabic output "caught" (and an H text refused -> dropped from H with a 1% budget, context.py:116-120, else load fails). Arabic must be smoke-tested on each crown detector for error answers before launch | S (test) |
| D6 | evaluation/conditions.py:142-145 (`pick_canaries`: 2 H texts closest to 0.5 per detector) | canaries guard model changes | with mixed H the 2 canaries may both be English; a vendor can change only its non-English model/routing unseen | pick canaries per (detector, lang) — `CANARIES_PER_DETECTOR` per language | S |
| D7 | detectors/vendors.py:309-332 (Winston MIN_CHARS=300) | too-short outputs counted caught | Arabic 150 words ~ 850+ chars (measured 5.8 chars/word incl. spaces on MSA sample) — no issue | — | — |
| D8 | harness/run.py:24 (`MAX_CHARS=20_000`) | output cap | fine (Arabic 455 words ~ 2.7k chars) | — | — |
| D9 | detectors/vendors.py:287-289 (Originality sentence-weighted score by `split()`) | candidate score | fine | — | — |

### 2.5 How S aggregates (where a 50/50 language weight plugs in)

Verified from code:
- Stratum = `f"{genre}|{length_bin}"` (evaluation/context.py:30-31), same for outputs and H (context.py:236).
- Per detector d: `AUROC_d` = Mann-Whitney inside each stratum, averaged with weights = share of the submission's outputs in that stratum (scoring/metric.py:144-186). Strata without H are excluded.
- `P_d` = mean over kept outputs of `q_i * (1 - score_i)` — a plain pooled mean, no stratum weights (metric.py:441).
- `E_d = 0.5 * 2*min(0.5, 1-AUROC_d) + 0.5 * P_d` (metric.py:230-240); `S = softmin_{p=-4}(E_1..E_D)` (metric.py:446).
- Crown/bootstrap resamples within strata, keeping stratum sizes (scoring/bootstrap.py:1-21, 72-73), so any language dimension must be part of the stratum key to be preserved by the bootstrap.
- Item counts per genre follow `genre_proportions` via `sample_slots` (store.py:104-121) and H is drawn per slot with `human_factor` (period/build.py:153-154).

Options:
1. **Pooled with lang in the stratum** (recommended, smallest change): stratum = `lang|genre|length_bin`; draw exactly 50% of the period's slots per language (sample_slots per language with that language's genre mix). Then AUROC weights by outputs = 50/50 by construction, `P_d` pooled mean = 50/50, bootstrap preserves it. Each output is compared only against same-language H (needed: detectors' score scales differ by language — e.g. Arabic humans may score systematically higher/lower — and cross-language pairs would make AUROC meaningless). Changes: `stratum()`, `Slot`, `_LEVELS`, slot sampler, item `lang`. Effort M.
2. **Per-language E_d then weighted mean per detector, then softmin**: needed only if counts per language are unequal or the weight must differ from the count share (e.g. 50/50 with 60/40 items because Arabic generation fails more). Requires explicit stratum weights in `stratified_auroc_detail` and a weighted `P_d`, plus the bootstrap's weight arrays (bootstrap.py ~l.150-160). Effort M-L.
3. **Per-language S, then average**: `softmin` per language then 0.5/0.5 — different semantics (a detector weak on Arabic only drags the Arabic half). Not recommended unless the detector set differs per language (e.g. a detector admitted for English but not Arabic, D-31): then option 3 is the natural choice because each language has its own detector set and softmin. Effort M.

Note: if a detector is admitted (D-31) for one language but not the other, options 1-2 break (E_d must exist for every detector in every language). Decide whether the crown requires the same 3 detectors for both languages.

### 2.6 Human reference H and AUROC per detector — per language?

Yes, verified necessity: AUROC is computed within strata, H texts are drawn per slot (store.py:134-201, relaxing to (genre, length_bin)), H scores per detector cached (context.py:200-236). With `lang` in the stratum key and in `_LEVELS` (so relaxation never crosses languages), H becomes per-language automatically. Also: the D-31 admission test (AUROC >= 0.9 on raw AI vs human) must be run per language, and canaries per language (D6). The 1% H-drop budget (`_max_dropped`, context.py:116-117) should be per language.

---

## Part 3: Arabic generation and gates

### 3.1 Current generators (configs/period.json)
All 12 slugs exist on OpenRouter today (**VERIFIED** against the catalog): gpt-5.4 / 5.4-mini / 6-sol, gemini-3.6 / 3.5-flash, claude-sonnet / haiku-5.5, grok-4.7, mistral-large-4-0, deepseek-v4-pro, qwen3.8-27b, qwen3.7-plus.

Arabic quality of each (**INFERRED**: I could not retrieve leaderboard tables for these model versions):
- **OpenAI, Google, Anthropic:** strong MSA, the reference tier on AraGen/OALL-style leaderboards in earlier generations.
- **DeepSeek:** strong. DeepSeek-V3 ranked 3rd on AraGen at launch (**VERIFIED** via an HF post).
- **Qwen3 family:** officially multilingual (119 languages including Arabic). The small 27b model may produce more calques, English loanwords or occasional dialect.
- **Mistral Large:** decent, though Mistral's Arabic-specialized model (Saba) is not on OpenRouter.
- **Grok:** acceptable but unbenchmarked.

Recommendation: keep the **same generator mix** for Arabic. Arabic outputs then come from the same model distribution miners face in production, and English and Arabic stay comparable.

Run a pilot of about 20 texts per model (cost under $2). Have a native speaker spot-check for:
- dialect leakage,
- translationese,
- English words left in Latin script,
- "خاتمة" / "في الختام" templated endings.

Drop or down-weight models that fail.

### 3.2 Arabic-specialized models
Jais, ALLaM, Fanar, SILMA, AceGPT and Command R7B Arabic are **not on OpenRouter** (**VERIFIED**: the public `/api/v1/models` list of 471 models has none of them).

Available alternatives:
- `cohere/command-a`: $2.5 / $10 per M tokens, with multilingual focus.
- `cohere/command-a-plus`: $0.30 / $1.50 per M tokens.
- Both need **"cohere" added to `TRUSTED_PROVIDERS`** (llm/openrouter.py:31-44) for HIDDEN routing.

Is adding Arabic-native models worth it? Their share of real Arabic user traffic is small: most Arabic users use ChatGPT or Gemini (**INFERRED**). The vendor study above used ALLaM and Jais as generators, which suggests detectors already see them.

Suggestion: add Command A at a small weight (about 5%) if Cohere passes the data-policy review. Skip self-hosting Jais/ALLaM unless the owner wants that diversity. If so, Fanar has its own API and ALLaM is on IBM watsonx / HF, and neither offers OpenRouter-style ZDR routing.

### 3.3 Topics for Arabic slots
Options:
1. **Translate the English cluster labels.** Have the topic model propose topics in MSA for an Arabic audience, given an English label plus `lang=ar`.
   - Cheap and immediate.
   - Requires no Arabic clustering, so P14–P17 can wait.
   - But slot metadata (genre, cluster, length, register) must come from an **Arabic** pool for the H draw. The H stratum would then be the Arabic pool's (genre, length_bin) with relaxed cluster matching. In other words, topics would not match the Arabic H topics, which weakens D-51/D-54 "same strata" matching.
2. **Cluster the Arabic pool** (recommended target).
   - Requires P8, P14, P15 and an Arabic proper-name filter (P16).
   - Cluster labels are Arabic generic terms. The topic model receives the Arabic label and writes Arabic topics.
   - Matching then mirrors English exactly.
   - The topic model (claude-haiku-5.5) handles Arabic JSON output fine (**INFERRED**). Add to `TOPIC_SYSTEM`: "Write topic, audience and stance in Modern Standard Arabic; contexts natural for Arabic-speaking readers; no real private individuals."
3. A hybrid for the first periods: use option 1 while the Arabic pool and clustering are built, with `_LEVELS` relaxation so Arabic H is matched on (lang, genre, length_bin) only.

Also needed: Arabic `GENRE_TEMPLATES` written by a native speaker (G2), an Arabic `REGISTER_HINT` (G3), and Arabic wrapper-stripping regexes (G4).

### 3.4 Arabic human pool (pre-2022): candidate sources (INFERRED, not checked for license or dates)
- **news / article:** SANAD (Al-Khaleej, Al-Arabiya, Akhbarona, 2019), OSIAN (international news sites in Arabic, ≤ 2018), Arabic Billion Words (2010), BBC Arabic / CNN Arabic (Saad corpus).
- **academic:** Arabic thesis abstracts (e.g. KSU/Shamaa), Arabic Wikipedia is pre-2022 but its genre does not match.
- **essays:** QALB (learner and native essays, 2014–15), AR-AES (Arabic automated essay scoring dataset, used by Pangram as a human set).
- **reviews:** LABR (books, 2013), HARD (hotels, 2016), BRAD.
- **forum / Q&A:** Arabic Stack Exchange is small. Possibly the Mawdoo3 / Ask.fm Arabic corpus, or the Arabic part of mC4 with a date filter (mC4 is a 2019–2020 crawl).
- **creative:** Hindawi public-domain books.
- Business / homework will be hard to find. Expect to need per-genre overrides (build.py:82).

### 3.5 Do the gate judges handle Arabic?
Judges are gpt-6-luna, gemini-3.8-flash, with claude-sonnet-5.5 as arbiter.
- Frontier models read Arabic well. LLM-as-judge agreement on Arabic is near human-human level in published studies: GPT-4o vs humans α = 0.68 vs human-human 0.69 (arXiv 2508.08287, **VERIFIED** via search summary). BALSAM reports high LLM-judge/human correlation for Arabic (arXiv 2507.22603).
- Reliability does vary by language (AACL 2026 multilingual-judge study).
- The small "luna" tier is the weakest link (**INFERRED**). The G1 v2, G2 and G3 calibrations (reports 04b, 04c) must be **repeated on about 100 Arabic pairs** labeled by a native speaker before launch.

Prompt changes (J5):
- Facts must be written in the source language.
- G3 must not flag missing harakat, hamza/alef variants, ى/ي, ه/ة, Arabic vs Latin punctuation, or Eastern vs Western digits.
- G2 "same language" should also cover the same variety (MSA vs dialect).

Arabic-specific attack surface for G0: Arabic presentation forms (handled by NFKC), Persian look-alike letters (handled), tatweel (handled), Arabic letter mark U+061C (handled in `_INVISIBLE`). G0 needs `lang` wired in (N1).

### 3.6 Suggested order of work
1. Wire `lang` end-to-end: item and slot `lang`, `harness_items`, `normalize(raw, lang)`, Winston language, stratum key. (M)
2. Arabic text utilities in one module (`text_ar.py`): normalization for matching (harakat, tatweel, alef/yeh/teh-marbuta, digits, punctuation), sentence splitter, word tokenizer, stop words. Use them in dedup, clustering, `_same_spot`, `quote_in` and `split_sentences`. (M)
3. Arabic pool sources, boilerplate rules and register heuristic; build a small Arabic pool. (L)
4. Arabic generation templates and wrapper regexes; a pilot generation of about 200 texts. (M)
5. Smoke-test the crown detectors on about 20 Arabic texts: errors, reported versions, credits vs `word_count`. Then run the D-31 admission per language. (S, a few dollars)
6. Gate re-calibration on Arabic. (M)
7. Scoring: `lang` in the stratum key and 50/50 slot allocation; per-language canaries and H-drop budget. (M)
