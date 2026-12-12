# 08. Arabic track (draft, branch `arabic`)

Status: research done (2026-12-08), not implemented. Research: [`reports/15-arabic-sources.md`](../reports/15-arabic-sources.md)
(human pool sources), [`reports/15b-arabic-pipeline.md`](../reports/15b-arabic-pipeline.md) (detectors, code audit,
generation and gates). Probe of the current code on Arabic text: `scripts/arabic/probe_english_assumptions.py`.

## Goal
Each period holds English **and** Arabic items; both contribute to one score S. The language share (start: 50/50)
is a config value, decided later. Mechanisms (crown test, gates, billing) stay the same; the work is data and
language-aware text handling.

## What English uses today (the template to mirror)
- **Topics** = the pool's topic clusters: `var/pool-full-v2/clusters.json` on prod, 344 clusters in 11 genres
  (labels like `patients, treatment, clinical`). The topic model sees only genre + cluster label and invents a
  concrete topic, audience and stance (D-51, D-52).
- **Genre mix** = owner's labeling of 2000 English production texts (Q-2): academic 39, essay 15,
  business_marketing 7, forum_qa 6, homework_answer 6, article_blog 4.5, creative 2.2, review 0.9, news 0.7.
- **Human reference** = pre-2022 corpora per genre, 150–350-word excerpts, ~30k per genre.

There is no Arabic production data: the Arabic mix starts as a copy of the English one, adjusted for what the
data allows (below).

## Plan
1. **`lang` everywhere.** `Source.lang`, pool record, `Slot`, reference stratum, item, `context.py` (`"lang"` sent to
   the miner; today hardcoded `"en"`), canaries. Group key for AUROC/bootstrap becomes (lang, genre, length bin);
   slots are split by `language_proportions` in `configs/period.json` (largest remainder, then genres within a
   language). This makes the 50/50 exact in both terms of S and keeps it under the bootstrap.
2. **Language-aware text tools** (report 15b, part 2): Arabic normalization for dedup keys and shingles
   (today every Arabic text hashes the same), tokenizer and label check for clusters (today: "empty vocabulary";
   name filter relies on capitals), sentence splitter (`.؟!` and `،`), register heuristic, PII and boilerplate rules,
   language filter `ar`, judge-quote matching (`_same_spot`), normalization of outputs with `lang`.
3. **Arabic pool v1** from FineWeb-2 `arb_Arab` (per-row crawl date, `dump < CC-MAIN-2022`) classified by URL/domain,
   plus dated corpora: news (Abu El-Khair, SANAD), reviews (LABR, BRAD), forums (vBulletin/phpBB pages, Ejabat),
   blogs, homework (Ejabat, altibbi, islamweb — limited), essays (model-essay pages + small learner corpora),
   academic (ASJP abstracts, journal pages — small). **Translation filter** required: URL blocklist (TripAdvisor,
   hotels.com, `/translation/`, UN/NGO/multinational sites) + MT/translationese classifier; dialect tag.
4. **Topics for Arabic.** Period 1: Arabic topics from the Arabic pool's own clusters (after step 2); fallback —
   the English labels with an instruction to write for an Arabic-speaking audience.
5. **Generation.** The same 12 generators with Arabic templates (MSA, user-style requests in Arabic) and Arabic
   wrapper cleanup. Pilot ~100 inputs, native-speaker check (dialect, translationese).
6. **Detectors.** Arabic admission test per detector (AUROC ≥ 0.9 on raw AI vs. human, per language).
   Winston: no Arabic (`language` is hardcoded `en`) — excluded for Arabic. ZeroGPT / It's AI: undocumented — test.
   A 4xx on Arabic must not count as "caught" (pipeline.py) — check with ~20 paid texts per vendor (~$5).
7. **Gates.** Arabic prompts/instructions, recalibrate G1/G2/G3 on ~100 Arabic pairs; check judge cost per Arabic
   output against the cap.
8. **Billing.** Words are counted by whitespace for both languages (vendors bill the same way); verify on the paid probe.

## Decisions for the owner
- **Genre mix for Arabic.** Academic (39%) cannot be filled with clean dated Arabic data (~10–15k excerpts at best,
  mostly abstracts); essays are mostly model essays from websites, not students. Options: lower academic/essay
  for Arabic and raise article_blog/forum/news, or accept a narrower pool.
- **Dialects.** MSA only, or a small share of Egyptian/Gulf/Levantine (forums, reviews).
- **Detector set for Arabic** if one of the crown detectors fails the Arabic admission test.
- **Language share** (start 50/50) and whether the crown test needs a per-language guard (a king that is better
  overall but worse in one language).
- **Paid probe** (~$5 detectors + ~$5 generation/gates) to start the pilot.
