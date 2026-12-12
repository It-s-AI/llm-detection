# Blind review rubric — Arabic human reference texts

Each line of your batch file is {"id", "genre_claimed", "text"}. The texts are meant to be HUMAN-written,
pre-2022, native Arabic texts (150–350 words) used as the human reference in an AI-text-detection benchmark.
Judge each text on its own. You do not know where it came from; do not guess the source.

A text is OK when ALL hold:
1. Genre fits `genre_claimed`:
   - news: a news report. essay: an argumentative or expository essay / opinion column / school essay.
   - academic: scholarly/research prose (abstract, paper paragraph, scholarly essay).
   - business_marketing: company / market / press-release / business-news prose.
   - forum_qa: a person's own question or post in their own words (asking for help/advice).
   - homework_answer: an expert's explanatory answer to someone's question.
   - article_blog: an informational article or blog post. creative: fiction or literary prose.
   - review: a reader's/customer's own review (opinion) of a book/product.
2. Reads as native Arabic, not machine-translated (no calques, broken agreement typical of MT, foreign
   word order) and not a human translation of a foreign text (foreign setting retold, translator credit).
3. Clean: no web chrome (menus, share buttons, "read also", tags, dates/bylines glued in, captions,
   reference numbers), no encoding damage (missing letters, `?` for letters), words not glued together.
4. Starts and ends sensibly: it may be an excerpt, but it should not open with an obvious fragment of a cut
   sentence or a dangling reference to removed text, nor end on a dangling list intro (`… ما يأتي:`).
5. Not spam/SEO/promo, not a copy-paste compilation of unrelated pieces, no adult content.
6. One coherent text by one author (a review that is mostly quotations from the book is NOT a review).
Colloquial/dialect Arabic is acceptable where natural (forums, reviews); just note it.

Output: write one JSON object per text, in batch order, to the output file given to you:
{"id": "...", "ok": true|false, "issues": [codes], "note": "≤ 15 words, English"}
Issue codes: wrong_genre, machine_translated, translated_foreign, chrome, encoding, glued_words,
fragment_start, fragment_end, spam_seo, compilation, adult, quotations, religious_sermon, dialect (note only,
does not make ok=false), other.
Read EVERY text fully — no sampling, no keyword shortcuts. Be strict but fair: minor typos by the human
author are fine. When done, return a summary: n ok / n total, counts per issue code, and up to 8 worst
examples (id + note).
