# Blind review rubric: is this Arabic text a translation?

Each line of your batch file is `{"id", "text"}`. The texts are supposed to be originally written in Arabic
by native Arabic writers, before 2022. They are the human reference in an AI-text-detection benchmark.
A translated text breaks that benchmark, because translated prose reads like AI text. Your only job is to
find translations. Ignore every other defect: page chrome, typos, cut edges, genre and dialect do not
matter here.

A text is a TRANSLATION (`"translated": true`) when any of these holds:
1. Machine-translated: calques, broken agreement, foreign word order, terms rendered word by word.
2. A human translation of a foreign original: a foreign author's article, op-ed, story, poem, study or
   book, including a credited, adapted or summarized one (`بتصرف`, `ملخص`, `عن الفرنسية`).
3. A retelling of a foreign-language source: a news item rewritten from a foreign wire or outlet
   (Reuters, AFP, AP, BBC, the Guardian, a US health site), a press review of foreign papers, a
   popular-science piece built on a foreign article, or a site's Arabic edition of foreign content.
4. Written for a foreign audience and then put into Arabic: an American or European point of view ("our
   taxpayers" meaning Americans), foreign institutions treated as one's own, or units and examples that
   only make sense abroad.

NOT a translation: a native Arab writer writing about foreign affairs in their own voice, an Arab reporter
covering an event abroad for an Arab paper, or a native text that quotes a foreign person in one sentence.
Judge the prose and the framing, not the topic alone. When in doubt between native and translated,
mark `translated: true` with `confidence: "low"`. A false alarm is checked again; a miss is not.

Second, secondary question: obvious SCRAPING defects. List them in `scrape` (empty list when clean):
`chrome` (headline, byline, date, caption, "read also", tags or menu text glued in), `dangling` (refers to
a removed list, heading or earlier text: `الخطوات التالية` with no steps, opens mid-thought, ends cut off),
`encoding` (missing letters, `?` for letters, glued words), `compilation` (several unrelated pieces stitched
together). Ignore minor typos, dialect and genre.

Output: one JSON object per text, in batch order, written to the output file you are given:
`{"id": "...", "translated": true|false, "confidence": "high"|"medium"|"low", "evidence": "≤ 20 words, English", "scrape": ["chrome", ...]}`

Give `evidence` for every `true`, quoting the calque or naming the foreign source. Read EVERY text in
full: no sampling, no keyword shortcuts. When done, return: n translated / n total, and the ids of the
translated texts.
