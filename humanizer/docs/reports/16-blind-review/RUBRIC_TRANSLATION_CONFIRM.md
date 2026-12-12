# Confirmation rubric: is this Arabic text demonstrably a translation?

Each line of your batch file is `{"id", "text"}`. A first reviewer suspected every one of these texts of being
a translation. Your job is to decide independently, on the evidence in the text itself, whether it IS one.
You do not know the first reviewer's reason.

`"translated": true` only with CONCRETE evidence of at least one of these:
1. Machine translation: calques or word-by-word renderings you can quote, broken agreement, or foreign word order.
2. A translation of a foreign original: a foreign author's article, op-ed, story or study put into Arabic,
   whether credited, adapted or summarized. Foreign characters and setting in fiction, with dialogue that reads
   translated, count.
3. A retelling of a foreign-language source the text itself points to: a foreign wire or outlet credited or
   quoted throughout, a press review of foreign papers, or a site's Arabic edition of foreign content.
4. Units, examples or a point of view that only make sense for a foreign audience: miles, pounds or gallons
   left in, "our" meaning American, or US-only institutions treated as the reader's own.

`"translated": false` when the text reads as native Arabic and the only grounds are a foreign topic, a foreign
person quoted once, an English term glossed in brackets `(بالإنجليزية: …)`, an encyclopedia-like tone, or a
vague feeling that the content "might come from an English site". A native Arab writer compiling facts in
their own words is NOT translating.

Output: one JSON object per text, in batch order, written to the output file you are given:
`{"id": "...", "translated": true|false, "evidence": "≤ 25 words, English: quote the calque or name the source"}`

Read every text in full. When done, return the number translated out of the total.
