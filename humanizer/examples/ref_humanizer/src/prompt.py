"""The instruction shared by training and inference: the model sees exactly this at run time.

Every item names its language (``"en"`` or ``"ar"``, Modern Standard Arabic). The English instruction is the
one the LoRA was trained with; an Arabic item gets the same instruction plus a line that keeps the rewrite in
Modern Standard Arabic (this example was trained on English pairs only: train on Arabic pairs too, or route
Arabic items to a model of their own, to do better).
"""

PROMPT = (
    "Rewrite the following {genre} so that it reads as if a person wrote it. Keep every fact, name, number "
    "and the order of ideas; add nothing and drop nothing. Output only the rewritten text.\n\n{text}"
)
#: a line put right before the text, per language (English: none, the trained prompt)
LANG_LINE = {
    "ar": "The text is in Modern Standard Arabic: write the rewrite in Modern Standard Arabic (no dialect, "
    "no translation).\n\n",
}


def build_prompt(text: str, genre: str | None, lang: str | None = "en") -> str:
    line = LANG_LINE.get(lang or "en", "")
    return PROMPT.format(genre=(genre or "text").replace("_", " "), text=line + text.strip())
