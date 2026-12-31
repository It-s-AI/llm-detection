from humanizer_eval.gates.normalize import apply_length_limit, normalize


def test_removes_invisible_and_bidi():
    s, rep = normalize("he\u200bllo\u202e wor\ufeffld\u00ad!")
    assert s == "hello world!"
    assert rep.removed_invisible >= 4


def test_homoglyphs_fixed_only_in_mixed_latin_words():
    cyrillic_words = "\u0441\u043b\u043e\u0432\u043e \u0442\u0435\u043a\u0441\u0442"  # two all-Cyrillic words
    # Cyrillic small ie (U+0435) and a (U+0430) hidden inside Latin words
    s, rep = normalize(f"Pl\u0435ase visit p\u0430ypal now. {cyrillic_words}")
    assert "Please" in s and "paypal" in s
    assert cyrillic_words in s  # genuine Cyrillic text untouched
    assert rep.homoglyph_words == 2


def test_spaces_and_newlines():
    s, _ = normalize("a\u00a0\u2009b   c\r\n\r\n\r\n\r\nd")
    assert s == "a b c\n\nd"


def test_fullwidth_and_ligatures_via_nfkc():
    s, _ = normalize("ｆｕｌｌ ﬁne")
    assert s == "full fine"


def test_arabic_tatweel_and_lookalikes():
    s, _ = normalize("كـــتاب ی ک ١٢٣", lang="ar")
    assert s == "كتاب ي ك ١٢٣"  # Arabic-Indic digits are ordinary Arabic: kept (tests/gates/test_arabic.py)


def test_length_limit():
    src = " ".join(["w"] * 100)
    out = ("Sentence one is here. " * 40).strip()
    clipped, cut = apply_length_limit(out, src, 1.3)
    assert cut and len(clipped.split()) <= 130 and clipped.endswith(".")
    same, cut2 = apply_length_limit("short text.", src)
    assert not cut2 and same == "short text."


def test_one_word_per_line_and_huge_words_are_bounded():
    from humanizer_eval.gates.normalize import apply_length_limit

    src = "The council approved the budget. It funds buses.\n\nResidents welcomed it."
    joined, cut = apply_length_limit("\n".join(src.split()), src)
    assert cut and "\n" not in joined.replace("\n\n", "")
    big, cut = apply_length_limit("x" * 50_000, src)
    assert cut and len(big) <= max(200, int(len(src) * 1.3 * 1.25))


def test_variation_selectors_and_braille_blank_are_removed():
    from humanizer_eval.gates.normalize import normalize

    assert normalize("T\ufe0fh\u2800e c\U000e0100ity")[0] == "The city"


def test_control_characters_are_removed():
    out, rep = normalize("The re\x1fsult of the st\x01udy was\x0b clear\x7f and pre\x85cise")
    assert out == "The result of the study was clear and precise" and rep.removed_invisible == 5


def test_unicode_line_and_paragraph_separators_become_newlines():
    out, _ = normalize("one line two line three")
    assert out == "one line\ntwo line\n\nthree"


def test_words_written_only_with_lookalikes_are_mapped():
    s, rep = normalize("τһе сар іѕ а good one")
    assert s == "the cap is a good one" and rep.homoglyph_words == 4


def test_armenian_and_ipa_lookalikes_are_mapped():
    s, _ = normalize("yօu hօսe ıt cɑt")
    assert s == "you houe it cat"


def test_genuine_words_of_other_scripts_are_kept():
    genuine = "λόγος слово բարեւ"
    s, rep = normalize(f"the word {genuine} here")
    assert genuine in s and rep.homoglyph_words == 0


def test_small_capitals_lisu_and_cherokee_lookalikes_are_mapped():
    assert normalize("ᴄᴏst of ꜱᴜpport")[0] == "cost of support"
    assert normalize("ꓔhe ꓲt ꓢtudy")[0] == "The It Study"
    assert normalize("Ꭲhe cat")[0] == "The cat"
    assert normalize("ꭲhe")[0] == "the"  # Cherokee small letter
    assert normalize("hеllᴏ")[0] == "hello"
