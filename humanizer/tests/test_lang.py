import pytest

from humanizer_eval import lang as L


def test_check_lang():
    assert L.check_lang(None) == "en" and L.check_lang("ar") == "ar"
    with pytest.raises(ValueError):
        L.check_lang("fr")


def test_fold_erases_arabic_spelling_variation():
    a = "إنّ المـــدرسةَ الكبرى، أكبر؟ ٢٠٢١"
    b = "ان المدرسه الكبري, اكبر? 2021"
    assert L.fold(a, "ar") == b
    assert L.fold("Don't", "en") == "don't"


def test_words_are_unicode_tokens():
    assert L.words("قال الوزيرُ، إن المشروع", "ar") == ["قال", "الوزير", "ان", "المشروع"]
    assert L.words("I don't know_it.", "en") == ["i", "don't", "know", "it"]
    assert L.words("المياه من أهم الموارد", "ar") != L.words("التعليم في المنطقة", "ar")


def test_arabic_share():
    assert L.arabic_share("مرحبا بكم") == 1.0
    assert L.arabic_share("hello") == 0.0
    assert L.arabic_share("123") == 0.0


def test_split_sentences_ar():
    t = "تُعدّ المياه من أهم الموارد. هل يكفي ذلك؟ قال د. أحمد إن الخطة جاهزة! وانتهى الأمر"
    assert L.split_sentences_ar(t) == [
        "تُعدّ المياه من أهم الموارد.",
        "هل يكفي ذلك؟",
        "قال د. أحمد إن الخطة جاهزة!",
        "وانتهى الأمر",
    ]
    assert L.split_sentences_ar("توفي سنة 1950 م. ثم دفن.\nسطر جديد") == [
        "توفي سنة 1950 م. ثم دفن.",
        "سطر جديد",
    ]
    assert L.split_sentences_ar("قال: «انتهى.» ثم خرج.") == ["قال: «انتهى.»", "ثم خرج."]
