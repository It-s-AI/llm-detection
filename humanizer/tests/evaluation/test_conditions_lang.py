"""A vendor routing each language to its own model is not a model change (GPTZero: base / multilingual)."""

from types import SimpleNamespace

import pytest

from humanizer_eval.evaluation import conditions


def _r(v):
    return SimpleNamespace(version=v, ok=True, score=0.1)


def test_versions_per_language_are_not_a_model_change():
    res = [_r("2026-11-04-base"), _r("2026-11-04-base"), _r("2026-11-25-multilingual")]
    by = conditions.versions_by_lang(res, ["en", "en", "ar"])
    assert by == {"ar": ["2026-11-25-multilingual"], "en": ["2026-11-04-base"]}
    base = conditions.take_baseline({"gptzero": by}, None)
    assert base["gptzero"]["versions"] == ["2026-11-04-base", "2026-11-25-multilingual"]
    # a run over English outputs only sees one of the two: still the period's models
    assert conditions.check(base, None, {"gptzero": ["2026-11-04-base"]}) == []
    assert conditions.check(base, None, {"gptzero": ["2026-12-01-base"]})


def test_two_models_within_one_language_still_hold():
    by = conditions.versions_by_lang([_r("a"), _r("b")], ["en", "en"])
    with pytest.raises(RuntimeError, match=r"\(en\) was scored across a model change"):
        conditions.take_baseline({"gptzero": by}, None)
    with pytest.raises(RuntimeError, match="across a model change"):
        conditions.take_baseline({"gptzero": ["a", "b"]}, None)  # the old list form
