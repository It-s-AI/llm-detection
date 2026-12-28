import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

from detector_eval.crown import crown_bar, crown_test
from detector_eval.metric import components, parse_output, word_table


def validator_reward(y_pred, y_true):
    """detection/validator/reward.py:reward, verbatim (the reference)."""
    preds = np.round(y_pred)
    cm = confusion_matrix(y_true, preds)
    _tn, fp, _fn, _tp = cm.ravel()
    f1 = f1_score(y_true, preds)
    ap_score = average_precision_score(y_true, y_pred)
    res = {"fp_score": 1 - fp / len(y_pred), "f1_score": f1, "ap_score": ap_score}
    return sum(res.values()) / len(res), res


def _period(n=60, seed=0, quality=1.0):
    rng = np.random.default_rng(seed)
    ids, labels, outputs = [], {}, {}
    for k in range(n):
        n_words = int(rng.integers(35, 120))
        kind = k % 3
        if kind == 0:
            y = [0] * n_words
        elif kind == 1:
            y = [1] * n_words
        else:
            cut = int(rng.integers(5, n_words - 5))
            y = [0] * cut + [1] * (n_words - cut)
        p = np.clip(np.asarray(y) * quality + rng.normal(0.5 * (1 - quality), 0.25, n_words), 0, 1)
        p[rng.random(n_words) < 0.05] = 0.5  # ties at the threshold
        ids.append(f"t{k}")
        labels[f"t{k}"] = y
        outputs[f"t{k}"] = json.dumps([round(float(x), 4) for x in p])
    return ids, labels, outputs


@pytest.mark.parametrize("quality", [1.0, 0.6, 0.2])
def test_equals_the_validator_reward(quality):
    ids, labels, outputs = _period(quality=quality, seed=int(quality * 10))
    y = np.concatenate([labels[i] for i in ids])
    p = np.concatenate([json.loads(outputs[i]) for i in ids])
    ref, parts = validator_reward(p, y)
    got = components(word_table(ids, labels, outputs))
    assert got["reward"] == pytest.approx(ref, abs=1e-9)
    for k in ("fp_score", "f1_score", "ap_score"):
        assert got[k] == pytest.approx(parts[k], abs=1e-9)


def test_weights_equal_duplicated_texts():
    ids, labels, outputs = _period(n=30, seed=3, quality=0.5)
    w = np.array([2 if k in (1, 5) else 1 for k in range(30)], dtype=float)
    dup_ids = [*ids, "x1", "x5"]
    dup_labels = {**labels, "x1": labels["t1"], "x5": labels["t5"]}
    dup_out = {**outputs, "x1": outputs["t1"], "x5": outputs["t5"]}
    a = components(word_table(ids, labels, outputs), w)
    b = components(word_table(dup_ids, dup_labels, dup_out))
    for k in a:
        assert a[k] == pytest.approx(b[k], abs=1e-12)


def test_missing_or_invalid_answers_are_fully_wrong():
    labels = {"a": [0, 0, 1], "b": [1, 1]}
    t = word_table(["a", "b"], labels, {"a": "[0.1, 0.2]", "b": "not json"})
    assert t.missing == 2
    c = components(t)
    assert c["f1_score"] == 0.0 and c["fp_score"] == pytest.approx(1 - 2 / 5)
    assert parse_output("[0.2, 1.5]", 2) is None and parse_output("[0.2, NaN]", 2) is None
    assert parse_output("[0.2, 0.3]", 2) is not None


def test_nested_answers_are_missing_not_a_crash():
    """[[0.1], [0.2]] has n entries and passed the checks as an (n, 1) array: the table then crashed (mixed with
    1-D answers) or broadcast to N x N (all nested), and the run could never be scored or charged."""
    assert parse_output("[[0.1], [0.2]]", 2) is None and parse_output("[[0.1, 0.9], [0.2, 0.8]]", 2) is None
    labels = {"a": [0, 1], "b": [1, 1, 0]}
    t = word_table(["a", "b"], labels, {"a": "[[0.1], [0.9]]", "b": "[0.9, 0.8, 0.1]"})
    assert t.missing == 1
    t = word_table(["a", "b"], labels, {"a": "[[0.1], [0.9]]", "b": "[[0.9], [0.8], [0.1]]"})
    assert t.missing == 2


def test_crown_needs_a_real_gain():
    ids, labels, good = _period(n=300, seed=5, quality=0.9)
    _, _, bad = _period(n=300, seed=5, quality=0.3)
    tk, tc = word_table(ids, labels, bad), word_table(ids, labels, good)
    v = crown_test(tk, tc, seed=1, n_boot=300)
    assert v.crowned and v.delta > 0
    same = crown_test(tc, tc, seed=1, n_boot=300)
    assert not same.crowned and same.delta == 0
    back = crown_test(tc, tk, seed=1, n_boot=300)
    assert not back.crowned


def test_crown_bar_is_relative_near_the_top():
    assert crown_bar(0.5) == 0.005 and crown_bar(0.95) == 0.005  # far from 1: the fixed cap
    assert abs(crown_bar(0.99) - 0.001) < 1e-12 and abs(crown_bar(0.998) - 0.0002) < 1e-12
    assert crown_bar(1.0) == 0.0 and abs(crown_bar(0.99, rel_gap=0.2) - 0.002) < 1e-12
    ids, labels, good = _period(n=300, seed=5, quality=0.9)
    _, _, bad = _period(n=300, seed=5, quality=0.3)
    v = crown_test(word_table(ids, labels, bad), word_table(ids, labels, good), seed=1, n_boot=200)
    assert v.delta_min == crown_bar(v.s_king) and v.delta_cap == 0.005 and v.rel_gap == 0.1


def test_an_integer_too_large_for_a_float_is_no_answer():
    assert parse_output("[1" + "0" * 400 + ", 0.5]", 2) is None
    assert parse_output("[1e400, 0.5]", 2) is None  # inf
    ids, labels = ["a"], {"a": [1, 0]}
    t = word_table(ids, labels, {"a": "[1" + "0" * 400 + ", 0.5]"})
    assert t.missing == 1
