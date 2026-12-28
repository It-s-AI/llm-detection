"""The score of a detector on a period (detector-spec DD-30..DD-32): the validator's reward, word by word.

``reward`` in ``detection/validator/reward.py`` scores the concatenated per-word predictions of a batch:
``fp_score = 1 - FP / n_words``, ``F1`` of ``round(p)``, and ``AP`` (average precision); the reward is
their mean. Here the same three numbers are computed over every word of the period, with the texts as the
unit of resampling: a ``WordTable`` holds, per (text, probability bin) pair, how many AI and human words
fall there, so a bootstrap replicate (a weight per text) is a ``bincount`` instead of a sort of millions
of words. Probabilities travel rounded to 4 decimals (10 001 bins); with all weights 1 the numbers equal
``sklearn`` on the rounded predictions (``tests/detector/test_metric.py``).

``round(p)`` is numpy's: 0.5 rounds to 0, so a word is called AI when ``p > 0.5``. A text the detector
gave no valid answer for scores as if every word were called wrong with full confidence (``p = 1 - y``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

BINS = 10_001  # probabilities rounded to 4 decimals
HALF = 5_000  # bin of p = 0.5: called AI only above it


@dataclass(frozen=True)
class WordTable:
    text_idx: np.ndarray  # per row: the text (0..n_texts-1)
    bin: np.ndarray  # per row: the probability bin (0..10000)
    ai: np.ndarray  # per row: AI words in this (text, bin)
    human: np.ndarray  # per row: human words in this (text, bin)
    n_texts: int
    missing: int  # texts without a valid answer


def parse_output(s: str, n_words: int) -> np.ndarray | None:
    """The harness's output for one text (a JSON list of per-word probabilities), or None."""
    if not s:
        return None
    try:
        v = json.loads(s)
    except (ValueError, RecursionError):
        return None
    if not isinstance(v, list) or len(v) != n_words:
        return None
    try:
        a = np.asarray(v, dtype=float)
    except (TypeError, ValueError, OverflowError):  # OverflowError: an integer too large for a float
        return None
    if a.shape != (n_words,):  # nested lists ([[0.1], ...]) would break the table (or blow it up to N x N)
        return None
    if not np.all(np.isfinite(a)) or a.min(initial=0) < 0 or a.max(initial=0) > 1:
        return None
    return a


def word_table(ids: list[str], labels: dict[str, list[int]], outputs: dict[str, str]) -> WordTable:
    """``labels``: per text id its per-word gold (1 = AI); ``outputs``: the harness's answers."""
    ts, bs, ys = [], [], []
    missing = 0
    for t, i in enumerate(ids):
        y = np.asarray(labels[i], dtype=np.int64)
        p = parse_output(outputs.get(i, ""), len(y))
        if p is None:
            missing += 1
            p = 1.0 - y  # every word called wrong, with full confidence
        ts.append(np.full(len(y), t, dtype=np.int64))
        bs.append(np.rint(p * 10_000).astype(np.int64))
        ys.append(y)
    t_all = np.concatenate(ts) if ts else np.zeros(0, dtype=np.int64)
    b_all = np.concatenate(bs) if bs else np.zeros(0, dtype=np.int64)
    y_all = np.concatenate(ys) if ys else np.zeros(0, dtype=np.int64)
    # one row per distinct (text, bin): how many AI and human words fall there
    uk, inv = np.unique(t_all * BINS + b_all, return_inverse=True)
    ai = np.bincount(inv, weights=y_all, minlength=len(uk))
    hu = np.bincount(inv, weights=1 - y_all, minlength=len(uk))
    return WordTable(uk // BINS, uk % BINS, ai.astype(float), hu.astype(float), len(ids), missing)


def components(table: WordTable, text_w: np.ndarray | None = None) -> dict[str, float]:
    """fp_score, f1_score, ap_score and their mean (``reward``) under per-text weights (1 = as is)."""
    w = np.ones(table.n_texts) if text_w is None else np.asarray(text_w, dtype=float)
    rw = w[table.text_idx]
    pos = np.bincount(table.bin, weights=rw * table.ai, minlength=BINS)
    neg = np.bincount(table.bin, weights=rw * table.human, minlength=BINS)
    total_p, total_n = pos.sum(), neg.sum()
    n_words = total_p + total_n
    if n_words <= 0:
        return {"fp_score": 0.0, "f1_score": 0.0, "ap_score": 0.0, "reward": 0.0}
    tp = pos[HALF + 1 :].sum()
    fp = neg[HALF + 1 :].sum()
    fn = total_p - tp
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    fp_score = 1.0 - fp / n_words
    # average precision: thresholds from the highest bin down, ties of a bin taken together (sklearn)
    p_desc, n_desc = pos[::-1], neg[::-1]
    nz = (p_desc + n_desc) > 0
    tp_c, fp_c = np.cumsum(p_desc)[nz], np.cumsum(n_desc)[nz]
    if total_p > 0:
        prec = tp_c / (tp_c + fp_c)
        rec = tp_c / total_p
        ap = float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))
    else:
        ap = 0.0
    out = {"fp_score": float(fp_score), "f1_score": float(f1), "ap_score": ap}
    out["reward"] = (out["fp_score"] + out["f1_score"] + out["ap_score"]) / 3
    return out


def score(table: WordTable) -> float:
    return components(table)["reward"]
