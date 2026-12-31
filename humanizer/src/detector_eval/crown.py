"""The crown test of the detector competition (detector-spec DD-33): the humanizer's paired bootstrap.

King and challenger are scored on the same texts. A replicate draws the texts with replacement (one
multinomial weight vector, shared by both), and ``ΔS = S_challenger - S_king`` is recomputed; the crown
goes to the challenger when the ``alpha`` quantile of ``ΔS`` is above the bar. The seed comes from
the period, so the verdict can be recomputed by anyone after the reveal.

The bar (owner 2026-12-21) is relative near the top: ``min(delta_min, rel_gap * (1 - S_king))``, a tenth
of the king's remaining error and never more than ``delta_min``. A fixed 0.005 is half of what is left
to win when the king is at 0.99 (the v4 validators score 0.99+), which would freeze the crown; the
bootstrap quantile still guards against a crown on noise.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from detector_eval.metric import WordTable, components


@dataclass(frozen=True)
class CrownVerdict:
    crowned: bool
    s_king: float
    s_challenger: float
    delta: float
    q_alpha: float
    alpha: float
    delta_min: float  # the bar applied: min(delta_cap, rel_gap * (1 - s_king))
    n_boot: int
    n_texts: int
    delta_cap: float = 0.005
    rel_gap: float = 0.1

    def to_dict(self):
        return asdict(self)


def crown_bar(s_king: float, *, delta_min: float = 0.005, rel_gap: float = 0.1) -> float:
    """What ``q_alpha(ΔS)`` must exceed: ``delta_min`` at most, a ``rel_gap`` share of the king's
    remaining error ``1 - S_king`` near the top (0.001 for a king at 0.99)."""
    return min(delta_min, rel_gap * max(0.0, 1.0 - s_king))


def crown_test(king: WordTable, challenger: WordTable, *, seed: int, n_boot: int = 1000, alpha: float = 0.05,
               delta_min: float = 0.005, rel_gap: float = 0.1) -> CrownVerdict:  # fmt: skip
    if king.n_texts != challenger.n_texts:
        raise ValueError("king and challenger must be scored on the same texts")
    n = king.n_texts
    s_k, s_c = components(king)["reward"], components(challenger)["reward"]
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        w = rng.multinomial(n, np.full(n, 1.0 / n)).astype(float)
        deltas[b] = components(challenger, w)["reward"] - components(king, w)["reward"]
    q = float(np.quantile(deltas, alpha))
    bar = crown_bar(s_k, delta_min=delta_min, rel_gap=rel_gap)
    return CrownVerdict(q > bar, s_k, s_c, s_c - s_k, q, alpha, bar, n_boot, n, delta_min, rel_gap)
