"""The crown test of the detector competition (detector-spec DD-33): the humanizer's paired bootstrap.

King and challenger are scored on the same texts. A replicate draws the texts with replacement (one
multinomial weight vector, shared by both), and ``ΔS = S_challenger - S_king`` is recomputed; the crown
goes to the challenger when the ``alpha`` quantile of ``ΔS`` is above ``delta_min``. The seed comes from
the period, so the verdict can be recomputed by anyone after the reveal.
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
    delta_min: float
    n_boot: int
    n_texts: int

    def to_dict(self):
        return asdict(self)


def crown_test(king: WordTable, challenger: WordTable, *, seed: int, n_boot: int = 1000, alpha: float = 0.05,
               delta_min: float = 0.005) -> CrownVerdict:  # fmt: skip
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
    return CrownVerdict(q > delta_min, s_k, s_c, s_c - s_k, q, alpha, delta_min, n_boot, n)
