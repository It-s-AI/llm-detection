"""PLACEHOLDER — the detector competition's share of the validator's weights is NOT decided (detector-spec
DD-02). Nothing here is wired into the validator; ``DETECTOR_SHARE`` stays ``None`` until the owner decides.

When it is decided, the validator (``detection/validator/``, next to ``humanizer_mechanism.py``) will:
1. fetch ``/v1/leaderboard`` of the detector evaluator and check it with ``detector_eval.leaderboard.verify``
   (pinned public key, subnet, ``mechid`` 2, expiry, ``seq`` never going back);
2. give ``DETECTOR_SHARE`` of its weights to the kings by ``payout_shares`` (85/10/5, missing slots to the
   current king), the rest as today.

Until then ``detector_weights`` returns ``{}`` whatever it is given: the validator's weights do not change.
"""

from __future__ import annotations

from typing import Any

from humanizer_eval.scoring.crown import payout_shares

#: share of all weights for the detector competition's kings; None = not decided (DD-02): no weights
DETECTOR_SHARE: float | None = None


def detector_weights(
    payload: dict[str, Any] | None, share: float | None = DETECTOR_SHARE
) -> dict[str, float]:
    """``{hotkey: weight}`` for a verified detector leaderboard payload; ``{}`` while DD-02 is open."""
    if share is None or not payload:
        return {}
    if not 0.0 < share <= 1.0:
        raise ValueError("DETECTOR_SHARE must be in (0, 1]")
    return {hk: share * w for hk, w in payout_shares(list(payload.get("kings") or [])).items()}
