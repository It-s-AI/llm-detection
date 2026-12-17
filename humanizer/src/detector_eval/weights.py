"""The detector competition's share of the validator's weights (detector-spec DD-02, owner 2026-12-17).

The humanizer and detector competitions get 50% each; the v1-v4 axon detection mechanism is retired. The
validator applies it in ``detection/validator/humanizer_mechanism.py`` (``DETECTOR_SHARE``, ``combine``):
it fetches ``/v1/detector/leaderboard``, checks it like the humanizer's (pinned key, subnet, ``mechid`` 2,
expiry, ``seq`` never going back) and gives 85/10/5 to the kings; a competition with no king has its half
burned (to the subnet owner's UID). ``detector_weights`` is the same rule on the evaluator's side
(displays, tests).
"""

from __future__ import annotations

from typing import Any

from humanizer_eval.scoring.crown import payout_shares

#: share of all weights for the detector competition's kings (the validator's DETECTOR_SHARE)
DETECTOR_SHARE: float = 0.5


def detector_weights(payload: dict[str, Any] | None, share: float = DETECTOR_SHARE) -> dict[str, float]:
    """``{hotkey: weight}`` for a verified detector leaderboard payload (no king: ``{}``)."""
    if not payload:
        return {}
    if not 0.0 < share <= 1.0:
        raise ValueError("DETECTOR_SHARE must be in (0, 1]")
    return {hk: share * w for hk, w in payout_shares(list(payload.get("kings") or [])).items()}
