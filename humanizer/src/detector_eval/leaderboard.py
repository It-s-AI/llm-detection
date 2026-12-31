"""Signed leaderboard of the detector competition (DD-01, DD-03): who its kings are, and their scores.

The humanizer's envelope and signing (``publish/leaderboard.py``: ed25519 over the payload bytes) with its
own schema and its own key (``<var>/keys/detector_leaderboard_ed25519.key``). Closed source: the payload
carries hotkeys and scores only, never a submission id, a repo, a bundle link or a name.

Payload::

    {"schema": "sn32-detector-leaderboard/1", "netuid": 32, "mechid": 2, "seq": <ms>,
     "issued_at": <unix s>, "expires_at": <unix s>,
     "kings": ["<current king hotkey>", "<previous>", "<one before>"],   # 0..3, distinct, newest first
     "king_registered_at": [<block>, ...],                               # same order
     "shares_bp": [8500, 1000, 500],                                    # the payout rule, for display
     "scores": [{"hotkey": ..., "S": <reward at the crown>, "crowned_at": <iso>}, ...]}   # same order

``S`` is public: ``score_of`` gives it at 3 decimals while the king's period is open and exact once it is
closed (``detector_eval/disclosure.py``, owner 2026-12-18).

Validators pin the public key and check it exactly as the humanizer's (``verify``); the competition gets 50%
of the weights (DD-02, ``detector_eval/weights.py``, ``detection/validator/humanizer_mechanism.py``).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from nacl.exceptions import BadSignatureError
from nacl.signing import VerifyKey

from humanizer_eval.publish.leaderboard import LeaderboardError, load_or_create_signing_key, sign
from humanizer_eval.scoring.crown import PAYOUT_SHARES_BP, IsRegistered, KingState

SCHEMA = "sn32-detector-leaderboard/1"
MECHID = 2

__all__ = ["MECHID", "SCHEMA", "LeaderboardError", "build_payload", "load_or_create_signing_key", "sign",
           "verify"]  # fmt: skip


def build_payload(
    state: KingState | None,
    score_of: Callable[[str], float | None],  # submission id -> S at its crown (private records)
    *,
    netuid: int = 32,
    mechid: int = MECHID,
    ttl_s: float = 3 * 3600,
    now: float | None = None,
    is_registered: IsRegistered | None = None,
) -> dict[str, Any]:
    now = time.time() if now is None else now
    slots = state.payout_slots(is_registered) if state is not None else []
    if slots and slots[0].is_baseline:
        slots = []  # the owner's baseline reigns: nobody is paid
    slots = [e for e in slots if not e.is_baseline]
    scores = []
    for e in slots:
        s = score_of(e.submission_id)
        scores.append({"hotkey": e.hotkey, "S": None if s is None else round(float(s), 6),
                       "crowned_at": e.crowned_at.isoformat()})  # fmt: skip
    return {
        "schema": SCHEMA,
        "netuid": netuid,
        "mechid": mechid,
        "seq": int(now * 1000),
        "issued_at": now,
        "expires_at": now + ttl_s,
        "kings": [e.hotkey for e in slots],
        "king_registered_at": [e.registered_at for e in slots],
        "shares_bp": list(PAYOUT_SHARES_BP),
        "scores": scores,
    }


def verify(envelope: dict[str, Any], public_key_hex: str, *, netuid: int, mechid: int = MECHID,
           now: float | None = None, min_seq: int = 0) -> dict[str, Any]:  # fmt: skip
    """The payload if the envelope is valid for this subnet and mechanism right now (else raises)."""
    now = time.time() if now is None else now
    try:
        body = envelope["payload"]
        VerifyKey(bytes.fromhex(public_key_hex)).verify(body.encode(), bytes.fromhex(envelope["signature"]))
        p = json.loads(body)
    except (KeyError, TypeError, ValueError, BadSignatureError) as e:
        raise LeaderboardError(f"bad envelope or signature: {type(e).__name__}") from e
    if p.get("schema") != SCHEMA or p.get("netuid") != netuid or p.get("mechid") != mechid:
        raise LeaderboardError("leaderboard is for another schema, subnet or mechanism")
    if not (p["issued_at"] - 300 <= now < p["expires_at"]):
        raise LeaderboardError("leaderboard expired or not yet valid")
    if int(p["seq"]) < min_seq:
        raise LeaderboardError("leaderboard is older than one already accepted")
    k = p.get("kings")
    if (not isinstance(k, list) or len(k) > len(PAYOUT_SHARES_BP)
            or any(not isinstance(h, str) or not h for h in k) or len(set(k)) != len(k)):  # fmt: skip
        raise LeaderboardError("kings must be at most 3 distinct hotkeys")
    sc = p.get("scores")
    if not isinstance(sc, list) or [s.get("hotkey") for s in sc] != k:
        raise LeaderboardError("scores must follow the kings")
    allowed = {"hotkey", "S", "crowned_at"}
    if any(set(s) - allowed for s in sc):
        raise LeaderboardError("a score entry carries more than hotkey, S and crowned_at")
    return p
