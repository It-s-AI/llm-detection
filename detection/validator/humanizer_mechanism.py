# The MIT License (MIT)
# Copyright © 2026 It's AI
"""The validator's weights (v5): two competitions judged by the subnet owner's evaluator, one weight vector.

SN32 runs two competitions on one set of weights, with the split a constant of this code, the same for
every validator running it: the humanizer competition ``HUMANIZER_SHARE`` (50%) and the detector
competition ``DETECTOR_SHARE`` (50%). The old online detection mechanism (validators querying the miners'
axons with generated texts) is retired in v5: the detector competition replaces it. Inside each
competition the current king gets 85%, the two previous kings with distinct hotkeys 10% and 5%
(``KING_SHARES``); the share of a missing slot goes to the current king.

The only thing a validator learns from outside is WHO the kings are: the evaluator publishes each
competition's kings' hotkeys, newest first, in a leaderboard signed with a dedicated ed25519 key (one key
and one schema per competition). For each competition a validator:

1. fetches the envelope from the configured URLs (any of them; first valid wins),
2. checks the signature against the pinned public key, the schema, netuid, competition id, the expiry and
   that the sequence number never goes back (a replayed older leaderboard is refused),
3. drops kings whose hotkeys are not in the metagraph and gives the rest 85/10/5 by their order.

Then ``combine``: ``HUMANIZER_SHARE * humanizer + DETECTOR_SHARE * detector``. A competition with no king
to pay (the owner's baseline reigns, none of its kings is registered, or no valid leaderboard was ever
received) has its half BURNED (owner, 2026-12-17): the standard Bittensor burn, that weight goes to the UID
of the subnet owner's hotkey (``burn_uid``). With no king in either, both halves are burned.

The validator keeps the last valid envelope of each competition on disk. When no fresh one can be had
(the owner's server is down, a bad signature), the kings of the last valid leaderboard keep their share,
even past its expiry.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA = "sn32-humanizer-leaderboard/2"
#: competition id in the signed payload ("mechid": 1 = the humanizer competition); not a chain mechanism
MECHID = 1
#: the detector competition's leaderboard (humanizer/src/detector_eval/leaderboard.py): its own schema and key
DETECTOR_SCHEMA = "sn32-detector-leaderboard/1"
DETECTOR_MECHID = 2
#: shares of the weights: the humanizer competition and the detector competition, 50/50 (owner, 2026-12-17)
HUMANIZER_SHARE = 0.5
DETECTOR_SHARE = 0.5
#: the current king, the previous distinct king, the one before; a missing slot goes to the current king
KING_SHARES: Tuple[float, ...] = (0.85, 0.10, 0.05)
# the public key of the subnet owner's leaderboard signing key and where the leaderboard is served
DEFAULT_PUBLIC_KEY = "68e3af98273b94279c06381deaaef3811723304f238478e489d7f95fc7d880cf"
DEFAULT_URLS: Tuple[str, ...] = ("https://188.245.168.78/v1/leaderboard",)
#: the public key of the detector leaderboard's signing key (<var>/keys/detector_leaderboard_ed25519.key on
#: the evaluator, created 2026-12-31). While the owner's baseline reigns (or no leaderboard is served) the
#: detector competition has no king to pay, and its half is burned.
DETECTOR_PUBLIC_KEY = "a7a3b5eb2dfa4833c80831b5c2135fe0502781a27147b86920cf52395456e829"
DETECTOR_URLS: Tuple[str, ...] = ("https://188.245.168.78/v1/detector/leaderboard",)


class LeaderboardError(ValueError):
    pass


def verify_envelope(
    envelope: Dict[str, Any],
    public_key_hex: str,
    *,
    netuid: int,
    mechid: int = MECHID,
    now: Optional[float] = None,
    min_seq: int = 0,
    allow_expired: bool = False,
    schema: str = SCHEMA,
) -> Dict[str, Any]:
    """The payload of a valid envelope (the same rules as humanizer/src/humanizer_eval/publish/leaderboard.py).
    ``allow_expired``: the last accepted envelope, kept on disk, stays usable after its expiry."""
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey

    now = time.time() if now is None else now
    try:
        body = envelope["payload"]
        VerifyKey(bytes.fromhex(public_key_hex)).verify(body.encode(), bytes.fromhex(envelope["signature"]))
        p = json.loads(body)
    except (KeyError, TypeError, ValueError, BadSignatureError) as e:
        raise LeaderboardError(f"bad envelope or signature: {type(e).__name__}") from e
    if p.get("schema") != schema or p.get("netuid") != netuid or p.get("mechid") != mechid:
        raise LeaderboardError("leaderboard is for another schema, subnet or mechanism")
    if now < p["issued_at"] - 300 or (now >= p["expires_at"] and not allow_expired):
        raise LeaderboardError("leaderboard expired or not yet valid")
    if int(p["seq"]) < min_seq:
        raise LeaderboardError("leaderboard is older than one already accepted")
    k = p.get("kings")
    if (
        not isinstance(k, list)
        or len(k) > len(KING_SHARES)
        or any(not isinstance(h, str) or not h for h in k)
        or len(set(k)) != len(k)
    ):
        raise LeaderboardError("kings must be at most 3 distinct hotkeys")
    regs = p.get("king_registered_at")
    if regs is not None and (
        not isinstance(regs, list)
        or len(regs) != len(k)
        or any(r is not None and (not isinstance(r, int) or isinstance(r, bool)) for r in regs)
    ):
        raise LeaderboardError("king_registered_at must give one block (or null) per king")
    return p


def king_shares(
    kings: Sequence[str],
    hotkeys: Sequence[str],
    king_registered_at: Optional[Sequence[Optional[int]]] = None,
    registered_at: Optional[Sequence[int]] = None,
) -> Optional[List[float]]:
    """One value per UID summing to 1: ``KING_SHARES`` over the kings that are in the metagraph, in their
    order, the shares of missing slots to the first of them. None when no king is registered.

    With ``king_registered_at`` (signed, the block each king was crowned under) and ``registered_at``
    (the metagraph's block_at_registration per UID), a king whose hotkey registered again since is not
    paid: per the evaluator's rule the crown went back to the previous king (D-66). This holds even while
    the leaderboard is stale."""
    index = {hk: uid for uid, hk in enumerate(hotkeys)}
    regs = list(king_registered_at) if king_registered_at is not None else [None] * len(kings)

    def same_registration(i: int, hk: str) -> bool:
        if registered_at is None or i >= len(regs) or regs[i] is None:
            return True
        return int(registered_at[index[hk]]) == int(regs[i])

    present = [hk for i, hk in enumerate(kings) if hk in index and same_registration(i, hk)]
    present = list(dict.fromkeys(present))[: len(KING_SHARES)]
    if not present:
        return None
    out = [0.0] * len(hotkeys)
    for i, hk in enumerate(present):
        out[index[hk]] += KING_SHARES[i]
    out[index[present[0]]] += sum(KING_SHARES[len(present):])
    return out


def _http_get_json(url: str, timeout: float) -> Dict[str, Any]:
    import requests

    r = requests.get(url, timeout=timeout, headers={"User-Agent": "sn32-validator"})
    r.raise_for_status()
    if len(r.content) > 1024 * 1024:
        raise LeaderboardError("leaderboard too large")
    return r.json()


class KingsLeaderboard:
    def __init__(
        self,
        urls: Sequence[str],
        public_key_hex: str,
        netuid: int,
        *,
        state_path: Optional[str] = None,
        mechid: int = MECHID,
        schema: str = SCHEMA,
        name: str = "humanizer",
        timeout: float = 10.0,
        fetch: Callable[[str, float], Dict[str, Any]] = _http_get_json,
        now: Callable[[], float] = time.time,
        log: Optional[Callable[[str], None]] = None,
    ):
        self.urls = [u for u in urls if u]
        self.public_key_hex = public_key_hex
        self.netuid = netuid
        self.mechid = mechid
        self.schema = schema
        self.name = name
        self.state_path = state_path
        self.timeout = timeout
        self._fetch = fetch
        self._now = now
        self._log = log or (lambda m: None)
        self.envelope: Optional[Dict[str, Any]] = None
        self.payload: Optional[Dict[str, Any]] = None
        self.seq = 0
        self._load()

    # --- persistence of the last valid envelope -------------------------------------------------
    def _load(self) -> None:
        if not self.state_path or not os.path.exists(self.state_path):
            return
        try:
            with open(self.state_path) as f:
                st = json.load(f)
            self.seq = int(st.get("seq", 0))
            env = st.get("envelope")
            if env is not None:
                self.payload = verify_envelope(env, self.public_key_hex, netuid=self.netuid,
                                               mechid=self.mechid, now=self._now(), allow_expired=True,
                                               schema=self.schema)
                self.envelope = env
        except (OSError, ValueError, LeaderboardError) as e:
            self._log(f"{self.name} leaderboard state not used: {e}")

    def _save(self) -> None:
        if not self.state_path:
            return
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"seq": self.seq, "envelope": self.envelope}, f)
        os.replace(tmp, self.state_path)

    # --- refresh ---------------------------------------------------------------------------------
    def refresh(self) -> Optional[Dict[str, Any]]:
        """Fetch a newer valid leaderboard if any URL has one. Returns the newest accepted payload, even
        past its expiry (its kings keep their share through an outage), or None if there never was one."""
        if not self.public_key_hex:
            self._log(f"{self.name} leaderboard: no public key configured")
            return None
        for url in self.urls:
            try:
                env = self._fetch(url, self.timeout)
                p = verify_envelope(env, self.public_key_hex, netuid=self.netuid, mechid=self.mechid,
                                    now=self._now(), min_seq=self.seq, schema=self.schema)
            except Exception as e:  # network, JSON, signature, stale: try the next URL
                self._log(f"{self.name} leaderboard from {url} not used: {e}")
                continue
            if int(p["seq"]) >= self.seq:
                self.seq, self.envelope, self.payload = int(p["seq"]), env, p
                try:  # a full disk must not freeze the payouts on the old kings: the new board is used anyway
                    self._save()
                except OSError as e:
                    self._log(f"{self.name} leaderboard state not saved: {e}")
            break
        if self.payload is not None and self._now() >= self.payload["expires_at"]:
            self._log(f"{self.name} leaderboard: no fresh one; the kings of the last valid one keep their share")
        elif self.payload is None:
            self._log(f"{self.name} leaderboard: none received yet; its share is burned")
        return self.payload

    # --- weights ---------------------------------------------------------------------------------
    def dense(
        self, hotkeys: Sequence[str], registered_at: Optional[Sequence[int]] = None
    ) -> Optional[List[float]]:
        """This competition's part as one value per UID (``len(hotkeys)`` values summing to 1), or None when
        there is no king to pay (no valid leaderboard ever, the owner's baseline reigns, or no king is
        registered): then its half is burned."""
        p = self.refresh()
        if p is None:
            return None
        return king_shares(p["kings"], hotkeys, p.get("king_registered_at"), registered_at)


#: the v4 name (one leaderboard class serves both competitions)
HumanizerLeaderboard = KingsLeaderboard


def detector_leaderboard(urls: Sequence[str], public_key_hex: str, netuid: int, **kw: Any) -> KingsLeaderboard:
    return KingsLeaderboard(urls, public_key_hex, netuid, mechid=DETECTOR_MECHID, schema=DETECTOR_SCHEMA,
                            name="detector", **kw)


def _clean(v: Optional[Sequence[float]], n: int) -> Optional[List[float]]:
    """``v`` aligned to ``n`` UIDs (missing count 0, extra cut), non-finite or negative as 0, normalized;
    None when nothing is left to pay."""
    if v is None:
        return None
    out = []
    for i in range(n):
        x = float(v[i]) if i < len(v) else 0.0
        out.append(x if math.isfinite(x) and x > 0 else 0.0)
    total = sum(out)
    return [x / total for x in out] if total > 0 else None


def combine(
    humanizer: Optional[Sequence[float]],
    detector: Optional[Sequence[float]],
    n: int,
    burn_uid: Optional[int],
    shares: Tuple[float, float] = (HUMANIZER_SHARE, DETECTOR_SHARE),
) -> Optional[List[float]]:
    """One weight vector of ``n`` UIDs for both competitions: ``shares[0] * humanizer + shares[1] * detector``.

    A competition with nothing to pay (None, or all zero) has its share burned: it goes to ``burn_uid`` (the
    subnet owner's UID). When a share must be burned but ``burn_uid`` is None (the owner's UID could not be
    found), None: no weights this round. Leaving the share out would have the chain's normalization hand it
    to the other competition's kings, and an all-zero vector becomes equal weights for every UID."""
    out = [0.0] * n
    for vec, share in ((_clean(humanizer, n), shares[0]), (_clean(detector, n), shares[1])):
        if vec is not None:
            out = [o + share * v for o, v in zip(out, vec)]
        elif burn_uid is not None and 0 <= burn_uid < n:
            out[burn_uid] += share
        else:
            return None
    return out


def burn_uid(hotkeys: Sequence[str], owner_hotkey: Optional[str]) -> Optional[int]:
    """The UID of the subnet owner's hotkey (the standard burn), None when it is not in the metagraph."""
    if owner_hotkey and owner_hotkey in hotkeys:
        return list(hotkeys).index(owner_hotkey)
    return None
