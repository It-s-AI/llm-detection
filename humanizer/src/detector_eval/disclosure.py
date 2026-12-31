"""How precise a published detector score is (owner 2026-12-18): coarse while its period is open.

An exact score of a submission on the open period is a label oracle: a miner who flips the answer of one
text (or a few) and reads the 6th decimal of S learns their labels. So while a period is open every public
path (``/v1/results``, ``/v1/submissions/<id>``'s evaluation, the signed leaderboard, and whatever mirrors
them, such as ``scripts/wandb_report.py``) carries ``S``, ``S_king``, ``delta`` and ``lower_bound`` at
**3 decimals**; once the period is closed (no longer the current one: its reveal) they carry the exact
values (6 decimals, from the private record). The crown is always decided on the exact values
(``crown_test`` in the worker); only what is published is rounded.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

OPEN_DECIMALS = 3
EXACT_DECIMALS = 6
SCORE_KEYS = ("S", "S_king", "delta", "lower_bound")
_FROM_VERDICT = {"S": "s_challenger", "S_king": "s_king", "delta": "delta", "lower_bound": "q_alpha"}


def public_score(x: float | None, *, closed: bool) -> float | None:
    if x is None:
        return None
    return round(float(x), EXACT_DECIMALS if closed else OPEN_DECIMALS)


def public_verdict(verdict: Any, *, closed: bool = False) -> dict[str, Any]:
    """The public fields of a crown verdict (what the worker writes to the submission's public status)."""
    return {**{k: public_score(getattr(verdict, v), closed=closed) for k, v in _FROM_VERDICT.items()},
            "alpha": verdict.alpha, "crowned": False}  # fmt: skip


def disclose(pub: dict[str, Any], *, closed: bool,
             record: Callable[[], dict[str, Any] | None] | None = None) -> dict[str, Any]:  # fmt: skip
    """A public result row as it may be shown now: open period -> its scores at 3 decimals (whatever was
    stored); closed -> the exact values of the private record's verdict (when there is one)."""
    out = dict(pub)
    crown = None
    if closed and record is not None:
        try:
            crown = (record() or {}).get("crown")
        except Exception:  # an unreadable record: the stored (coarse) values stay
            crown = None
    for k in SCORE_KEYS:
        if crown and crown.get(_FROM_VERDICT[k]) is not None:
            out[k] = public_score(crown[_FROM_VERDICT[k]], closed=True)
        elif isinstance(out.get(k), int | float) and not isinstance(out.get(k), bool):
            out[k] = public_score(out[k], closed=closed and crown is not None)
    return out


class DisclosingIntake:
    """Mixed into the detector instance's ``IntakeService`` (before it): ``results`` and ``status`` show the
    scores of an open period at 3 decimals and the exact ones once it is closed."""

    def _period_closed(self, period_id: str) -> bool:
        try:
            return period_id != self.period().period_id  # type: ignore[attr-defined]
        except Exception:  # no current period readable: treated as open (coarse)
            return False

    def _record_of(self, period_id: str, sid: str) -> Callable[[], dict[str, Any] | None]:
        return lambda: self.store_for(period_id).load_record(sid)  # type: ignore[attr-defined]

    def results(self, period_id: str | None = None, limit: int = 500) -> dict[str, Any]:
        out = super().results(period_id, limit)  # type: ignore[misc]
        pid = out["period_id"]
        closed = self._period_closed(pid)
        out["results"] = [disclose(r, closed=closed, record=self._record_of(pid, r["submission_id"]))
                          for r in out["results"]]  # fmt: skip
        out["exact_scores"] = closed
        return out

    def status(self, hotkey: str, sid: str) -> dict[str, Any]:
        out = super().status(hotkey, sid)  # type: ignore[misc]
        pid, ev = out.get("period_id"), out.get("evaluation")
        if pid and isinstance(ev, dict):
            closed = self._period_closed(pid)
            out["evaluation"] = disclose(ev, closed=closed, record=self._record_of(pid, sid))
        return out
