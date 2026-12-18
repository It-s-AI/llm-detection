"""Public detector scores: 3 decimals while the period is open, exact once it is closed (owner 2026-12-18).

An exact S on the open period is a label oracle (flip one text's answer, read the 6th decimal); the crown is
still decided on the exact values."""

import json
from types import SimpleNamespace

from detector_eval.disclosure import DisclosingIntake, disclose, public_score, public_verdict

from .test_intake_lium import _server
from .test_worker import FakeRunner, _period, _setup, _submit

EXACT = {"s_challenger": 0.6123456, "s_king": 0.6011111, "delta": 0.0112346, "q_alpha": 0.0051234}


def decimals(x):
    s = repr(float(x))
    return len(s.split(".")[1]) if "." in s else 0


def test_public_score_and_verdict():
    assert public_score(0.6123456, closed=False) == 0.612
    assert public_score(0.6123456, closed=True) == 0.612346
    assert public_score(None, closed=False) is None
    v = SimpleNamespace(**EXACT, alpha=0.05)
    p = public_verdict(v)
    assert p == {"S": 0.612, "S_king": 0.601, "delta": 0.011, "lower_bound": 0.005, "alpha": 0.05, "crowned": False}


def test_disclose_open_rounds_whatever_was_stored_closed_shows_the_record():
    old = {"S": 0.612346, "S_king": 0.601111, "delta": 0.011235, "lower_bound": 0.005123, "crowned": True,
           "hotkey": "5F"}  # fmt: skip  (a status written before this change, at 6 decimals)
    rec = {"crown": EXACT}
    o = disclose(old, closed=False, record=lambda: rec)
    assert (o["S"], o["S_king"], o["delta"], o["lower_bound"]) == (0.612, 0.601, 0.011, 0.005)
    assert o["crowned"] is True and o["hotkey"] == "5F"
    c = disclose({**old, "S": 0.612}, closed=True, record=lambda: rec)
    assert (c["S"], c["S_king"], c["delta"], c["lower_bound"]) == (0.612346, 0.601111, 0.011235, 0.005123)
    # closed but no record to show: the stored values stay coarse (never more than was published)
    n = disclose(old, closed=True, record=lambda: None)
    assert n["S"] == 0.612
    boom = disclose(old, closed=True, record=lambda: 1 / 0)
    assert boom["S"] == 0.612


class _Base:
    """IntakeService's results/status as the detector instance gets them (scores as stored)."""

    def __init__(self, current, records, stored):
        self.current, self.records, self.stored = current, records, stored

    def period(self):
        return SimpleNamespace(period_id=self.current)

    def store_for(self, pid):
        return SimpleNamespace(load_record=lambda sid: self.records.get((pid, sid)))

    def results(self, period_id=None, limit=500):
        pid = period_id or self.current
        return {"period_id": pid, "results": [{"submission_id": "s1", "hotkey": "5F", **self.stored}]}

    def status(self, hotkey, sid):
        return {"submission_id": sid, "period_id": "d1", "evaluation": {"stage": "done", **self.stored}}


class _Svc(DisclosingIntake, _Base):
    pass


def test_api_results_and_status_are_coarse_while_open_and_exact_after():
    stored = {"S": 0.612, "S_king": 0.601, "delta": 0.011, "lower_bound": 0.005, "crowned": False}
    svc = _Svc("d1", {("d1", "s1"): {"crown": EXACT}}, stored)
    r = svc.results()
    assert r["exact_scores"] is False and r["results"][0]["S"] == 0.612
    assert svc.status("5F", "s1")["evaluation"]["S"] == 0.612
    svc.current = "d2"  # d1 closed: its reveal
    r = svc.results("d1")
    assert r["exact_scores"] is True and r["results"][0]["S"] == 0.612346
    assert r["results"][0]["lower_bound"] == 0.005123
    assert svc.status("5F", "s1")["evaluation"]["delta"] == 0.011235
    assert svc.results()["results"][0]["S"] == 0.612  # d2 (open, no record of s1 there): coarse


def test_leaderboard_score_is_coarse_while_the_kings_period_is_open(tmp_path):
    from humanizer_eval.evaluation.pipeline import SubmissionStore

    srv = _server()
    key = b"k" * 32
    state = tmp_path / "state"
    SubmissionStore(state / "periods" / "d1" / "submissions", key).save_record("s1", {"crown": EXACT})
    stores = {}

    def store_for(pid):
        return stores.setdefault(pid, SubmissionStore(state / "periods" / pid / "submissions", key))

    assert srv.king_score(state, store_for, "s1", lambda pid: pid == "d1") == 0.612
    assert srv.king_score(state, store_for, "s1", lambda pid: pid == "d2") == 0.612346
    from pathlib import Path

    src = Path(srv.__file__).read_text()
    assert "king_score(state, store_for, sid, period_open)" in src  # the server's leaderboard passes it


def test_worker_publishes_3_decimals_and_keeps_the_exact_verdict_privately(tmp_path):
    ctx = _period()
    # a challenger with uneven probabilities: S and the deltas have more than 3 decimals
    ans = {}
    for k, it in enumerate(ctx.items):
        ans[it["id"]] = json.dumps([0.93 - (k * 5 + j) % 13 / 17 if w.startswith("AI") else 0.137 + (k * 7 + j) % 11 / 19
                                    for j, w in enumerate(it["text"].split())])  # fmt: skip
    w, _ = _setup(tmp_path, FakeRunner(ans))
    _submit(w)
    w.run_once()
    store = w.env.store_for("p1")
    st, rec = store.status("s1"), store.load_record("s1")
    crown = rec["crown"]
    assert decimals(crown["s_challenger"]) > 3  # the private record is exact
    for k, v in (("S", "s_challenger"), ("S_king", "s_king"), ("delta", "delta"), ("lower_bound", "q_alpha")):
        assert st[k] == round(crown[v], 3) and decimals(st[k]) <= 3
    # the crown follows the exact verdict, not the published numbers
    assert st["crowned"] is crown["crowned"]
    assert json.dumps(st).count(repr(crown["s_challenger"])) == 0

