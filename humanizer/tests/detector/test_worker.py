"""DetectorWorker end to end with fakes: queue and billing are real (sqlite), the pod is a fake runner."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from detector_eval.context import DetectorPeriod
from detector_eval.kings import KingOutputs, KingRunOutputs
from detector_eval.worker import DetectorEnv, DetectorWorker
from humanizer_eval.billing import Accounts, BillingService, PriceCard
from humanizer_eval.evaluation.pipeline import SubmissionStore
from humanizer_eval.evaluation.runners import RunOutput
from humanizer_eval.intake.queue import SubmissionQueue
from humanizer_eval.intake.worker import BASELINE_ID
from humanizer_eval.scoring.crown import KingState

CARD = Path(__file__).resolve().parents[2] / "configs" / "detector_price_card.json"
KEY = b"k" * 32
SHA = "ab" * 32


def _period(n=80):
    items, gold = [], {}
    for k in range(n):
        ai = k % 2 == 1
        tid = f"p1-{k:05d}"
        words = [("AI" if ai else "") + f"w{j}" for j in range(30)]
        items.append({"id": tid, "text": " ".join(words)})
        gold[tid] = {"labels": [1 if ai else 0] * 30, "label": ai, "tier": "mid" if ai else None,
                     "mode": "ai" if ai else "human", "model": "m" if ai else None}
    return DetectorPeriod("p1", items, gold, seed=7)


def _answers(ctx, smart):
    out = {}
    for it in ctx.items:
        out[it["id"]] = json.dumps([1.0 if (smart and w.startswith("AI")) else 0.4 for w in it["text"].split()])
    return out


class FakeRunner:
    def __init__(self, outputs, status="ok", seconds=1800.0):
        self.outputs, self.status, self.seconds, self.calls = outputs, status, seconds, 0

    def run(self, sub, items, seed, workdir):
        self.calls += 1
        return RunOutput(self.status, dict(self.outputs), self.seconds, "" if self.status == "ok" else "boom")


class FakeArchive:
    def __init__(self):
        self.kept = set()

    def has(self, sid):
        return sid in self.kept

    def store(self, sid, url, sha, max_bytes):
        self.kept.add(sid)


def _setup(tmp_path, runner, review=True):
    ctx = _period()
    queue = SubmissionQueue(tmp_path / "queue.sqlite")
    accounts = Accounts(tmp_path / "billing.sqlite")
    billing = BillingService(PriceCard.load(CARD), accounts)
    kings = KingOutputs(tmp_path / "kings", KEY)
    kings.save(KingRunOutputs("p1", ctx.h_id, BASELINE_ID, "owner-baseline", _answers(ctx, smart=False)))
    stores = {}
    env = DetectorEnv(
        period=lambda: ctx,
        store_for=lambda pid: stores.setdefault(pid, SubmissionStore(tmp_path / "subs" / pid, KEY)),
        runner_for=lambda sub: runner,
        king_outputs=kings,
        king_state_path=tmp_path / "king_state.json",
        archive=FakeArchive(),
        key=KEY,
        workdir=tmp_path / "work",
        crown_kw={"n_boot": 200, "alpha": 0.05, "delta_min": 0.005},
        require_review=review,
    )
    w = DetectorWorker(queue, SimpleNamespace(enqueue_ready=lambda: None), billing, env)
    return w, ctx


def _submit(w, sid="s1", hk="5Fminer"):
    q = w.billing.make_quote(hk, [30] * 80)
    w.billing.accounts.record_payment(f"tao:{sid}", hk, q["hold_cents"], 0)
    w.queue.create(sid, hk, bundle_url="https://example.org/b.tar", bundle_sha256=SHA, bundle_bytes=10,
                   period_id="p1", quote_id=q["id"], hold_cents=q["hold_cents"], reg_block=1)
    w.billing.start(q["id"], sid)
    w.queue.enqueue(sid)
    return q


def test_quote_is_pod_only():
    from humanizer_eval.billing.prices import quote

    st = quote(PriceCard.load(CARD), [30] * 80, [])
    assert [i.item for i in st.items] == ["lium:h100"]
    assert st.total_cents == 900


def test_weak_challenger_is_charged_pod_hours_and_not_crowned(tmp_path):
    w, _ = _setup(tmp_path, FakeRunner(_answers(_period(), smart=False)))
    _submit(w)
    out = w.run_once()
    assert out == {"submission_id": "s1", "state": "done", "crowned": False}
    h = w.billing.accounts.hold("s1")
    assert h.status == "settled" and h.charged_cents == 225  # 0.5 h x $4.5
    st = w.env.store_for("p1").status("s1")
    assert st["stage"] == "done" and st["crowned"] is False and abs(st["delta"]) < 1e-9
    assert not (tmp_path / "king_state.json").exists()


def test_strong_challenger_waits_for_review_then_is_crowned(tmp_path):
    w, _ = _setup(tmp_path, FakeRunner(_answers(_period(), smart=True)))
    _submit(w)
    out = w.run_once()
    assert out["crowned"] is None and w.env.archive.has("s1")
    assert (tmp_path / "reviews" / "s1.json").exists()
    assert w.env.store_for("p1").status("s1")["stage"] == "review"
    assert w._current_king_id() == BASELINE_ID  # nothing counts before the review
    assert w.approve("s1") == {"submission_id": "s1", "crowned": True}
    st = KingState.from_json((tmp_path / "king_state.json").read_text())
    assert st.current.submission_id == "s1" and st.current.hotkey == "5Fminer"
    assert w.env.king_outputs.load("p1").submission_id == "s1"  # the next challenger meets the new king
    assert w.env.store_for("p1").status("s1")["crowned"] is True


def test_rejected_crown_never_counts(tmp_path):
    w, _ = _setup(tmp_path, FakeRunner(_answers(_period(), smart=True)))
    _submit(w)
    w.run_once()
    w.reject("s1", "reads the gold from the filesystem")
    assert not (tmp_path / "king_state.json").exists()
    assert w.env.store_for("p1").status("s1")["crowned"] is False


def test_without_review_the_crown_is_applied(tmp_path):
    w, _ = _setup(tmp_path, FakeRunner(_answers(_period(), smart=True)), review=False)
    _submit(w)
    assert w.run_once()["crowned"] is True
    assert w._current_king_id() == "s1"


def test_infra_error_pauses_without_charge(tmp_path):
    w, _ = _setup(tmp_path, FakeRunner({}, status="infra_error"))
    _submit(w)
    out = w.run_once()
    assert out["state"] == "paused"
    assert w.billing.accounts.hold("s1").status == "open"


def test_miner_error_is_charged_and_scores_as_wrong(tmp_path):
    w, _ = _setup(tmp_path, FakeRunner({}, status="miner_error"))
    _submit(w)
    out = w.run_once()
    assert out["state"] == "done" and out["crowned"] is False
    assert w.billing.accounts.hold("s1").status == "settled"


def test_restart_after_run_does_not_rerun_pod(tmp_path):
    r = FakeRunner(_answers(_period(), smart=False))
    w, ctx = _setup(tmp_path, r)
    _submit(w)
    w.queue.claim()
    store = w.env.store_for("p1")
    store.save_run("s1", r.run(None, ctx.items, 0, tmp_path))
    w.queue.update("s1", state="queued")
    w.run_once()
    assert r.calls == 1


def test_queue_held_without_baseline_answers(tmp_path):
    w, _ = _setup(tmp_path, FakeRunner({}))
    w.env.king_outputs.path("p1").unlink()
    _submit(w)
    assert w.run_once() is None
    assert w.queue.get("s1").state == "queued"


@pytest.mark.parametrize("smart", [True])
def test_miner_king_rerun_from_private_archive(tmp_path, smart):
    from detector_eval.kings import PrivateArchive

    w, ctx = _setup(tmp_path, FakeRunner(_answers(_period(), smart=True)), review=False)
    _submit(w)
    w.run_once()
    # a new period: the king (s1) is re-run from the encrypted archive at the owner's cost
    arch = PrivateArchive(tmp_path / "arch", KEY)
    (tmp_path / "arch" / "s1").mkdir(parents=True)
    plain = tmp_path / "b.tar"
    plain.write_bytes(b"bundle-bytes")
    from detector_eval.kings import encrypt_file

    sha = encrypt_file(KEY, plain, arch.path("s1"))
    (arch.path("s1").parent / "sha256").write_text(sha)
    w.env.archive = arch
    ctx2 = DetectorPeriod("p2", ctx.items, ctx.gold, seed=8)
    w.env.period = lambda: ctx2
    ko = w._king(ctx2)
    assert ko.submission_id == "s1" and ko.period_id == "p2"
    assert w.env.king_outputs.load("p2").submission_id == "s1"
