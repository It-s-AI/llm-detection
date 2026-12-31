"""DetectorWorker end to end with fakes: queue and billing are real (sqlite), the pod is a fake runner."""

import contextlib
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


def _setup(tmp_path, runner, review=False):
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


def _submit(w, sid="s1", hk="5Fminer", reg_block=1, sha=SHA):
    q = w.billing.make_quote(hk, [30] * 80)
    w.billing.accounts.record_payment(f"tao:{sid}", hk, q["hold_cents"], 0)
    w.queue.create(sid, hk, bundle_url="https://example.org/b.tar", bundle_sha256=sha, bundle_bytes=10,
                   period_id="p1", quote_id=q["id"], hold_cents=q["hold_cents"], reg_block=reg_block)
    w.billing.start(q["id"], sid)
    w.queue.enqueue(sid)
    return q


def test_quote_is_the_review_and_the_pod():
    from humanizer_eval.billing.prices import quote

    st = quote(PriceCard.load(CARD), [30] * 80, [])
    assert [i.item for i in st.items] == ["code_review", "lium:h100"]  # DD-18: the review, then the pod
    assert st.total_cents == 1100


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
    w, _ = _setup(tmp_path, FakeRunner(_answers(_period(), smart=True)), review=True)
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
    w, _ = _setup(tmp_path, FakeRunner(_answers(_period(), smart=True)), review=True)
    _submit(w)
    w.run_once()
    w.reject("s1", "reads the gold from the filesystem")
    assert not (tmp_path / "king_state.json").exists()
    assert w.env.store_for("p1").status("s1")["crowned"] is False


def test_crown_is_automatic_by_default(tmp_path):
    w, _ = _setup(tmp_path, FakeRunner(_answers(_period(), smart=True)))
    assert w.env.require_review is False
    _submit(w)
    assert w.run_once()["crowned"] is True
    assert w._current_king_id() == "s1"


class InfraRunner(FakeRunner):
    """Fails on our side on the executors it is told are bad; records the ranking it was given."""

    def __init__(self, outputs, bad=("ex1",), ok_after=None):
        super().__init__(outputs)
        self.bad, self.seen = set(bad), []
        self.rank = lambda ex: ex

    def run(self, sub, items, seed, workdir):
        self.calls += 1
        ranked = self.rank([{"id": "ex1"}, {"id": "ex2"}])
        self.seen.append([e["id"] for e in ranked])
        ex = ranked[0]["id"] if ranked else None
        if ex is None or ex in self.bad:
            return RunOutput("infra_error", {}, 120.0, "pod died", {"attempts": [{"executor": ex}]})
        return RunOutput("ok", dict(self.outputs), 900.0, "")


def test_infra_error_is_retried_once_at_once_on_another_executor(tmp_path):
    r = InfraRunner(_answers(_period(), smart=False), bad=("ex1",))
    w, _ = _setup(tmp_path, r)
    _submit(w)
    out = w.run_once()
    assert out["state"] == "queued" and w.billing.accounts.hold("s1").status == "open"  # not charged
    assert w.queue.get("s1").state == "queued"  # no timer: due at once
    assert w.run_once()["state"] == "done"
    assert r.seen == [["ex1", "ex2"], ["ex2"]]  # the failed executor left out
    assert w.billing.accounts.hold("s1").charged_cents == 113  # only the good run's 15 min
    assert w.halted() is None


def test_second_infra_failure_parks_halts_and_alerts_then_resume(tmp_path):
    r = InfraRunner(_answers(_period(), smart=False), bad=("ex1", "ex2"))
    w, _ = _setup(tmp_path, r)
    alerts = []
    w._alert = lambda text, dedupe=None: alerts.append(text)
    _submit(w)
    w.run_once()
    out = w.run_once()
    assert out["state"] == "paused" and w.billing.accounts.hold("s1").status == "open"
    assert w.env.store_for("p1").load_record("s1")["paused_infra"] == "pod died"
    assert w.halted() is not None and any("HALTED" in a for a in alerts)
    calls = r.calls
    assert w.run_once() is None and r.calls == calls  # halted: nothing runs, no pod
    r.bad = {"ex1"}  # the owner fixed something; a fresh retry budget
    assert w.resume() == {"resumed": ["s1"]}
    assert w.halted() is None
    assert w.run_once()["state"] == "queued"  # ex1 still bad: once more, on ex2
    assert w.run_once()["state"] == "done"
    assert r.seen[-2:] == [["ex1", "ex2"], ["ex2"]]
    assert w.billing.accounts.hold("s1").charged_cents == 113  # only the good run


def test_failing_king_rerun_halts_after_two_tries(tmp_path):
    w, ctx = _setup(tmp_path, FakeRunner(_answers(_period(), smart=True)))
    _submit(w)
    w.run_once()  # s1 is king on p1
    w.env.archive.kept.add("s1")
    w.env.archive.open_to = lambda sid, dest: (_ for _ in ()).throw(OSError("disk"))
    ctx2 = DetectorPeriod("p2", ctx.items, ctx.gold, seed=8)
    w.env.period = lambda: ctx2
    assert w.run_once() is None and w.halted() is None  # first failure: once more
    assert w.run_once() is None and w.halted() is not None  # second: halted
    w.resume()
    assert w.halted() is None


def test_king_answers_that_cannot_be_stored_halt_instead_of_a_new_rerun(tmp_path):
    r = FakeRunner(_answers(_period(), smart=True))
    w, ctx = _setup(tmp_path, r)
    _submit(w)
    w.run_once()  # s1 is king on p1
    w.env.archive.kept.add("s1")
    w.env.archive.open_to = lambda sid, dest: dest
    ctx2 = DetectorPeriod("p2", ctx.items, ctx.gold, seed=8)
    w.env.period = lambda: ctx2
    save = w.env.king_outputs.save
    w.env.king_outputs.save = lambda ko: (_ for _ in ()).throw(OSError(28, "No space left on device"))
    calls = r.calls
    assert w.run_once() is None and r.calls == calls + 1
    assert w.halted() is not None
    assert w.run_once() is None and r.calls == calls + 1  # halted: no second rental
    w.env.king_outputs.save = save
    w.resume()
    assert w.halted() is None


def test_a_park_resumed_by_hand_keeps_one_retry_on_another_executor(tmp_path):
    r = InfraRunner(_answers(_period(), smart=False), bad=("ex1", "ex2"))
    w, _ = _setup(tmp_path, r)
    _submit(w)
    w.run_once()
    assert w.run_once()["state"] == "paused"  # parked, halted
    w.queue.update("s1", state="queued", retry_at=None)  # scripts/parked.py resume
    w.resume()
    r.bad = {"ex1"}
    assert w.run_once()["state"] == "queued" and w.halted() is None  # one failure: retried, not parked
    assert w.run_once()["state"] == "done"


def test_a_period_switch_during_the_step_requeues_the_row(tmp_path):
    r = FakeRunner(_answers(_period(), smart=False))
    w, ctx = _setup(tmp_path, r)
    _submit(w)

    class Switched:  # the step read p1; CURRENT now names p2
        def __call__(self):
            return ctx

        def _current(self):
            return "p2"

    w.env.period = Switched()
    assert w.run_once() is None and r.calls == 0
    row = w.queue.get("s1")
    assert row.state == "queued" and row.attempts == 0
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
    w.env.king_outputs.path_for("p1", BASELINE_ID).unlink()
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


def test_ban_strikes_the_crown_and_refuses_new_submissions(tmp_path):
    from detector_eval.leaderboard import build_payload

    w, ctx = _setup(tmp_path, FakeRunner(_answers(_period(), smart=True)))
    _submit(w)
    assert w.run_once()["crowned"] is True and w._current_king_id() == "s1"
    out = w.ban("5Fminer", "reads the gold")
    assert out == {"hotkey": "5Fminer", "struck": ["s1"], "king": BASELINE_ID}
    st = KingState.from_json((tmp_path / "king_state.json").read_text())
    assert build_payload(st, lambda sid: 0.7)["kings"] == []  # the leaderboard follows the king history
    # the baseline's answers on the period come back from the per-king copy: no pod, no owner action
    assert w._king(ctx).submission_id == BASELINE_ID
    # a new submission of the banned hotkey is given up unpaid
    _submit(w, sid="s2", reg_block=2)
    assert w.run_once()["state"] == "failed"
    assert w.billing.accounts.hold("s2").status != "settled"
    assert w.billing.accounts.hold("s2").charged_cents in (0, None)
    assert w.unban("5Fminer")["was_banned"] is True


def test_ban_of_a_previous_king_closes_ranks(tmp_path):
    w, _ = _setup(tmp_path, FakeRunner(_answers(_period(), smart=True)))
    _submit(w, sid="s1", hk="5Fa")
    w.run_once()
    st = KingState.from_json((tmp_path / "king_state.json").read_text())
    from datetime import UTC, datetime

    st.apply_crown("s9", "5Fb", datetime(2030, 1, 1, tzinfo=UTC), 0.01)
    (tmp_path / "king_state.json").write_text(st.to_json())
    assert w.ban("5Fa", "abuse")["king"] == "s9"
    st = KingState.from_json((tmp_path / "king_state.json").read_text())
    assert [e.submission_id for e in st.history] == [BASELINE_ID, "s9"]



def test_hold_is_two_hours_at_the_max_price_and_the_rest_comes_back(tmp_path):
    """Owner 2026-12-17: hold the maximum (2 h at the card's pod price), charge the hours used, return the rest;
    a run longer than the hold is charged the hold at most."""
    card = PriceCard.load(CARD)
    assert card.raw["lium"] == {"rate_per_hour_usd": 4.5, "quote_hours": 2.0}
    w, _ = _setup(tmp_path, FakeRunner(_answers(_period(), smart=False), seconds=900.0))  # 15 min
    q = _submit(w)
    assert q["hold_cents"] == 1100  # + up to $2 for the code review (DD-18)
    assert w.billing.accounts.available("5Fminer") == 0  # all of it held
    w.run_once()
    assert w.billing.accounts.hold("s1").charged_cents == 113  # 0.25 h x $4.5, rounded up
    assert w.billing.accounts.available("5Fminer") == 1100 - 113  # the rest is back on the balance


def test_a_run_longer_than_the_hold_is_charged_the_hold(tmp_path):
    w, _ = _setup(tmp_path, FakeRunner(_answers(_period(), smart=False), seconds=3 * 3600.0))
    _submit(w)
    w.run_once()
    assert w.billing.accounts.hold("s1").charged_cents == 900  # the pod's part of the hold, at most
    assert w.billing.accounts.available("5Fminer") == 200


# --- crowns decided against the king of now; bans hold at crown time -----------------------------------
def _perfect(ctx):
    return {it["id"]: json.dumps([1.0 if w.startswith("AI") else 0.0 for w in it["text"].split()])
            for it in ctx.items}  # fmt: skip


class BySub(FakeRunner):
    def __init__(self, by_sid):
        super().__init__({})
        self.by_sid = by_sid

    def run(self, sub, items, seed, workdir):
        self.calls += 1
        return RunOutput("ok", dict(self.by_sid[sub.submission_id]), 1800.0, "")


class FlakyArchive(FakeArchive):
    def __init__(self, fail=()):
        super().__init__()
        self.fail = set(fail)

    def store(self, sid, url, sha, max_bytes):
        if sid in self.fail:
            raise OSError("hf down")
        super().store(sid, url, sha, max_bytes)


def _retry(w, sid):
    w.queue.update(sid, state="queued", retry_at=None)
    return w.run_once()


def test_a_crown_that_waited_is_decided_again_against_the_newer_king(tmp_path):
    """A won against the baseline but its archive failed; B was crowned meanwhile. A's crown used to be
    applied on top of B without A ever meeting B."""
    ctx = _period()
    w, _ = _setup(tmp_path, BySub({"A": _answers(ctx, smart=True), "B": _perfect(ctx)}))
    w.env.archive = FlakyArchive(fail={"A"})
    _submit(w, sid="A", hk="5Fa")
    assert w.run_once()["state"] == "paused" and w.billing.accounts.hold("A").status == "settled"
    _submit(w, sid="B", hk="5Fb", reg_block=2, sha="cd" * 32)
    assert w.run_once()["crowned"] is True and w._current_king_id() == "B"
    w.env.archive.fail.clear()
    out = _retry(w, "A")
    assert out["crowned"] is False and w._current_king_id() == "B"
    assert w.env.king_outputs.load("p1").submission_id == "B"
    st = w.env.store_for("p1").status("A")
    assert st["stage"] == "done" and st["crowned"] is False


def _half(ctx):
    """Right on 3 texts of 4, all AI words missed on the rest: beats the baseline, not a perfect detector."""
    out = _perfect(ctx)
    for k, it in enumerate(ctx.items):
        if k % 4 == 1:
            out[it["id"]] = json.dumps([0.1] * len(it["text"].split()))
    return out


def test_a_crown_that_waited_and_still_wins_is_crowned_over_the_newer_king(tmp_path):
    ctx = _period()
    w, _ = _setup(tmp_path, BySub({"A": _perfect(ctx), "B": _half(ctx)}))
    w.env.archive = FlakyArchive(fail={"A"})
    _submit(w, sid="A", hk="5Fa")
    w.run_once()
    _submit(w, sid="B", hk="5Fb", reg_block=2, sha="cd" * 32)
    assert w.run_once()["crowned"] is True
    w.env.archive.fail.clear()
    assert _retry(w, "A")["crowned"] is True and w._current_king_id() == "A"
    assert w.env.store_for("p1").load_record("A")["crown_redecided"]["king"] == "B"


def test_a_hotkey_banned_while_its_crown_waited_is_not_crowned(tmp_path):
    ctx = _period()
    w, _ = _setup(tmp_path, BySub({"A": _answers(ctx, smart=True)}))
    w.env.archive = FlakyArchive(fail={"A"})
    _submit(w, sid="A", hk="5Fa")
    w.run_once()
    w.ban("5Fa", "abuse")
    w.env.archive.fail.clear()
    assert _retry(w, "A")["crowned"] is False
    assert w._current_king_id() == BASELINE_ID


def test_a_hotkey_banned_during_its_run_is_not_crowned(tmp_path):
    ctx = _period()
    w, _ = _setup(tmp_path, None)

    class BanMidRun(FakeRunner):
        def run(self, sub, items, seed, workdir):
            w.ban("5Fa", "abuse")
            return super().run(sub, items, seed, workdir)

    w.env.runner_for = lambda sub: BanMidRun(_answers(ctx, smart=True))
    _submit(w, sid="A", hk="5Fa")
    assert w.run_once()["crowned"] is False and w._current_king_id() == BASELINE_ID


def test_approve_refuses_a_banned_hotkey(tmp_path):
    w, _ = _setup(tmp_path, FakeRunner(_answers(_period(), smart=True)), review=True)
    _submit(w)
    w.run_once()
    w.ban("5Fminer", "abuse")
    assert w.approve("s1")["crowned"] is False and w._current_king_id() == BASELINE_ID


def test_no_decision_against_a_stale_king_when_the_king_of_now_is_unavailable(tmp_path):
    """The king changed during the run and its answers on this period cannot be had: the challenger used to
    be decided (and charged) against the old king's answers."""
    ctx = _period()
    w, _ = _setup(tmp_path, None)

    class KingChangesMidRun(FakeRunner):
        def run(self, sub, items, seed, workdir):
            st = w._state()
            from datetime import UTC, datetime

            st.apply_crown("s9", "5Fz", datetime(2030, 1, 1, tzinfo=UTC), 0.01)  # no answers of s9 on p1
            Path(w.env.king_state_path).write_text(st.to_json())
            return super().run(sub, items, seed, workdir)

    w.env.runner_for = lambda sub: KingChangesMidRun(_answers(ctx, smart=True))
    _submit(w, sid="A", hk="5Fa")
    out = w.run_once()
    assert out["state"] == "paused"
    assert w.billing.accounts.hold("A").status == "open"  # nothing charged
    assert w.env.store_for("p1").load_run("A") is not None  # the pod is never paid twice


def test_no_plaintext_texts_or_answers_stay_in_the_workdir(tmp_path):
    """run_pod_job leaves in/items.jsonl (the period's texts) and result/outputs.jsonl behind; the worker
    scrubs them after every run."""
    ctx = _period()

    class Writes(FakeRunner):
        def run(self, sub, items, seed, workdir):
            (workdir / "in").mkdir(parents=True)
            (workdir / "in" / "items.jsonl").write_text("secret")
            (workdir / "result").mkdir()
            (workdir / "result" / "outputs.jsonl").write_text("answers")
            (workdir / "build.log").write_text("ours")
            return super().run(sub, items, seed, workdir)

    w, _ = _setup(tmp_path, Writes(_answers(ctx, smart=False)))
    _submit(w)
    w.run_once()
    wd = tmp_path / "work" / "s1"
    assert not (wd / "in").exists() and not (wd / "result").exists() and (wd / "build.log").exists()
    assert (tmp_path / "work").stat().st_mode & 0o077 == 0


def _king_on_new_period(tmp_path, w, ctx, runner):
    """s1 crowned on p1; a new period p2 whose king answers must come from a re-run of s1's bundle."""
    w.env.archive.kept.add("s1")

    def open_to(sid, dest):
        dest.write_bytes(b"plaintext bundle")
        return dest

    w.env.archive.open_to = open_to
    w.env.runner_for = lambda sub: runner
    ctx2 = DetectorPeriod("p2", ctx.items, ctx.gold, seed=8)
    w.env.period = lambda: ctx2
    return ctx2


def test_king_rerun_retry_goes_to_another_executor(tmp_path):
    """The king re-run's retry used runner_for directly: the deterministic ranking rented the same failing
    executor again ~5 s later, paid a second pod there and halted the queue."""
    w, ctx = _setup(tmp_path, FakeRunner(_answers(_period(), smart=True)))
    _submit(w)
    w.run_once()  # s1 is king on p1
    r = InfraRunner(_answers(ctx, smart=True), bad=("ex1",))
    ctx2 = _king_on_new_period(tmp_path, w, ctx, r)
    from humanizer_eval.intake.worker import KingUnavailable

    with pytest.raises(KingUnavailable):
        w._king(ctx2)
    assert w.halted() is None
    assert w._king(ctx2).submission_id == "s1"
    assert r.seen == [["ex1", "ex2"], ["ex2"]] and w.halted() is None


def test_king_rerun_leaves_no_plaintext_and_start_cleans_a_killed_run(tmp_path):
    """The decrypted king bundle and the period's texts sat in a random TemporaryDirectory that a killed
    process (deploy restart, OOM) never removed; nothing swept the workdir at start."""
    from detector_eval.worker import clean_workdir

    w, ctx = _setup(tmp_path, FakeRunner(_answers(_period(), smart=True)))
    _submit(w)
    w.run_once()
    seen = {}

    class Looks(FakeRunner):
        def run(self, sub, items, seed, workdir):
            seen["bundle"] = sub.bundle.exists()
            (workdir / "in").mkdir(parents=True)
            (workdir / "in" / "items.jsonl").write_text("secret")
            return super().run(sub, items, seed, workdir)

    ctx2 = _king_on_new_period(tmp_path, w, ctx, Looks(_answers(ctx, smart=True)))
    assert w._king(ctx2).submission_id == "s1" and seen["bundle"]
    wd = tmp_path / "work"
    assert not (wd / "king-p2").exists()
    # what a killed process leaves: a king dir, an old tmp dir, a challenger's in/ and result/
    for d in ("king-p3/run/in", "tmpab12/run/in", "s9/in", "s9/result"):
        (wd / d).mkdir(parents=True)
        (wd / d / "items.jsonl").write_text("secret")
    (wd / "king-p3" / "bundle.tar").write_bytes(b"plaintext bundle")
    (wd / "s9" / "build.log").write_text("ours")
    clean_workdir(wd)
    assert sorted(p.name for p in wd.iterdir()) == ["s9"]
    assert [p.name for p in (wd / "s9").iterdir()] == ["build.log"]


def test_a_ban_landing_before_the_crown_is_written_wins(tmp_path):
    """The ban check in _finish_crown_step came before a possibly hour-long king re-run; _apply_crown did not
    check again, so a ban written meanwhile (detector_crown.py, another process) was ignored."""
    w, _ = _setup(tmp_path, FakeRunner(_answers(_period(), smart=True)))
    _submit(w)
    real = w._apply_crown

    def ban_first(pending, store, outputs):  # detector_crown.py ban in its own process, meanwhile
        (tmp_path / "banned.json").write_text(json.dumps({pending["hotkey"]: {"reason": "abuse"}}))
        return real(pending, store, outputs)

    w._apply_crown = ban_first
    out = w.run_once()
    assert out["crowned"] is False and w._current_king_id() == BASELINE_ID
    assert w.env.store_for("p1").status("s1")["crowned"] is False


def test_approve_never_reruns_the_king_or_counts_a_failure(tmp_path):
    """approve() in the review tool went through _king: with the king's answers missing, the tool's
    raising runner counted as a king re-run failure, and two of them halted the server's queue."""
    w, _ = _setup(tmp_path, BySub({"s1": _perfect(_period()), "s2": _half(_period())}), review=True)
    _submit(w, "s1", hk="5Fa")
    w.run_once()
    _submit(w, "s2", hk="5Fb", sha="cd" * 32)
    w.run_once()
    assert w.approve("s1")["crowned"] is True
    w.env.king_outputs.path("p1").unlink()  # s1's answers on the period are not stored
    w.env.king_outputs.path_for("p1", "s1").unlink(missing_ok=True)
    w.env.archive.kept.add("s1")
    w.env.runner_for = lambda sub: (_ for _ in ()).throw(RuntimeError("no pod runs from the review tool"))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="not stored"):
            w.approve("s2")
    assert w.halted() is None and not (tmp_path / "infra").exists()


def _new_card_billing(w, archive_root):
    import copy

    raw = copy.deepcopy(PriceCard.load(CARD).raw)
    raw["version"], raw["lium"]["rate_per_hour_usd"] = "detector-2099-01-01", 9.0
    return BillingService(PriceCard(raw), w.billing.accounts, card_archive_root=archive_root)


def test_a_card_change_settles_held_runs_with_the_quotes_card_from_the_detector_archive(tmp_path):
    """Held under the old card, the server restarts with a new one: the run is settled with the quote's card,
    found in the detector's own archive (configs/detector_price_cards), not the humanizer's."""
    import shutil

    w, _ = _setup(tmp_path, FakeRunner(_answers(_period(), smart=False)))
    _submit(w)
    arch = tmp_path / "detector_price_cards"
    arch.mkdir()
    shutil.copy(CARD, arch / "old.json")
    w.billing = _new_card_billing(w, arch)
    assert w.run_once()["state"] == "done"
    h = w.billing.accounts.hold("s1")
    assert h.status == "settled" and h.charged_cents == 225  # the quote's $4.5/h, not the new $9/h


def test_the_shipped_detector_card_is_in_the_detector_archive():
    from humanizer_eval.billing.prices import card_archive

    root = CARD.parent / "detector_price_cards"
    assert PriceCard.load(CARD).sha256 in card_archive(root)


def test_a_missing_quote_card_publishes_no_score(tmp_path):
    w, _ = _setup(tmp_path, FakeRunner(_answers(_period(), smart=False)))
    _submit(w)
    w.billing = _new_card_billing(w, tmp_path / "empty")
    with contextlib.suppress(Exception):
        w.run_once()
    assert w.billing.accounts.hold("s1").status != "settled"
    st = w.env.store_for("p1").status("s1") or {}
    assert st.get("stage") not in ("done", "archiving") and "S" not in st


class _Periods:
    """CURRENT names one period; older ones load by id (CurrentDetectorPeriod's _current/_get)."""

    def __init__(self, *ctxs):
        self.by_id = {c.period_id: c for c in ctxs}
        self.cur = ctxs[0].period_id

    def __call__(self):
        return self.by_id[self.cur]

    def _current(self):
        return self.cur

    def _get(self, pid):
        return self.by_id[pid]


def test_a_crown_that_waited_through_a_new_king_and_a_new_period_is_decided_on_its_own_period(tmp_path):
    """A won on p1 but its archive failed; B was crowned and the period moved to p2. A used to be parked
    for good ('decide by hand', with no tool to do it); it is decided against B's answers on p1."""
    ctx = _period()
    w, _ = _setup(tmp_path, BySub({"A": _perfect(ctx), "B": _half(ctx)}))
    w.env.archive = FlakyArchive(fail={"A"})
    _submit(w, sid="A", hk="5Fa")
    w.run_once()
    _submit(w, sid="B", hk="5Fb", reg_block=2, sha="cd" * 32)
    assert w.run_once()["crowned"] is True and w._current_king_id() == "B"
    ctx2 = DetectorPeriod("p2", ctx.items, ctx.gold, seed=8)
    w.env.period = _Periods(ctx, ctx2)
    w.env.period.cur = "p2"
    w.env.king_outputs.save(KingRunOutputs("p2", ctx2.h_id, "B", "5Fb", _half(ctx2)))  # B's on p2: stored
    w.env.archive.fail.clear()
    out = _retry(w, "A")
    assert out["crowned"] is True and w._current_king_id() == "A"
    assert w.env.store_for("p1").load_record("A")["crown_redecided"]["king"] == "B"


def test_approve_after_a_new_king_and_a_new_period_decides_on_the_runs_period(tmp_path):
    w, _ = _setup(tmp_path, BySub({"s1": _perfect(_period()), "s2": _half(_period())}), review=True)
    ctx = _period()
    _submit(w, "s1", hk="5Fa")
    w.run_once()
    _submit(w, "s2", hk="5Fb", sha="cd" * 32)
    w.run_once()
    assert w.approve("s2")["crowned"] is True
    ctx2 = DetectorPeriod("p2", ctx.items, ctx.gold, seed=8)
    w.env.period = _Periods(ctx, ctx2)
    w.env.period.cur = "p2"
    assert w.approve("s1")["crowned"] is True and w._current_king_id() == "s1"


def test_king_outputs_are_replaced_whole_and_a_torn_file_reads_as_missing(tmp_path):
    ko = KingOutputs(tmp_path / "kings", KEY)
    run = KingRunOutputs("p1", "h", "s1", "hk", {"a": "[0.5]"})
    ko.save(run)
    assert ko.load("p1") == run and ko.load_for("p1", "s1") == run
    assert not list((tmp_path / "kings").rglob("*.part"))
    p = ko.path("p1")
    p.write_bytes(p.read_bytes()[:20])  # a write cut short
    assert ko.load("p1") is None and ko.load_for("p1", "s1") == run
    ko.save(run)
    assert ko.load("p1") == run


def test_a_run_from_an_older_period_is_never_decided_against_another_periods_king_answers(tmp_path):
    """A's run is stored on p1 but not settled; the period moves to p2 and p1's king answers cannot be read.
    A must wait (nothing charged) instead of being decided against the king's answers on p2."""
    ctx = _period()
    w, _ = _setup(tmp_path, None)
    _submit(w, sid="A", hk="5Fa")
    w.env.store_for("p1").save_run("A", RunOutput("ok", _answers(ctx, smart=False), 1800.0, ""))
    items2 = [{**it, "id": it["id"].replace("p1-", "p2-")} for it in ctx.items]
    gold2 = {k.replace("p1-", "p2-"): v for k, v in ctx.gold.items()}
    ctx2 = DetectorPeriod("p2", items2, gold2, seed=8)
    w.env.period = _Periods(ctx, ctx2)
    w.env.period.cur = "p2"
    w.env.king_outputs.save(KingRunOutputs("p2", ctx2.h_id, BASELINE_ID, "owner-baseline",
                                           _answers(ctx2, smart=False)))  # fmt: skip
    for f in (tmp_path / "kings" / "p1").rglob("*.enc"):
        f.write_bytes(b"torn")
    out = w.run_once()
    assert out["state"] == "paused"
    assert w.billing.accounts.hold("A").status == "open"
    assert w._current_king_id() == BASELINE_ID
