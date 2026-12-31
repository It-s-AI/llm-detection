"""The queue worker of the detector competition (detector-spec DD-01, DD-03, DD-04, DD-20..DD-40).

It is the humanizer's ``QueueWorker`` with another evaluation in the middle: the queue, the holds, the
bundle checks at the pinned commit (``_read_bundle``), copies and lost registrations, pauses with backoff,
parking for the owner and the restart recovery are inherited unchanged. One submission:

1. the hold is open (``IntakeService`` opened it when the miner paid);
2. the code review (DD-18, ``code_review.py``): before any pod, the bundle's code is read from the pinned
   commit and reviewed by Claude Opus: clean goes on, a violation is closed with the verdict (the miner
   pays the review), a gray zone waits for the owner (``scripts/detector_crown.py code-ok|code-reject``);
3. the pod run: ``runner_for(sub).run(sub, period.items, ...)`` with the detector harness (``harness_detector``),
   saved (a restart never pays the pod twice);
4. the score: the validator's reward over every word (``score_outputs``), per tier / mode / model (private);
5. the crown: the paired bootstrap against the king's stored answers on the same texts (``crown_test``),
   under the crown lock, against the king of that moment;
6. the charge: the pod hours (and the review) on the detector price card (``billing.finish``), the rest of the hold returned;
7. a winner's bundle is copied to the **private** archive (encrypted; never published, DD-03) and the crown
   is applied at once (DD-04, owner 2026-12-17: presumption of innocence; the owner checks kings now and
   then and bans an abuser with ``scripts/detector_crown.py ban <hotkey>``). With ``require_review``
   (opt-in) the crown waits for the owner's review instead (``approve|reject <id>``). A crown that waited (its
   archive failed) while another was crowned is decided again against the king of now (stored answers, no
   pod); a hotkey banned meanwhile is never crowned.

A failure on our side (no pod, a pod that died, a crash of ours) is never charged, and never retried on a
timer (owner 2026-12-17): the submission gets ONE more run at once on another executor (the failed ones
excluded); if that fails too it is parked (its hold kept, ``paused_infra`` in its record), the detector
queue HALTS (``<state>/HALTED``: no new evaluation starts) and the owner is alerted; after a look the owner
runs ``scripts/detector_crown.py resume``. A king re-run that fails twice on a period halts the queue too.

A banned hotkey (``<state>/banned.json``) loses its crowns (the kings after and before it close ranks, the
leaderboard follows within a minute) and its submissions are refused (intake) or given up unpaid (queue).

The king's answers on a period (``KingOutputs``) are made once per period: the owner's baseline by the
owner (``scripts/detector_cli.py king-baseline``), a miner king by re-running its archived bundle at the
owner's cost.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from detector_eval.code_review import ReviewResult, ReviewUnavailable, card_review_line
from detector_eval.context import DetectorPeriod
from detector_eval.crown import crown_test
from detector_eval.disclosure import public_verdict
from detector_eval.evaluate import score_outputs
from detector_eval.kings import KingOutputs, KingRunOutputs, PrivateArchive
from detector_eval.metric import word_table
from humanizer_eval.billing.prices import statement as make_statement
from humanizer_eval.evaluation.pipeline import EvaluationPaused, SubmissionStore
from humanizer_eval.evaluation.runners import Runner, RunOutput, Submission
from humanizer_eval.intake.queue import Row, SubmissionQueue
from humanizer_eval.intake.worker import BASELINE_ID, KingUnavailable, QueueWorker
from humanizer_eval.runner.bundle import MAX_BUNDLE_BYTES
from humanizer_eval.scoring.crown import KingState

log = logging.getLogger(__name__)
OWNER_HOTKEY = "owner-baseline"


@dataclass
class DetectorEnv:
    period: Callable[[], DetectorPeriod]
    store_for: Callable[[str], SubmissionStore]
    runner_for: Callable[[Submission], Runner]
    king_outputs: KingOutputs
    king_state_path: Path
    archive: PrivateArchive
    key: bytes
    workdir: Path  # pod logs, decrypted king bundles (temporary)
    crown_kw: dict[str, Any] = field(default_factory=lambda: {"n_boot": 1000, "alpha": 0.05, "delta_min": 0.005})
    require_review: bool = False  # opt-in (DD-04): the owner reviews a winner's code before the crown counts
    reviews_dir: Path | None = None  # pending crowns (default: <king_state_path's dir>/reviews)
    is_registered: Callable[[str, int | None], bool] | None = None
    hub: Any = None
    secret_key: bytes | None = None
    max_bundle_bytes: int = MAX_BUNDLE_BYTES
    bans_path: Path | None = None  # banned hotkeys (default: <king_state_path's dir>/banned.json)
    code_review: Any = None  # DD-18: a ``CodeReviewer`` (``review_bundle(url, size)``); None: no review


def scrub_workdir(workdir: Path) -> None:
    """After a pod run: the period's texts (``in/``) and the miner's answers and logs (``result/``) go; only
    our own logs stay. The run itself is kept encrypted (``SubmissionStore``)."""
    for sub in ("in", "result"):
        shutil.rmtree(Path(workdir) / sub, ignore_errors=True)


def clean_workdir(workdir: Path) -> None:
    """At the worker's start: what a killed process (deploy restart, SIGKILL, OOM) left in the workdir goes,
    since nothing else would ever remove it: a king re-run's decrypted bundle and the period's texts
    (``king-*``, older ``tmp*`` dirs) and every run's ``in/`` and ``result/``."""
    workdir = Path(workdir)
    if not workdir.is_dir():
        return
    for d in workdir.iterdir():
        if not d.is_dir():
            continue
        if d.name.startswith(("king-", "tmp")):
            shutil.rmtree(d, ignore_errors=True)
        else:
            scrub_workdir(d)


class _KingRunFailed(RuntimeError):
    def __init__(self, reason: str, executors: list[str]):
        super().__init__(reason)
        self.executors = executors


def load_bans(path: Path) -> dict[str, Any]:
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


class DetectorWorker(QueueWorker):
    def __init__(self, queue: SubmissionQueue, service: Any, billing: Any, env: DetectorEnv, **kw: Any):
        super().__init__(queue, service, billing, env, **kw)  # type: ignore[arg-type]
        self.env: DetectorEnv = env  # type: ignore[assignment]
        self._halt_unsaved: str | None = None  # a halt whose HALTED file could not be written

    # --- the king ---------------------------------------------------------------------------------
    def _state(self) -> KingState:
        sp = Path(self.env.king_state_path)
        if sp.exists():
            return KingState.from_json(sp.read_text())
        return KingState.initial(BASELINE_ID, OWNER_HOTKEY, datetime(2026, 12, 17, tzinfo=UTC))

    def _stored_king(self, ctx: DetectorPeriod, want: str) -> KingRunOutputs | None:
        """King ``want``'s stored answers on this period (no pod), or None."""
        ko = self.env.king_outputs.load(ctx.period_id)
        if ko is not None and ko.submission_id == want and ko.h_id == ctx.h_id:
            return ko
        ko = self.env.king_outputs.load_for(ctx.period_id, want)  # a dethroned king's predecessor
        if ko is not None and ko.h_id == ctx.h_id:
            self.env.king_outputs.save(ko)
            return ko
        return None

    def _king(self, ctx: DetectorPeriod) -> KingRunOutputs:  # type: ignore[override]
        """The current king's answers on this period: stored, or (a miner king) its archived bundle run again
        at the owner's cost, one attempt at a time with a backoff."""
        want = self._current_king_id()
        ko = self._stored_king(ctx, want)
        if ko is not None:
            return ko
        if want == BASELINE_ID:
            raise KingUnavailable(f"the baseline's answers on {ctx.period_id} are not stored "
                                  "(scripts/detector_cli.py king-baseline)")  # fmt: skip
        with self._king_locks_guard:
            lock = self._king_locks.setdefault(ctx.period_id, threading.Lock())
        with lock:
            ko = self.env.king_outputs.load(ctx.period_id)
            if ko is not None and ko.submission_id == want and ko.h_id == ctx.h_id:
                return ko
            cur = self._state().current_active(self.env.is_registered)
            if cur is None or not self.env.archive.has(want):
                raise KingUnavailable(f"the bundle of king {want} is not in the private archive")
            ikey = f"king-{ctx.period_id}"
            try:
                run = self._rerun_king(ctx, want, cur.hotkey)
            except Exception as e:
                why = f"{type(e).__name__}: {e}"
                st = self._infra_state(ikey)
                fails = st.get("failures", 0) + 1
                # the retry goes to another executor (the ranking is deterministic: the same host otherwise)
                excl = sorted({*map(str, st.get("exclude") or []), *map(str, getattr(e, "executors", []))})
                self._save_infra_state(ikey, {"failures": fails, "exclude": excl, "last": why[:300]})
                if fails >= 2:
                    self._halt(f"king {want} re-run on {ctx.period_id} failed twice ({why[:200]})")
                else:
                    self._alert(f"detector king {want} re-run on {ctx.period_id} failed: {e}; one more try",
                                dedupe=f"dking-{ctx.period_id}")  # fmt: skip
                raise KingUnavailable(f"king re-run on {ctx.period_id} failed: {e}") from e
            ko = KingRunOutputs(ctx.period_id, ctx.h_id, want, cur.hotkey, run.outputs, run.pod_seconds)
            try:
                self.env.king_outputs.save(ko)
            except Exception as e:  # the run is not repeated while its answers cannot be stored
                self._halt(f"king {want} answers on {ctx.period_id} could not be stored "
                           f"({type(e).__name__}: {e})"[:300])  # fmt: skip
                raise KingUnavailable(f"king answers on {ctx.period_id} could not be stored: {e}") from e
            self._clear_infra_state(ikey)
            return ko

    def _rerun_king(self, ctx: DetectorPeriod, sid: str, hotkey: str) -> RunOutput:
        self.env.workdir.mkdir(parents=True, exist_ok=True)
        self.env.workdir.chmod(0o700)
        # a fixed path, wiped before and after: a process killed mid-run (the decrypted bundle and the period's
        # texts on disk) is cleaned by the next attempt or the next start (clean_workdir)
        td = self.env.workdir / f"king-{ctx.period_id}"
        shutil.rmtree(td, ignore_errors=True)
        td.mkdir(mode=0o700)
        try:
            tar = self.env.archive.open_to(sid, td / "bundle.tar")
            sub = Submission(f"{sid}-king-{ctx.period_id}", hotkey, bundle=tar)
            run = self._runner(sub, f"king-{ctx.period_id}").run(sub, ctx.items, ctx.seed, td / "run")
        finally:
            shutil.rmtree(td, ignore_errors=True)
        if run.status == "infra_error":
            tried = [str(t["executor"]) for t in (run.meta or {}).get("attempts", []) if t.get("executor")]
            raise _KingRunFailed(run.reason or "pod run failed", tried)
        return run  # a king whose code fails now scores what it answers (DD-22), as any detector

    def prepare_next(self, ctx: DetectorPeriod) -> KingRunOutputs | None:  # type: ignore[override]
        try:
            return self._king(ctx)
        except KingUnavailable as e:
            log.warning("%s", e)
            return None

    def conditions_changed(self, ctx: Any) -> dict[str, Any] | None:  # no paid detectors: nothing to drift
        return None

    # --- one submission -----------------------------------------------------------------------------
    def _period_of(self, period_id: str) -> DetectorPeriod:
        get = getattr(self.env.period, "_get", None)
        if not callable(get):
            raise RuntimeError(f"period {period_id} cannot be loaded")
        return get(period_id)

    def _king_on(self, ctx: DetectorPeriod, fallback: KingRunOutputs) -> KingRunOutputs:
        """The king's answers on ``ctx``; the fallback only when it is on that same period (answers from
        another period never decide: _score_and_settle waits instead)."""
        ko = self.env.king_outputs.load(ctx.period_id)
        return ko if ko is not None and ko.h_id == ctx.h_id else fallback

    @staticmethod
    def _same_period(king: KingRunOutputs, ctx: DetectorPeriod) -> bool:
        return king.period_id == ctx.period_id and king.h_id == ctx.h_id

    # --- failures on our side: one retry elsewhere, then park + halt (no timers) -----------------------
    def _state_dir(self) -> Path:
        return Path(self.env.king_state_path).parent

    def _infra_path(self, key: str) -> Path:
        return self._state_dir() / "infra" / f"{key}.json"

    def _infra_state(self, key: str) -> dict[str, Any]:
        try:
            return json.loads(self._infra_path(key).read_text())
        except (FileNotFoundError, ValueError):
            return {}

    def _save_infra_state(self, key: str, st: dict[str, Any]) -> None:
        p = self._infra_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(st))
        tmp.replace(p)

    def _clear_infra_state(self, key: str) -> None:
        with contextlib.suppress(FileNotFoundError):
            self._infra_path(key).unlink()

    def _runner(self, sub: Submission, sid: str) -> Runner:
        """The runner, with the executors that failed this submission before left out of its ranking."""
        runner = self.env.runner_for(sub)
        excl = set(self._infra_state(sid).get("exclude") or [])
        rank = getattr(runner, "rank", None)
        if excl and callable(rank):
            runner = copy.copy(runner)
            def ranked(ex, _r=rank):  # left out while another executor is there
                full = _r(ex)
                return [e for e in full if str(e.get("id")) not in excl] or full

            runner.rank = ranked  # type: ignore[attr-defined]
        return runner

    def halted(self) -> dict[str, Any] | None:
        p = self._state_dir() / "HALTED"
        if not p.exists():
            if self._halt_unsaved is not None:
                return {"reason": f"{self._halt_unsaved} (HALTED could not be written: restart after the fix)"}
            return None
        try:
            return json.loads(p.read_text())
        except ValueError:
            return {"reason": "HALTED"}

    def _halt(self, reason: str) -> None:
        p = self._state_dir() / "HALTED"
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"reason": reason, "at": self._now()}))
        except OSError:  # a full disk: this process stays halted
            self._halt_unsaved = reason
        self._alert(f"detector queue HALTED: {reason}. Look, then: scripts/detector_crown.py resume",
                    dedupe="dhalt")  # fmt: skip

    def _infra_failure(self, row: Row, store: SubmissionStore, why: str, executors: list[str]) -> dict[str, Any]:
        """Our side failed this run (never charged): once more at once on another executor; a second failure
        parks the submission (hold kept) and halts the queue for the owner."""
        st = self._infra_state(row.id)
        fails = int(st.get("failures", 0)) + 1
        excl = sorted({*map(str, st.get("exclude") or []), *map(str, executors)})
        self._save_infra_state(row.id, {"failures": fails, "exclude": excl, "last": why[:300]})
        if fails < 2:
            self.queue.update(row.id, state="queued", retry_at=None)
            self.queue.note(row.id, paused=f"our side: {why}; run again at once on another executor")
            self._alert(f"detector evaluation {row.id}: {why}; run again on another executor",
                        dedupe=f"dinfra-{row.id}")  # fmt: skip
            return {"submission_id": row.id, "state": "queued"}
        out = self._park_open(row, store, f"our side failed twice ({why})")
        rec = store.load_record(row.id) or {}
        store.save_record(row.id, {**rec, "paused_infra": why[:300], "paused_infra_at": self._now()})
        self._halt(f"{row.id} failed twice on our side ({why[:200]})")
        return out

    def serve(self, stop: threading.Event, idle_s: float = 15.0) -> None:
        clean_workdir(self.env.workdir)  # leftovers of a killed process (plaintext bundle, period texts)
        strays = getattr(self.env.archive, "remove_plaintext", None)
        if callable(strays):
            strays()  # a kill mid-archive leaves the downloaded plaintext next to its encrypted copy
        super().serve(stop, idle_s)

    def run_once(self) -> dict[str, Any] | None:
        h = self.halted()
        if h is not None:  # no new evaluation until the owner resumes (no pod rented, nothing retried)
            self._alert(f"detector queue HALTED: {h.get('reason')}. Look, then: scripts/detector_crown.py resume",
                        dedupe="dhalt")  # fmt: skip
            return None
        return super().run_once()

    def resume(self) -> dict[str, Any]:
        """After the owner's look: the queue runs again, the parked submissions with it (each with a fresh
        retry budget); the king re-run counters are reset."""
        resumed = []
        d = self._state_dir() / "infra"
        for p in sorted(d.glob("*.json")) if d.exists() else []:
            key = p.stem
            if key.startswith("king-"):
                p.unlink()
                continue
            row = self.queue.get(key)
            if row is not None and row.state == "paused":
                p.unlink()
                self.queue.update(key, state="queued", retry_at=None, attempts=0, pauses=0)
                self.queue.note(key, paused="resumed by the owner")
                resumed.append(key)
            elif row is not None and row.state == "queued":  # queued again by hand (scripts/parked.py resume)
                p.unlink()
        with contextlib.suppress(FileNotFoundError):
            (self._state_dir() / "HALTED").unlink()
        return {"resumed": resumed}

    def _current_period_id(self) -> str | None:
        cur = getattr(self.env.period, "_current", None)  # CurrentDetectorPeriod: the CURRENT file (or a pin)
        if not callable(cur):
            return None
        try:
            return cur() or None
        except OSError:
            return None

    def _run_claimed(self, row: Row, ctx: DetectorPeriod, king: KingRunOutputs) -> dict[str, Any] | None:  # type: ignore[override]
        if self._current_period_id() not in (None, ctx.period_id):
            # the period switched while this step waited (e.g. a king re-run): never run on a closed period
            self.queue.update(row.id, state="queued", attempts=max(0, row.attempts - 1))
            return None
        h = self.billing.accounts.hold(row.id) if self.billing is not None else None
        if row.period_id and row.period_id != ctx.period_id and self.env.store_for(row.period_id).load_run(row.id):
            ctx = self._period_of(row.period_id)  # ran on its own period before a switch: finished there
            king = self._king_on(ctx, king)
        store = self.env.store_for(ctx.period_id)
        if row.period_id != ctx.period_id:
            if row.period_id:
                self._carry_code_review(row.id, self.env.store_for(row.period_id), store)
            self.queue.update(row.id, period_id=ctx.period_id)
        settled = h is not None and h.status == "settled"
        if row.attempts > self.max_attempts + row.pauses and not settled:
            return self._park(row, store, "our evaluation kept failing")
        if settled:  # charged before a restart: its result stands; only a crown may be left to finish
            rec = store.load_record(row.id) or {}
            if rec.get("crown_pending"):
                with self._crown_lock:  # decided again against the king of now (_finish_crown_step)
                    return self._finish_crown_step(row, ctx, store, rec)
            self._close(row, "done", note="recovered after settlement")
            return {"submission_id": row.id, "state": "done"}
        if h is None or h.status != "open":
            self._give_up(row, store, "payment not found; nothing was charged")
            return {"submission_id": row.id, "state": "failed"}
        fresh = store.load_run(row.id) is None
        if fresh and not row.owner_job and row.hotkey in self._bans():
            self._give_up(row, store, "this hotkey is banned from the detector competition; nothing was charged")
            return {"submission_id": row.id, "state": "failed"}
        if fresh and row.hf_repo and not row.owner_job and self.env.hub is not None:
            waiting = self._read_bundle(row, store)
            if waiting is not None:
                return waiting
            row = self.queue.get(row.id) or row
        author = self._author(row) if fresh else None
        if author == "wait":
            self.queue.update(row.id, state="paused", retry_at=self._now() + self.retry_s,
                              attempts=max(0, row.attempts - 1))  # fmt: skip
            return {"submission_id": row.id, "state": "paused"}
        if author is not None:
            self._give_up(row, store, f"this exact bundle was committed on chain earlier by another hotkey "
                          f"({author}); it counts once; nothing was charged")  # fmt: skip
            return {"submission_id": row.id, "state": "failed"}
        reg = self.env.is_registered
        if fresh and reg is not None and not row.owner_job and row.reg_block is not None \
                and not reg(row.hotkey, row.reg_block):  # fmt: skip
            self._give_up(row, store, "the hotkey lost its registration before the evaluation; nothing was charged")
            return {"submission_id": row.id, "state": "failed"}
        if fresh and not row.owner_job and self.env.code_review is not None:
            waiting = self._code_review_step(row, store)
            if waiting is not None:
                return waiting
        run = store.load_run(row.id)
        if run is None:
            # when the evaluation saw the texts: the reveal checks the manifest was on chain before (DD-17)
            store.set_stage(row.id, row.hotkey, "running", started_at=self._now())
            try:
                sub = Submission(row.id, row.hotkey, bundle_url=self._pod_url(row), bundle_sha256=row.bundle_sha256,
                                 bundle_bytes=row.bundle_bytes, name=row.name or "", reg_block=row.reg_block)  # fmt: skip
                self.env.workdir.mkdir(parents=True, exist_ok=True)
                self.env.workdir.chmod(0o700)
                try:
                    run = self._runner(sub, row.id).run(sub, ctx.items, ctx.seed, self.env.workdir / row.id)
                finally:
                    scrub_workdir(self.env.workdir / row.id)
            except EvaluationPaused as e:
                return self._infra_failure(row, store, str(e), [])
            except Exception as e:
                log.exception("detector run of %s crashed", row.id)
                return self._infra_failure(row, store, f"our evaluation crashed ({type(e).__name__})", [])
            if run.status == "infra_error":  # our side (no pod, a pod that died): not charged
                tried = [t.get("executor") for t in (run.meta or {}).get("attempts", []) if t.get("executor")]
                return self._infra_failure(row, store, run.reason or "pod run failed", tried)
            store.save_run(row.id, run)
            self._clear_infra_state(row.id)
        return self._score_and_settle(row, ctx, king, store, run)

    def _score_and_settle(self, row: Row, ctx: DetectorPeriod, king: KingRunOutputs, store: SubmissionStore,
                          run: RunOutput) -> dict[str, Any]:  # fmt: skip
        result = score_outputs(ctx.items, ctx.gold, run.outputs)  # a miner error scores what it answered
        with self._crown_lock:
            try:  # dethroned while this one ran: the king of now
                cur = self._king(ctx)
                if cur.submission_id != king.submission_id or not self._same_period(king, ctx):
                    king = cur
            except KingUnavailable as e:
                # never decided against a stale king, nor against answers on another period:
                # the run stays stored, the hold open (nothing charged), tried again with the backoff
                if self._current_king_id() != king.submission_id or not self._same_period(king, ctx):
                    return self._crown_wait(row, store, f"the current king's answers: {e}")
            if not self._same_period(king, ctx):
                return self._crown_wait(row, store, f"the king's answers on {ctx.period_id} are not available")
            verdict = self._verdict(ctx, king, run.outputs)
            crowned = verdict.crowned and run.status == "ok"
            # published at 3 decimals while the period is open (an exact S is a label oracle); the crown is
            # decided on the exact verdict, kept in the private record (detector_eval/disclosure.py)
            public = public_verdict(verdict)
            started = (store.status(row.id) or {}).get("started_at")
            review = (store.load_record(row.id) or {}).get("code_review")
            record = {**({"code_review": review} if review else {}), "started_at": started, "result": result, "crown": {**verdict.to_dict(), "king": king.submission_id,
                                                  "decided_at": self._now()},
                      "run": {"status": run.status, "pod_seconds": run.pod_seconds, "reason": run.reason},
                      "crown_pending": crowned}  # fmt: skip
            # the quote's card before anything is published: a card that cannot be found leaves no score out
            card = self.billing.card_for(row.id) if hasattr(self.billing, "card_for") else self.billing.card
            store.save_record(row.id, record)
            store.set_stage(row.id, row.hotkey, "archiving" if crowned else "done", **public)
            st = make_statement(card, detector_words={}, judge_tokens=self._review_tokens(card, review),
                                # the pod at most its own part of the hold: the review's part pays the review
                                pod_hours=min(run.pod_seconds / 3600.0, float(card.raw["lium"]["quote_hours"])),
                                meta={"submission_id": row.id, "period_id": ctx.period_id})  # fmt: skip
            settlement = self.billing.finish(row.id, st)
            store.save_statement(row.id, {**st.to_dict(), "settlement": settlement})
            store.set_stage(row.id, row.hotkey, "archiving" if crowned else "done", **public,
                            charged_cents=settlement["charged_cents"])  # fmt: skip
            if not crowned:
                self._close(row, "done")
                return {"submission_id": row.id, "state": "done", "crowned": False}
            return self._finish_crown_step(row, ctx, store, record, run.outputs)

    def _verdict(self, ctx: DetectorPeriod, king: KingRunOutputs, outputs: dict[str, str]):
        ids = [it["id"] for it in ctx.items]
        labels = {i: ctx.gold[i]["labels"] for i in ids}
        return crown_test(word_table(ids, labels, king.outputs), word_table(ids, labels, outputs),
                          seed=ctx.seed, **self.env.crown_kw)  # fmt: skip

    # --- the code review before the run (DD-18) -------------------------------------------------------
    def _code_reviews(self) -> Path:
        return self._state_dir() / "code_reviews"

    @staticmethod
    def _review_tokens(card: Any, review: dict[str, Any] | None) -> dict[str, tuple[int, int]]:
        """The review's tokens for the statement, when the quote's card prices them (an older quote: free)."""
        if not review or not review.get("result") or not card_review_line(card, review["result"]["model"]):
            return {}
        r = review["result"]
        return {r["model"]: (int(r.get("tokens_in", 0)), int(r.get("tokens_out", 0)))}

    @staticmethod
    def _carry_code_review(sid: str, old: SubmissionStore, new: SubmissionStore) -> None:
        """A row moved to the current period before its run keeps its code review and the owner's decision
        on it (reviewed and paid once); the old period keeps no record of it."""
        rec = old.load_record(sid) or {}
        review = rec.get("code_review")
        if review is None:
            return
        cur = new.load_record(sid) or {}
        if cur.get("code_review") is None:
            new.save_record(sid, {**cur, "code_review": review})
        with contextlib.suppress(FileNotFoundError):
            (old.root / sid / "record.enc").unlink()

    def _settle_review_only(self, row: Row, store: SubmissionStore, reason: str) -> int | None:
        """A submission closed before its run after its code review was made: the review is charged (the
        card prices it whatever comes next). None when there is no review to charge (the hold stays as is)."""
        h = self.billing.accounts.hold(row.id) if self.billing is not None else None
        if h is None or h.status != "open":
            return None
        card = self.billing.card_for(row.id) if hasattr(self.billing, "card_for") else self.billing.card
        review = (store.load_record(row.id) or {}).get("code_review")
        tokens = self._review_tokens(card, review)
        if not tokens:
            return None
        st = make_statement(card, detector_words={}, judge_tokens=tokens, pod_hours=0.0,
                            meta={"submission_id": row.id, "code_review": "closed before the run",
                                  "reason": reason[:300]})  # fmt: skip
        settlement = self.billing.finish(row.id, st)
        store.save_statement(row.id, {**st.to_dict(), "settlement": settlement})
        return int(settlement["charged_cents"])

    def _refuse(self, row: Row, store: SubmissionStore, reason: str) -> dict[str, Any]:
        charged = self._settle_review_only(row, store, reason)
        if charged is None:
            return super()._refuse(row, store, reason)
        store.set_stage(row.id, row.hotkey, "failed", charged_cents=charged,
                        reason=f"{reason}; only the code review was charged")  # fmt: skip
        self._close(row, "done", note=reason)
        return {"submission_id": row.id, "state": "failed"}

    def _give_up(self, row: Row, store: SubmissionStore, reason: str) -> None:
        charged = self._settle_review_only(row, store, reason)
        if charged is None:
            super()._give_up(row, store, reason)
            return
        reason = reason.replace("nothing was charged", "only the code review was charged")
        store.set_stage(row.id, row.hotkey, "failed", charged_cents=charged, reason=reason)
        self._close(row, "failed")
        self._alert(f"evaluation {row.id} failed: {reason}", dedupe=f"failed-{row.id}")

    def _code_review_step(self, row: Row, store: SubmissionStore) -> dict[str, Any] | None:
        """None: the run may go on. Otherwise the submission waits (the owner, or our side) or is closed."""
        rec = store.load_record(row.id) or {}
        review = rec.get("code_review")
        if review is None:
            store.set_stage(row.id, row.hotkey, "code_review")
            try:
                res = self.env.code_review.review_bundle(self._pod_url(row), int(row.bundle_bytes or 0))
            except ReviewUnavailable as e:
                return self._review_unavailable(row, store, str(e))
            except Exception as e:
                log.exception("code review of %s crashed", row.id)
                return self._review_unavailable(row, store, f"the review crashed ({type(e).__name__})")
            review = {"result": res.to_dict(), "at": self._now(), "decision": None}
            store.save_record(row.id, {**rec, "code_review": review})
            log.info("code review of %s: %s", row.id, res.verdict)
        res = ReviewResult.from_dict(review["result"])
        decision = review.get("decision")
        if decision == "ok" or (decision is None and res.verdict == "clean"):
            return None
        if decision == "reject" or (decision is None and res.verdict == "violation"):
            return self._review_reject(row, store, res, review.get("comment") or "", by_owner=decision == "reject")
        return self._review_wait(row, store, res)

    def _review_unavailable(self, row: Row, store: SubmissionStore, why: str) -> dict[str, Any]:
        """Our side: paused with a backoff (nothing charged), parked for the owner past ``max_pauses``."""
        pauses = row.pauses + 1
        if pauses > self.max_pauses:
            return self._park(row, store, f"the code review stayed unavailable ({why})")
        wait = min(self.pause_max_s, self.pause_base_s * 2 ** (pauses - 1))
        self.queue.update(row.id, state="paused", pauses=pauses, retry_at=self._now() + wait)
        self.queue.note(row.id, paused=f"code review: {why}")
        store.set_stage(row.id, row.hotkey, "paused", reason="the code review is delayed on our side; it runs "
                        "again by itself")  # fmt: skip
        return {"submission_id": row.id, "state": "paused"}

    def _review_wait(self, row: Row, store: SubmissionStore, res: ReviewResult) -> dict[str, Any]:
        """A gray zone: the owner decides; the submission keeps its hold and its place, without a time limit."""
        from humanizer_eval.period.crypto import write_private

        d = self._code_reviews()
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{row.id}.json"
        first = not p.exists()
        write_private(p, json.dumps({"submission_id": row.id, "hotkey": row.hotkey, "name": row.name or "",
                                     "repo": row.hf_repo, "commit": row.hf_revision, **res.to_dict()}, indent=1))
        self.queue.update(row.id, state="paused", retry_at=self._now() + 86400.0, attempts=0)
        self.queue.note(row.id, paused="code review: waiting for the owner's decision")
        store.set_stage(row.id, row.hotkey, "code_review",
                        reason="the automatic code review asked for a person to look at the code; the "
                               "evaluation goes on after the decision, which you will read here")  # fmt: skip
        if first:  # the summary and the quotes stay in the 0600 file (the bundle's code is never in an alert)
            self._alert(f"detector code review of {row.id} ({row.hotkey}): gray zone, {len(res.findings)} "
                        f"finding(s); read {p}. Decide: scripts/detector_crown.py "
                        f"code-ok {row.id} | code-reject {row.id} --reason \"...\"", dedupe=f"dcode-{row.id}")  # fmt: skip
        return {"submission_id": row.id, "state": "paused"}

    def _review_reject(self, row: Row, store: SubmissionStore, res: ReviewResult, comment: str, *,
                       by_owner: bool) -> dict[str, Any]:  # fmt: skip
        """Closed before the run: the miner pays the review only and reads the verdict in its own status."""
        card = self.billing.card_for(row.id) if hasattr(self.billing, "card_for") else self.billing.card
        review = (store.load_record(row.id) or {}).get("code_review")
        st = make_statement(card, detector_words={}, judge_tokens=self._review_tokens(card, review), pod_hours=0.0,
                            meta={"submission_id": row.id, "code_review": "rejected"})  # fmt: skip
        settlement = self.billing.finish(row.id, st)
        store.save_statement(row.id, {**st.to_dict(), "settlement": settlement})
        verdict = res.for_miner()
        if comment:
            verdict = f"{verdict}\nFrom the subnet owner: {comment}".strip()
        why = "the subnet owner decided after the code review" if by_owner else "the automatic code review"
        store.set_stage(row.id, row.hotkey, "failed", charged_cents=settlement["charged_cents"],
                        reason=f"refused before the run by {why}: the code breaks the detector rules "
                               f"(docs/detector-miners.md, Rules). Only the review was charged.\n{verdict}")  # fmt: skip
        self._close(row, "done", note="refused by the code review" + (" (owner)" if by_owner else ""))
        with contextlib.suppress(FileNotFoundError):
            p = self._code_reviews() / f"{row.id}.json"
            p.rename(p.with_suffix(".rejected"))
        if not by_owner:
            self._alert(f"detector code review refused {row.id} ({row.hotkey}): {len(res.findings)} verified "
                        f"finding(s); the verdict is in its private record", dedupe=f"dcode-{row.id}")  # fmt: skip
        return {"submission_id": row.id, "state": "failed", "code_review": "violation"}

    def code_review_decide(self, sid: str, ok: bool, comment: str = "") -> dict[str, Any]:
        """The owner's decision on a gray zone (or on any review): the server's worker acts on it at once,
        the run (``ok``) or the refusal with ``comment`` shown to the miner."""
        row = self.queue.get(sid)
        if row is None or row.state != "paused":
            raise RuntimeError(f"{sid} is not waiting (state {row.state if row else None})")
        store = self.env.store_for(row.period_id)
        rec = store.load_record(sid) or {}
        review = rec.get("code_review")
        if review is None:
            raise RuntimeError(f"{sid} has no code review")
        h = self.billing.accounts.hold(sid) if self.billing is not None else None
        if store.load_run(sid) is not None or (h is not None and h.status == "settled"):
            raise RuntimeError(f"{sid} has already run; the code review decision no longer applies "
                               f"(use reject / ban for a crown)")  # fmt: skip
        review = {**review, "decision": "ok" if ok else "reject", "comment": comment, "decided_at": self._now()}
        store.save_record(sid, {**rec, "code_review": review})
        self.queue.update(sid, state="queued", retry_at=None, attempts=0, pauses=0)
        self.queue.note(sid, paused=f"code review decided by the owner: {'ok' if ok else 'refused'}")
        if ok:
            with contextlib.suppress(FileNotFoundError):
                p = self._code_reviews() / f"{sid}.json"
                p.rename(p.with_suffix(".approved"))
        return {"submission_id": sid, "decision": review["decision"]}

    # --- a winner: private archive, the owner's review, the crown ------------------------------------
    def _reviews(self) -> Path:
        return self.env.reviews_dir or Path(self.env.king_state_path).parent / "reviews"

    def _finish_crown_step(self, row: Row, ctx: DetectorPeriod, store: SubmissionStore, rec: dict[str, Any],
                           outputs: dict[str, str] | None = None) -> dict[str, Any]:  # fmt: skip
        """Charged and won: the bundle goes to the private archive (retried with backoff on failure), then
        the crown waits for the owner's review or is applied."""
        if not self.env.archive.has(row.id):
            try:
                self.env.archive.store(row.id, self._pod_url(row), row.bundle_sha256 or "",
                                       self.env.max_bundle_bytes)  # fmt: skip
            except Exception as e:
                return self._crown_wait(row, store, f"archiving the bundle: {type(e).__name__}")
        if outputs is None:
            run = store.load_run(row.id)
            outputs = run.outputs if run is not None else {}
        pending = {"submission_id": row.id, "hotkey": row.hotkey, "period_id": ctx.period_id,
                   "h_id": ctx.h_id, "reg_block": row.reg_block, "delta": rec["crown"]["delta"],
                   "king": rec["crown"]["king"], "decided_at": rec["crown"]["decided_at"]}  # fmt: skip
        if row.hotkey in self._bans():  # banned while it ran or waited: no crown (the run stays charged)
            self._no_crown(row.id, row.hotkey, store, "the hotkey is banned from the detector competition")
            self._close(row, "done", note="no crown: the hotkey is banned")
            return {"submission_id": row.id, "state": "done", "crowned": False}
        applied = any(e.submission_id == row.id for e in self._state().history)  # a kill after the crown
        if not self.env.require_review and not applied and self._current_king_id() != pending["king"]:
            # a crown that waited (its archive failed) while another was crowned: decided again against the
            # king of now on the stored answers (no pod for the challenger), as approve() does; on the run's
            # own period (ctx), as _score_and_settle decides a run finished after a period switch
            try:
                king = self._king(ctx)
            except KingUnavailable as e:
                return self._crown_wait(row, store, f"the current king's answers: {e}")
            v = self._verdict(ctx, king, outputs)
            if not v.crowned:
                self._no_crown(row.id, row.hotkey, store, f"no longer beats the current king {king.submission_id}")
                self._close(row, "done", note="no crown: a newer king was crowned meanwhile and still wins")
                return {"submission_id": row.id, "state": "done", "crowned": False}
            pending["delta"], pending["king"] = v.delta, king.submission_id
            store.save_record(row.id, {**rec, "crown_redecided": {**v.to_dict(), "king": king.submission_id,
                                                                   "decided_at": self._now()}})  # fmt: skip
        if self.env.require_review:
            from humanizer_eval.period.crypto import write_private

            d = self._reviews()
            d.mkdir(parents=True, exist_ok=True)
            write_private(d / f"{row.id}.json", json.dumps(pending, indent=1))
            store.set_stage(row.id, row.hotkey, "review", **{k: v for k, v in (store.status(row.id) or {}).items()
                            if k not in ("submission_id", "hotkey", "stage", "updated_at")})  # fmt: skip
            self._alert(f"detector crown of {row.id} ({row.hotkey}) waits for your code review: "
                        f"scripts/detector_crown.py approve|reject {row.id}", dedupe=f"review-{row.id}")  # fmt: skip
            self._close(row, "done", note="crown waits for the owner's review")
            return {"submission_id": row.id, "state": "done", "crowned": None}
        if not self._apply_crown(pending, store, outputs):
            self._close(row, "done", note="no crown: the hotkey is banned")
            return {"submission_id": row.id, "state": "done", "crowned": False}
        self._close(row, "done")
        return {"submission_id": row.id, "state": "done", "crowned": True}

    def _state_lock(self) -> Any:
        """Held across processes (``detector_crown.py ban`` runs in its own) around every read-modify-write of
        ``king_state.json`` and ``banned.json``: a ban and a crown never overwrite each other."""
        from humanizer_eval.runner.lium import _RegistryLock

        p = self._state_dir() / "crown.lock"
        p.parent.mkdir(parents=True, exist_ok=True)
        return _RegistryLock(p)

    def _apply_crown(self, pending: dict[str, Any], store: SubmissionStore, outputs: dict[str, str]) -> bool:
        with self._state_lock():
            # banned since the last check (another process; a king re-run in between can take an hour)
            if pending["hotkey"] in self._bans():
                self._no_crown(pending["submission_id"], pending["hotkey"], store,
                               "the hotkey is banned from the detector competition")  # fmt: skip
                return False
            st = self._state()
            if not any(e.submission_id == pending["submission_id"] for e in st.history):
                st.apply_crown(pending["submission_id"], pending["hotkey"],
                               datetime.fromtimestamp(self._now(), UTC), float(pending["delta"]),
                               registered_at=pending.get("reg_block"))  # fmt: skip
                p = Path(self.env.king_state_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(".tmp")
                tmp.write_text(st.to_json())
                tmp.replace(p)
        self.env.king_outputs.save(KingRunOutputs(pending["period_id"], pending["h_id"], pending["submission_id"],
                                                  pending["hotkey"], outputs))  # fmt: skip
        rec = store.load_record(pending["submission_id"]) or {}
        store.save_record(pending["submission_id"], {**rec, "crown_pending": False, "crowned_at": self._now()})
        cur = store.status(pending["submission_id"]) or {}
        skip = ("submission_id", "hotkey", "stage", "updated_at", "crowned")
        store.set_stage(pending["submission_id"], pending["hotkey"], "done",
                        **{k: v for k, v in cur.items() if k not in skip}, crowned=True)  # fmt: skip
        self._alert(f"new detector king: {pending['submission_id']} ({pending['hotkey']}), "
                    f"dS {float(pending['delta']):+.4f}", dedupe=f"dcrown-{pending['submission_id']}")  # fmt: skip
        return True

    def _no_crown(self, sid: str, hotkey: str, store: SubmissionStore, why: str) -> None:
        rec = store.load_record(sid) or {}
        store.save_record(sid, {**rec, "crown_pending": False, "no_crown": why, "no_crown_at": self._now()})
        cur = store.status(sid) or {}
        skip = ("submission_id", "hotkey", "stage", "updated_at", "crowned", "note")
        store.set_stage(sid, hotkey, "done", **{k: v for k, v in cur.items() if k not in skip},
                        crowned=False, note=f"no crown: {why}")  # fmt: skip

    def approve(self, sid: str) -> dict[str, Any]:
        """The owner reviewed the code (DD-04): the crown counts, unless a newer king was crowned since and the
        winner no longer beats it (then it is decided again on the stored answers, no pod)."""
        p = self._reviews() / f"{sid}.json"
        pending = json.loads(p.read_text())
        store = self.env.store_for(pending["period_id"])
        run = store.load_run(sid)
        if run is None:
            raise RuntimeError(f"no stored run of {sid}")
        with self._crown_lock:
            if pending["hotkey"] in self._bans():
                self._no_crown(sid, pending["hotkey"], store, "the hotkey is banned from the detector competition")
                p.rename(p.with_suffix(".banned"))
                return {"submission_id": sid, "crowned": False, "why": "the hotkey is banned"}
            if self._current_king_id() != pending["king"]:
                ctx = self.env.period()
                if ctx.period_id != pending["period_id"]:  # decided on the run's own period
                    ctx = self._period_of(pending["period_id"])
                # stored answers only: the review tool runs no pod, and a failed re-run here would count
                # against the server's king re-run budget (and halt its queue)
                king = self._stored_king(ctx, self._current_king_id())
                if king is None:
                    raise RuntimeError("the current king's answers on this period are not stored yet: the "
                                       "server makes them with the next evaluation; approve again after it")  # fmt: skip
                v = self._verdict(ctx, king, run.outputs)
                if not v.crowned:
                    p.rename(p.with_suffix(".superseded"))
                    return {"submission_id": sid, "crowned": False, "why": "no longer beats the current king"}
                pending["delta"] = v.delta
            if not self._apply_crown(pending, store, run.outputs):
                p.rename(p.with_suffix(".banned"))
                return {"submission_id": sid, "crowned": False, "why": "the hotkey is banned"}
        p.rename(p.with_suffix(".approved"))
        return {"submission_id": sid, "crowned": True}

    def reject(self, sid: str, reason: str) -> dict[str, Any]:
        """The code abuses the sandbox or breaks the rules: no crown (the run was charged as any run)."""
        p = self._reviews() / f"{sid}.json"
        pending = json.loads(p.read_text())
        store = self.env.store_for(pending["period_id"])
        rec = store.load_record(sid) or {}
        store.save_record(sid, {**rec, "crown_pending": False, "rejected": reason, "rejected_at": time.time()})
        cur = store.status(sid) or {}
        skip = ("submission_id", "hotkey", "stage", "updated_at", "crowned", "note")
        store.set_stage(sid, pending["hotkey"], "done", **{k: v for k, v in cur.items() if k not in skip},
                        crowned=False, note="the crown was refused after the owner's code review")  # fmt: skip
        p.rename(p.with_suffix(".rejected"))
        return {"submission_id": sid, "crowned": False}

    # --- bans (DD-04: presumption of innocence, the owner bans an abuser) ---------------------------
    def _bans_path(self) -> Path:
        return self.env.bans_path or Path(self.env.king_state_path).parent / "banned.json"

    def _bans(self) -> dict[str, Any]:
        return load_bans(self._bans_path())

    def ban(self, hotkey: str, reason: str) -> dict[str, Any]:
        """Ban ``hotkey``: its crowns are struck from the king history (the others close ranks; if it was the
        current king the crown returns to the previous one, whose stored answers on the period are reused),
        and its submissions are refused from now on. The leaderboard is rebuilt from the king history."""
        from humanizer_eval.period.crypto import write_private

        if not hotkey or hotkey == OWNER_HOTKEY:
            raise ValueError("give a miner hotkey")
        with self._crown_lock, self._state_lock():
            bans = self._bans()
            bans[hotkey] = {"reason": reason, "at": self._now()}
            p = self._bans_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            write_private(p, json.dumps(bans, indent=1))
            st = self._state()
            struck = [e.submission_id for e in st.history if e.hotkey == hotkey and not e.is_baseline]
            if struck:
                kept = KingState([e for e in st.history if not (e.hotkey == hotkey and not e.is_baseline)])
                sp = Path(self.env.king_state_path)
                tmp = sp.with_suffix(".tmp")
                tmp.write_text(kept.to_json())
                tmp.replace(sp)
        self._alert(f"detector: hotkey {hotkey} banned ({reason}); crowns struck: {struck or 'none'}; "
                    f"king now {self._current_king_id()}", dedupe=f"ban-{hotkey}")  # fmt: skip
        return {"hotkey": hotkey, "struck": struck, "king": self._current_king_id()}

    def unban(self, hotkey: str) -> dict[str, Any]:
        """Lift a ban for new submissions (struck crowns are not restored)."""
        from humanizer_eval.period.crypto import write_private

        with self._state_lock():
            bans = self._bans()
            was = bans.pop(hotkey, None)
            write_private(self._bans_path(), json.dumps(bans, indent=1))
        return {"hotkey": hotkey, "was_banned": was is not None}

