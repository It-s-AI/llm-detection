"""The queue worker of the detector competition (detector-spec DD-01, DD-03, DD-04, DD-20..DD-40).

It is the humanizer's ``QueueWorker`` with another evaluation in the middle: the queue, the holds, the
bundle checks at the pinned commit (``_read_bundle``), copies and lost registrations, pauses with backoff,
parking for the owner and the restart recovery are inherited unchanged. One submission:

1. the hold is open (``IntakeService`` opened it when the miner paid);
2. the pod run: ``runner_for(sub).run(sub, period.items, ...)`` with the detector harness (``harness_detector``),
   saved (a restart never pays the pod twice);
3. the score: the validator's reward over every word (``score_outputs``), per tier / mode / model (private);
4. the crown: the paired bootstrap against the king's stored answers on the same texts (``crown_test``),
   under the crown lock, against the king of that moment;
5. the charge: the pod hours on the detector price card (``billing.finish``), the rest of the hold returned;
6. a winner's bundle is copied to the **private** archive (encrypted; never published, DD-03) and the crown
   is applied at once (DD-04, owner 2026-12-17: presumption of innocence; the owner checks kings now and
   then and bans an abuser with ``scripts/detector_crown.py ban <hotkey>``). With ``require_review``
   (opt-in) the crown waits for the owner's review instead (``approve|reject <id>``).

A banned hotkey (``<state>/banned.json``) loses its crowns (the kings after and before it close ranks, the
leaderboard follows within a minute) and its submissions are refused (intake) or given up unpaid (queue).

The king's answers on a period (``KingOutputs``) are made once per period: the owner's baseline by the
owner (``scripts/detector_cli.py king-baseline``), a miner king by re-running its archived bundle at the
owner's cost.
"""

from __future__ import annotations

import contextlib
import json
import logging
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from detector_eval.context import DetectorPeriod
from detector_eval.crown import crown_test
from detector_eval.evaluate import score_outputs
from detector_eval.kings import KingOutputs, KingRunOutputs, PrivateArchive
from detector_eval.metric import word_table
from humanizer_eval.billing.prices import statement as make_statement
from humanizer_eval.evaluation.pipeline import EvaluationPaused, SubmissionStore
from humanizer_eval.evaluation.runners import Runner, RunOutput, Submission
from humanizer_eval.intake.queue import Row, SubmissionQueue
from humanizer_eval.intake.worker import BASELINE_ID, KING_RETRY_MAX_S, KingUnavailable, QueueWorker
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


def load_bans(path: Path) -> dict[str, Any]:
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


class DetectorWorker(QueueWorker):
    def __init__(self, queue: SubmissionQueue, service: Any, billing: Any, env: DetectorEnv, **kw: Any):
        super().__init__(queue, service, billing, env, **kw)  # type: ignore[arg-type]
        self.env: DetectorEnv = env  # type: ignore[assignment]

    # --- the king ---------------------------------------------------------------------------------
    def _state(self) -> KingState:
        sp = Path(self.env.king_state_path)
        if sp.exists():
            return KingState.from_json(sp.read_text())
        return KingState.initial(BASELINE_ID, OWNER_HOTKEY, datetime(2026, 12, 17, tzinfo=UTC))

    def _king(self, ctx: DetectorPeriod) -> KingRunOutputs:  # type: ignore[override]
        """The current king's answers on this period: stored, or (a miner king) its archived bundle run again
        at the owner's cost, one attempt at a time with a backoff."""
        want = self._current_king_id()
        ko = self.env.king_outputs.load(ctx.period_id)
        if ko is not None and ko.submission_id == want and ko.h_id == ctx.h_id:
            return ko
        ko = self.env.king_outputs.load_for(ctx.period_id, want)  # a dethroned king's predecessor
        if ko is not None and ko.h_id == ctx.h_id:
            self.env.king_outputs.save(ko)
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
            at, wait, why = self._king_wait.get(ctx.period_id, (0.0, 0.0, ""))
            if self._now() < at:
                raise KingUnavailable(f"king re-run on {ctx.period_id} failed ({why}); next try later")
            cur = self._state().current_active(self.env.is_registered)
            if cur is None or not self.env.archive.has(want):
                raise KingUnavailable(f"the bundle of king {want} is not in the private archive")
            try:
                run = self._rerun_king(ctx, want, cur.hotkey)
            except Exception as e:
                wait = min(KING_RETRY_MAX_S, max(self.retry_s, 2 * wait))
                self._king_wait[ctx.period_id] = (self._now() + wait, wait, f"{type(e).__name__}: {e}")
                self._alert(f"detector king {want} re-run on {ctx.period_id} failed: {e}",
                            dedupe=f"dking-{ctx.period_id}")  # fmt: skip
                raise KingUnavailable(f"king re-run on {ctx.period_id} failed: {e}") from e
            self._king_wait.pop(ctx.period_id, None)
            ko = KingRunOutputs(ctx.period_id, ctx.h_id, want, cur.hotkey, run.outputs, run.pod_seconds)
            self.env.king_outputs.save(ko)
            return ko

    def _rerun_king(self, ctx: DetectorPeriod, sid: str, hotkey: str) -> RunOutput:
        self.env.workdir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.env.workdir) as td:
            tar = self.env.archive.open_to(sid, Path(td) / "bundle.tar")
            sub = Submission(f"{sid}-king-{ctx.period_id}", hotkey, bundle=tar)
            run = self.env.runner_for(sub).run(sub, ctx.items, ctx.seed, Path(td) / "run")
        if run.status == "infra_error":
            raise RuntimeError(run.reason or "pod run failed")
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
        ko = self.env.king_outputs.load(ctx.period_id)
        return ko if ko is not None and ko.h_id == ctx.h_id else fallback

    def _pause(self, row: Row, store: SubmissionStore, why: str) -> dict[str, Any]:
        pauses = row.pauses + 1
        if pauses > self.max_pauses:
            return self._park(row, store, f"the evaluation stayed unavailable ({why})")
        wait = min(self.pause_max_s, self.pause_base_s * 2 ** (pauses - 1))
        self.queue.update(row.id, state="paused", pauses=pauses, retry_at=self._now() + wait)
        self.queue.note(row.id, paused=why)
        if pauses == 1:
            self._alert(f"detector evaluation {row.id} paused: {why}", dedupe=f"paused-{row.id}")
        return {"submission_id": row.id, "state": "paused"}

    def _run_claimed(self, row: Row, ctx: DetectorPeriod, king: KingRunOutputs) -> dict[str, Any] | None:  # type: ignore[override]
        h = self.billing.accounts.hold(row.id) if self.billing is not None else None
        if row.period_id and row.period_id != ctx.period_id and self.env.store_for(row.period_id).load_run(row.id):
            ctx = self._period_of(row.period_id)  # ran on its own period before a switch: finished there
            king = self._king_on(ctx, king)
        store = self.env.store_for(ctx.period_id)
        if row.period_id != ctx.period_id:
            self.queue.update(row.id, period_id=ctx.period_id)
        settled = h is not None and h.status == "settled"
        if row.attempts > self.max_attempts + row.pauses and not settled:
            return self._park(row, store, "our evaluation kept failing")
        if settled:  # charged before a restart: its result stands; only a crown may be left to finish
            rec = store.load_record(row.id) or {}
            if rec.get("crown_pending"):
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
        run = store.load_run(row.id)
        if run is None:
            store.set_stage(row.id, row.hotkey, "running")
            try:
                sub = Submission(row.id, row.hotkey, bundle_url=self._pod_url(row), bundle_sha256=row.bundle_sha256,
                                 bundle_bytes=row.bundle_bytes, name=row.name or "", reg_block=row.reg_block)  # fmt: skip
                run = self.env.runner_for(sub).run(sub, ctx.items, ctx.seed, self.env.workdir / row.id)
            except EvaluationPaused as e:
                return self._pause(row, store, str(e))
            except Exception as e:
                log.exception("detector run of %s crashed", row.id)
                if row.attempts - row.pauses >= self.max_attempts:
                    return self._park(row, store, f"our evaluation kept failing ({type(e).__name__})")
                self.queue.update(row.id, state="paused", retry_at=self._now() + self.retry_s)
                self.queue.note(row.id, error=type(e).__name__)
                return {"submission_id": row.id, "state": "paused"}
            if run.status == "infra_error":  # our side (no pod, a pod that died): not charged, retried
                return self._pause(row, store, run.reason or "pod run failed")
            store.save_run(row.id, run)
        return self._score_and_settle(row, ctx, king, store, run)

    def _score_and_settle(self, row: Row, ctx: DetectorPeriod, king: KingRunOutputs, store: SubmissionStore,
                          run: RunOutput) -> dict[str, Any]:  # fmt: skip
        result = score_outputs(ctx.items, ctx.gold, run.outputs)  # a miner error scores what it answered
        with self._crown_lock:
            with contextlib.suppress(KingUnavailable):  # dethroned while this one ran: the king of now
                cur = self._king(ctx)
                if cur.submission_id != king.submission_id:
                    king = cur
            verdict = self._verdict(ctx, king, run.outputs)
            crowned = verdict.crowned and run.status == "ok"
            public = {"S": round(verdict.s_challenger, 6), "S_king": round(verdict.s_king, 6),
                      "delta": round(verdict.delta, 6), "lower_bound": round(verdict.q_alpha, 6),
                      "alpha": verdict.alpha, "crowned": False}  # fmt: skip
            record = {"result": result, "crown": {**verdict.to_dict(), "king": king.submission_id,
                                                  "decided_at": self._now()},
                      "run": {"status": run.status, "pod_seconds": run.pod_seconds, "reason": run.reason},
                      "crown_pending": crowned}  # fmt: skip
            store.save_record(row.id, record)
            store.set_stage(row.id, row.hotkey, "archiving" if crowned else "done", **public)
            card = self.billing.card_for(row.id) if hasattr(self.billing, "card_for") else self.billing.card
            st = make_statement(card, detector_words={}, judge_tokens={}, pod_hours=run.pod_seconds / 3600.0,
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
        self._apply_crown(pending, store, outputs)
        self._close(row, "done")
        return {"submission_id": row.id, "state": "done", "crowned": True}

    def _apply_crown(self, pending: dict[str, Any], store: SubmissionStore, outputs: dict[str, str]) -> None:
        st = self._state()
        if not any(e.submission_id == pending["submission_id"] for e in st.history):
            st.apply_crown(pending["submission_id"], pending["hotkey"], datetime.fromtimestamp(self._now(), UTC),
                           float(pending["delta"]), registered_at=pending.get("reg_block"))  # fmt: skip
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
            if self._current_king_id() != pending["king"]:
                ctx = self.env.period()
                if ctx.period_id != pending["period_id"]:
                    raise RuntimeError("the period changed and the king changed since: decide by hand")
                v = self._verdict(ctx, self._king(ctx), run.outputs)
                if not v.crowned:
                    p.rename(p.with_suffix(".superseded"))
                    return {"submission_id": sid, "crowned": False, "why": "no longer beats the current king"}
                pending["delta"] = v.delta
            self._apply_crown(pending, store, run.outputs)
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
        with self._crown_lock:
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

        bans = self._bans()
        was = bans.pop(hotkey, None)
        write_private(self._bans_path(), json.dumps(bans, indent=1))
        return {"hotkey": hotkey, "was_banned": was is not None}

