"""scripts/rotate_period.py: which evaluations hold a closed period's reveal."""

import hashlib
import importlib.util
import time
from pathlib import Path

from humanizer_eval.billing import Accounts
from humanizer_eval.intake.queue import SubmissionQueue
from humanizer_eval.intake.worker import PARKED_S

spec = importlib.util.spec_from_file_location("rotate_period", Path(__file__).resolve().parents[2] / "scripts"
                                              / "rotate_period.py")  # fmt: skip
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)


def _row(q, sid, state, retry_at=None):
    q.create(sid, f"5F{sid}", bundle_url="https://example.org/b.tar", bundle_sha256=hashlib.sha256(sid.encode()).hexdigest(), bundle_bytes=10,
             period_id="p1")  # fmt: skip
    q.update(sid, state=state, retry_at=retry_at)


def test_a_parked_row_that_never_ran_and_was_not_charged_does_not_hold_the_reveal(tmp_path):
    q = SubmissionQueue(tmp_path / "queue.sqlite")
    Accounts(tmp_path / "billing.sqlite")
    now = time.time()
    _row(q, "running", "running")
    _row(q, "waiting", "paused", now + 900)  # a backoff: still deciding on p1
    _row(q, "parked-fresh", "paused", now + PARKED_S)  # never ran on p1: moves on when resumed
    _row(q, "parked-ran", "paused", now + PARKED_S)
    run = tmp_path / "periods" / "p1" / "submissions" / "parked-ran"
    run.mkdir(parents=True)
    (run / "outputs.enc").write_bytes(b"x")
    _row(q, "parked-charged", "paused", now + PARKED_S)
    import sqlite3

    with sqlite3.connect(tmp_path / "billing.sqlite") as c:
        c.execute("INSERT OR REPLACE INTO holds (submission_id, hotkey, amount_cents, status, charged_cents, ts) "
                  "VALUES ('parked-charged', '5Fa', 1000, 'settled', 500, ?)", (now,))  # fmt: skip
    assert rp.open_on_period(tmp_path, "p1", now) == 4
    assert rp.open_on_period(tmp_path, "p2", now) == 0
