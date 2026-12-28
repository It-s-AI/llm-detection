"""scripts/detector_period.py reveal: refused while evaluations still decide on the period."""

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

from detector_eval.context import REVEALED, SERVED
from humanizer_eval.intake.queue import SubmissionQueue

spec = importlib.util.spec_from_file_location("detector_period", Path(__file__).resolve().parents[2] / "scripts"
                                              / "detector_period.py")  # fmt: skip
dp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dp)


def test_reveal_waits_for_evaluations_on_the_period(tmp_path, monkeypatch):
    periods = tmp_path / "var" / "detector_periods"
    (periods / "d1").mkdir(parents=True)
    (periods / "d1" / SERVED).write_text("served\n")
    (periods / "CURRENT").write_text("d2\n")
    monkeypatch.setattr(dp, "var_dir", lambda: tmp_path / "var")
    monkeypatch.setattr(dp, "_key", lambda: b"k" * 32)
    state = tmp_path / "state"
    state.mkdir()
    q = SubmissionQueue(state / "queue.sqlite")
    q.create("c1", "5Fc1", bundle_url="https://example.org/b.tar", bundle_sha256=hashlib.sha256(b"c1").hexdigest(),
             bundle_bytes=10, period_id="d1")  # fmt: skip
    q.update("c1", state="paused", retry_at=None)
    monkeypatch.setattr(sys, "argv", ["detector_period.py", "reveal", "--period", "d1", "--state-dir", str(state)])
    with pytest.raises(SystemExit, match="still deciding"):
        dp.main()
    assert not (periods / "d1" / REVEALED).exists()
