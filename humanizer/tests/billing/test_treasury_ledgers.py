"""scripts/tao_treasury.py: the treasury holds the money of both intakes, so both ledgers count."""

import importlib.util
import sqlite3
from pathlib import Path

from humanizer_eval.billing import Accounts

spec = importlib.util.spec_from_file_location("tao_treasury", Path(__file__).resolve().parents[2] / "scripts"
                                              / "tao_treasury.py")  # fmt: skip
tt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tt)


def _tao(d: Path, inbound=(), refunds=()):
    c = sqlite3.connect(d / "tao.sqlite")
    c.execute("CREATE TABLE inbound (stage TEXT)")
    c.execute("CREATE TABLE refunds (stage TEXT, cents INTEGER)")
    c.executemany("INSERT INTO inbound VALUES (?)", [(s,) for s in inbound])
    c.executemany("INSERT INTO refunds VALUES (?, ?)", list(refunds))
    c.commit()


def test_both_intakes_count_toward_what_miners_are_owed(tmp_path, monkeypatch):
    monkeypatch.setattr(tt, "var_dir", lambda: tmp_path)
    hum, det = tmp_path / "intake", tmp_path / "detector-intake"
    hum.mkdir()
    det.mkdir()
    Accounts(hum / "billing.sqlite").record_payment("tao:a", "5Fa", 10_000, 0)
    Accounts(det / "billing.sqlite").record_payment("tao:b", "5Fb", 50_000, 0)
    _tao(hum)
    _tao(det, inbound=["swapping"], refunds=[("new", 700)])
    dirs = tt.ledger_dirs([hum])
    assert dirs == [hum, det]
    out = tt.ledgers(dirs)
    assert out["owed_to_miners_usdc"] == 600.0 and out["refunds_unbought_usdc"] == 7.0
    assert out["deposits_in_progress"] == 1  # a detector deposit mid-swap holds the payout too
