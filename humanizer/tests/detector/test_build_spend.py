"""Period builds are paid by the owner on their own lines, never from the miners' dynamic pool (2026-12-18)."""

import ast
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from detector_eval.evaluate import BUILD_SERVICES, spend_report
from humanizer_eval.budget import BudgetExceededError, PoolLimit, SpendLedger
from humanizer_eval.config import Settings

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
INF = float("inf")


def _billing(path, paid_cents):
    with sqlite3.connect(path) as c:
        c.execute("CREATE TABLE payments (ts REAL, net_cents INTEGER, refunded_cents INTEGER)")
        c.execute("INSERT INTO payments VALUES (?, ?, 0)", (1.0, paid_cents))


def _ledger(tmp_path, paid_cents=1000, gap=5.0):
    _billing(tmp_path / "billing.sqlite", paid_cents)
    pool = PoolLimit(tmp_path / "billing.sqlite", since_ts=0.0, gap_usd=gap)
    caps = {"openrouter": INF, "lium": INF, **{v: INF for v in BUILD_SERVICES.values()}}
    return SpendLedger(tmp_path / "spend.sqlite", caps, pool=pool)


def test_build_lines_are_not_in_the_pool():
    assert set(BUILD_SERVICES.values()).isdisjoint(PoolLimit(Path("x"), 0.0, 0.0).services)
    assert all(v.startswith("detector_build_") for v in BUILD_SERVICES.values())


def test_a_build_never_uses_the_miners_money_and_is_not_stopped_by_the_pool(tmp_path):
    led = _ledger(tmp_path, paid_cents=1000, gap=5.0)  # pool room: $10 paid in + $5 gap
    led.reserve(BUILD_SERVICES["openrouter"], 40.0, "chat:build").commit(40.0)
    led.reserve(BUILD_SERVICES["lium"], 36.0, "lium:humdbld-x").commit(36.0)
    # the miners' pool still has all its room: a $15 evaluation passes, one more cent does not
    led.reserve("lium", 15.0, "lium:humdet-a").commit(15.0)
    with pytest.raises(BudgetExceededError, match="spend limit"):
        led.reserve("openrouter", 0.01)
    # and a full pool never stops a build
    led.reserve(BUILD_SERVICES["openrouter"], 20.0, "chat:build2").commit(20.0)
    rep = spend_report(led)
    assert rep["detector_build"]["total_usd"] == 96.0
    assert rep["detector_build"][BUILD_SERVICES["openrouter"]]["spent"] == 60.0
    assert set(rep["miners_pool"]) >= {"lium", "openrouter", "paid_in_usd", "allowance_usd"}
    assert rep["miners_pool"]["lium"]["spent"] == 15.0
    assert not set(BUILD_SERVICES.values()) & set(rep["miners_pool"])


def test_settings_have_build_lines_closed_until_set(monkeypatch):
    for k in ("BUDGET_DETECTOR_BUILD_OPENROUTER_USD", "BUDGET_DETECTOR_BUILD_LIUM_USD"):
        monkeypatch.delenv(k, raising=False)
    caps = Settings(_env_file=None).caps()
    assert caps["detector_build_openrouter"] == 0.0 and caps["detector_build_lium"] == 0.0  # refused unless set
    monkeypatch.setenv("BUDGET_DETECTOR_BUILD_OPENROUTER_USD", "inf")
    monkeypatch.setenv("BUDGET_DETECTOR_BUILD_LIUM_USD", "inf")
    caps = Settings(_env_file=None).caps()
    assert caps["detector_build_openrouter"] == INF and caps["detector_build_lium"] == INF
    env = (Path(__file__).resolve().parents[2] / "deploy" / "env.example").read_text()
    assert "BUDGET_DETECTOR_BUILD_OPENROUTER_USD=inf" in env and "BUDGET_DETECTOR_BUILD_LIUM_USD=inf" in env


def test_the_builder_books_its_calls_and_its_pod_to_the_build_lines():
    """build_detector_period.py: the OpenRouter client behind the proxy and the Lium client of the pod book to
    the build lines, set before any call; its --max-usd guard stays."""
    src = (SCRIPTS / "build_detector_period.py").read_text()
    tree = ast.parse(src)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    body = ast.unparse(main)
    assert "or_line, lium_line = (BUILD_SERVICES['openrouter'], BUILD_SERVICES['lium'])" in body
    assert "client.service = lium_line" in body and "orc.service = or_line" in body
    assert body.index("client.service = lium_line") < body.index("client.executors()")
    assert body.index("orc.service = or_line") < body.index("Proxy(orc")
    assert "Proxy(orc, allowed_remote(plan), a.max_usd)" in body  # the dev run cap stays
    assert "led.remaining('openrouter')" not in body and "led.remaining('lium')" not in body
    assert "build_spend.json" in body


def test_clients_book_to_the_service_they_are_given(tmp_path):
    from humanizer_eval.llm.openrouter import OpenRouter
    from humanizer_eval.runner.lium import LiumClient, Registry

    led = _ledger(tmp_path)
    orc = OpenRouter("k", led)
    orc.service = BUILD_SERVICES["openrouter"]
    assert orc.service == "detector_build_openrouter" and OpenRouter.service == "openrouter"
    lc = LiumClient("k", led, Registry(tmp_path / "reg.json"), enabled=False)
    lc.service = BUILD_SERVICES["lium"]
    assert lc.service == "detector_build_lium" and LiumClient.service == "lium"


def test_detector_cli_spend_prints_both_lines(tmp_path, monkeypatch, capsys):
    import importlib.util
    import sys

    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("detector_cli", SCRIPTS / "detector_cli.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    import detector_eval.evaluate as ev

    led = _ledger(tmp_path)
    led.reserve(BUILD_SERVICES["lium"], 3.0).commit(3.0)
    monkeypatch.setattr(ev, "detector_ledger", lambda s, d=None: led)
    monkeypatch.setattr("humanizer_eval.config.get_settings", lambda: SimpleNamespace())
    assert cli.cmd_spend(SimpleNamespace(state_dir=None)) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["detector_build"]["total_usd"] == 3.0 and "lium" in out["miners_pool"]
