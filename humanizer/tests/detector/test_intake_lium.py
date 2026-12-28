"""The detector intake's Lium wiring: its rent limits fit its own client's guards, and the humanizer's instance
(its pods, its sweep at start, its spend) never blocks or kills the detector's runs."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
from tests.runner.test_lium_guard import EXEC, FakeLium

from humanizer_eval.budget import SpendLedger
from humanizer_eval.runner.lium import LiumClient, Registry

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _server():
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("detector_intake_server", SCRIPTS / "detector_intake_server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SETTINGS = SimpleNamespace(lium_api_key="k", lium_enabled=True, lium_auto_topup=False,
                           lium_balance_floor_hours=1.0)  # fmt: skip


def _detector(tmp_path, fake):
    srv = _server()
    led = SpendLedger(tmp_path / "det_spend.sqlite", {"lium": 100.0})
    client, runner = srv.make_lium(SETTINGS, led, tmp_path / "det", transport=httpx.MockTransport(fake.handler))
    client.http.sleep = lambda _s: None
    return srv, client, runner


def _humanizer(tmp_path, fake):
    led = SpendLedger(tmp_path / "hum_spend.sqlite", {"lium": 100.0})
    c = LiumClient("k", led, Registry(tmp_path / "lium" / "registry.json"), enabled=True, max_hours=4,
                   transport=httpx.MockTransport(fake.handler))  # fmt: skip
    c.http.sleep = lambda _s: None
    return c


def test_runner_rent_limits_fit_the_client_guards(tmp_path):
    """The runner's max_hours (it rents with it) was 4 against the client's 3: every rent was refused."""
    fake = FakeLium(balance=500.0)
    srv, client, runner = _detector(tmp_path, fake)
    assert runner.max_hours == client.max_hours == srv.POD_MAX_HOURS
    assert runner.max_price <= client.max_price_per_hour
    assert runner.time_limit_s == srv.TIME_LIMIT_S
    client.check_can_rent(runner.max_price, runner.max_hours)  # no GuardError
    pod = client.rent(EXEC, purpose="eval-x", ssh_public_key="k", max_hours=runner.max_hours)
    assert pod.name.startswith(srv.POD_PREFIX)
    client.delete(pod.pod_id)


class ManyPods(FakeLium):
    """One new pod id per rent."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.n = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/rent"):
            body = json.loads(request.content)
            self.n += 1
            pid = f"{self.n:08d}-2222-3333-4444-555555555555"
            self.pods.append({"id": pid, "pod_name": body["pod_name"], "status": "PENDING"})
            return httpx.Response(200, json={"id": pid})
        return super().handler(request)


def test_humanizer_pods_neither_fill_the_detector_slots_nor_get_swept(tmp_path):
    """One shared registry: a running humanizer pod refused every detector rent (max_concurrent), and the
    humanizer's sweep at start deleted the detector's running pod."""
    fake = ManyPods(balance=500.0)
    hum = _humanizer(tmp_path, fake)
    srv, det, runner = _detector(tmp_path, fake)
    for _ in range(2):  # the humanizer at its own limit
        hum.max_concurrent = 2
        hum.rent(EXEC, purpose="eval-h", ssh_public_key="k", max_hours=1)
    dp = det.rent(EXEC, purpose="eval-d", ssh_public_key="k", max_hours=runner.max_hours)  # not refused
    assert dp.pod_id not in hum.registry.load()
    hum2 = _humanizer(tmp_path, fake)  # the humanizer's intake restarts
    assert len(hum2.sweep_orphans()) == 2
    assert ("DELETE", f"/pods/{dp.pod_id}") not in fake.calls
    assert any(p["id"] == dp.pod_id for p in fake.pods)
    det2 = srv.make_lium(SETTINGS, det.ledger, tmp_path / "det", transport=httpx.MockTransport(fake.handler))[0]
    det2.http.sleep = lambda _s: None
    assert det2.sweep_orphans() == [dp.pod_id]  # the detector's own restart sweeps its own pod


def test_registry_lock_is_reentrant_and_held_across_clients(tmp_path):
    import fcntl
    import os

    reg = Registry(tmp_path / "r.json")
    lk = reg.lock()
    with lk, lk:  # re-entrant in one client
        fd = os.open(tmp_path / "r.json.lock", os.O_RDWR)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = False
            except BlockingIOError:
                held = True
        finally:
            os.close(fd)
    assert held  # another open of the file (another process) waits
    fd = os.open(tmp_path / "r.json.lock", os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # released after the outer exit
    os.close(fd)


def test_trusted_executors_restrict_the_ranking(tmp_path):
    srv = _server()
    led = SpendLedger(tmp_path / "s.sqlite", {"lium": 100.0})
    ex = [dict(id=f"e{k}", machine_name="NVIDIA H100 80GB HBM3", price_per_gpu=2.0 + k, gpu_count=1, tier="secure",
               reliability_score=99, available_gpu_count=1) for k in range(3)]  # fmt: skip
    _, open_runner = srv.make_lium(SETTINGS, led, tmp_path / "a")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "trusted_executors.json").write_text(json.dumps(["e2"]))
    _, runner = srv.make_lium(SETTINGS, led, tmp_path / "b")
    assert [e["id"] for e in runner.rank(ex)] == ["e2"]
    assert [e["id"] for e in open_runner.rank(ex)] == ["e0", "e1", "e2"]  # unrestricted: cheapest first


def test_owner_build_pods_survive_both_intakes_sweeps(tmp_path, monkeypatch):
    """build_detector_period.py / detector_cli.py eval rented into the humanizer's registry with its prefix:
    a humanizer intake restart deleted a running period build (and its unfetched rows)."""
    from detector_eval import evaluate
    from humanizer_eval import paths

    monkeypatch.setattr(paths, "var_dir", lambda: tmp_path / "var")
    fake = ManyPods(balance=500.0)
    led = SpendLedger(tmp_path / "own_spend.sqlite", {"lium": 100.0})
    reg = evaluate.owner_lium_registry()
    assert reg.path != Registry(tmp_path / "lium" / "registry.json").path
    own = LiumClient("k", led, reg, enabled=True, max_hours=8, prefix=evaluate.OWNER_POD_PREFIX,
                     transport=httpx.MockTransport(fake.handler))  # fmt: skip
    own.http.sleep = lambda _s: None
    bp = own.rent(EXEC, purpose="detper-d1", ssh_public_key="k", max_hours=8)
    hum = _humanizer(tmp_path, fake)
    srv, det, _ = _detector(tmp_path, fake)
    assert hum.sweep_orphans() == [] and det.sweep_orphans() == []
    assert ("DELETE", f"/pods/{bp.pod_id}") not in fake.calls
    assert not evaluate.OWNER_POD_PREFIX.startswith((hum.prefix, srv.POD_PREFIX))


def test_payments_loop_runs_without_the_worker(tmp_path):
    """Payments housekeeping ran only from the worker's run_once: never while HALTED or during a pod run."""
    import threading

    srv = _server()
    stop = threading.Event()
    calls = []

    class Svc:
        def enqueue_ready(self):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("rpc down")  # one failed pass does not end the loop
            if len(calls) >= 3:
                stop.set()
            return []

    t = threading.Thread(target=srv.payments_loop, args=(Svc(), stop), kwargs={"every_s": 0.01}, daemon=True)
    t.start()
    t.join(5)
    assert not t.is_alive() and len(calls) == 3


def test_owner_builds_and_evals_book_on_the_detector_ledger_not_the_humanizers(tmp_path, monkeypatch):
    """build_detector_period.py and detector_cli.py eval opened the default ledger: their Lium and OpenRouter
    spend went against the humanizer's dynamic pool instead of the detector instance's."""
    import re

    from detector_eval import evaluate
    from humanizer_eval import budget, paths

    monkeypatch.setattr(paths, "var_dir", lambda: tmp_path / "var")
    seen = {}

    def fake_open(settings=None, *, billing_db=None, path=None):
        seen.update(billing_db=billing_db, path=path)
        return "LED"

    monkeypatch.setattr(budget, "open_ledger", fake_open)
    assert evaluate.detector_ledger(SETTINGS) == "LED"
    det = tmp_path / "var" / "detector-intake"
    assert seen == {"billing_db": det / "billing.sqlite", "path": det / "spend.sqlite"}
    evaluate.detector_ledger(SETTINGS, tmp_path / "other")
    assert seen["path"] == tmp_path / "other" / "spend.sqlite"
    for script in ("build_detector_period.py", "detector_cli.py", "detector_intake_server.py"):
        src = (SCRIPTS / script).read_text()
        assert not re.search(r"\bopen_ledger\(", src), script
        assert "detector_ledger(" in src, script


def test_leaderboard_score_of_a_king_is_found_after_a_restart_and_in_an_earlier_period(tmp_path):
    """score_of searched only the stores opened since the start: S=null for every king after a restart, and for
    a king crowned on an earlier period."""
    from humanizer_eval.evaluation.pipeline import SubmissionStore

    srv = _server()
    key = b"k" * 32
    state = tmp_path / "state"
    SubmissionStore(state / "periods" / "d1" / "submissions", key).save_record("s1", {"crown": {"s_challenger": 0.61}})
    SubmissionStore(state / "periods" / "d2" / "submissions", key).save_record("s2", {"crown": {"s_challenger": 0.7}})
    stores = {}  # a fresh process: nothing opened yet

    def store_for(pid):
        return stores.setdefault(pid, SubmissionStore(state / "periods" / pid / "submissions", key))

    assert srv.king_score(state, store_for, "s1") == 0.61
    assert srv.king_score(state, store_for, "s2") == 0.7
    assert srv.king_score(state, store_for, "nope") is None
    assert srv.king_score(tmp_path / "empty", store_for, "s1") is None


def test_trusted_executors_also_limit_owner_evals_and_period_builds(tmp_path):
    from detector_eval.evaluate import trusted_only

    ex = [{"id": "e0"}, {"id": "e1"}, {"id": "e2"}]
    assert trusted_only(ex, tmp_path / "none") == ex  # no list: unrestricted
    (tmp_path / "st").mkdir()
    (tmp_path / "st" / "trusted_executors.json").write_text(json.dumps(["e1"]))
    assert trusted_only(ex, tmp_path / "st") == [{"id": "e1"}]
    for script in ("build_detector_period.py", "detector_cli.py"):
        src = (Path(__file__).resolve().parents[2] / "scripts" / script).read_text()
        assert "trusted_only(" in src
