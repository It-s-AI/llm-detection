"""Pods with enough disk: Lium's own pick for a spec (min_disk_gb, dry run only), our machines only, the
ranked list as the fallback (owner, 2026-12-29)."""

import json

import httpx

from humanizer_eval.budget import SpendLedger
from humanizer_eval.evaluation.runners import EVAL_MACHINE, LiumRunner, Submission
from humanizer_eval.runner import evaluate
from humanizer_eval.runner.evaluate import PodJobResult
from humanizer_eval.runner.lium import LiumClient, Registry

NVL = {"id": "aaaaaaaa-0000-0000-0000-000000000001", "machine_name": "NVIDIA H200 NVL", "price_per_gpu": 3.39}


def _client(tmp_path, handler):
    c = LiumClient("k", SpendLedger(tmp_path / "l.sqlite", {"lium": 50.0}), Registry(tmp_path / "r.json"),
                   enabled=True, transport=httpx.MockTransport(handler))  # fmt: skip
    c.http.sleep = lambda _s: None
    return c


def test_spec_pick_is_a_dry_run_and_returns_the_node(tmp_path):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"success": True, "dry_run": True, "selected_executor": NVL})

    ex = _client(tmp_path, handler).spec_pick("H200", min_disk_gb=106, max_price=4.5, hours=4,
                                              ssh_public_key="ssh-ed25519 AAA")  # fmt: skip
    assert ex["id"] == NVL["id"] and ex["price_per_gpu"] == 3.39
    assert (
        seen[0]["dry_run"] is True and seen[0]["min_disk_gb"] == 106 and seen[0]["docker_in_docker"] is True
    )


def test_no_match_or_a_rent_answer_is_no_pick(tmp_path):
    no = _client(tmp_path, lambda r: httpx.Response(409, json={"code": "no_executor_matches_spec"}))
    assert no.spec_pick("H100", min_disk_gb=106, max_price=4.5, hours=4, ssh_public_key="k") is None
    rented = _client(tmp_path, lambda r: httpx.Response(200, json={"dry_run": False, "pod_id": "x",
                                                                    "selected_executor": NVL}))  # fmt: skip
    assert rented.spec_pick("H100", min_disk_gb=106, max_price=4.5, hours=4, ssh_public_key="k") is None


def _runner(tmp_path, monkeypatch, picks):
    exs = [{"id": i, "machine_name": EVAL_MACHINE, "price_per_gpu": 2.0, "tier": "secure", "reliability_score": 99,
            "available_gpu_count": 1, "gpu_count": 1} for i in ("small1", "small2")]  # fmt: skip
    tried = []

    def fake_job(items, *, executor, need_bytes, **kw):
        tried.append(executor["id"])
        if executor["id"].startswith("small"):
            return PodJobResult("infra_error", f"{evaluate.DISK_SMALL}: 74 GB free", {}, {}, {}, 0.03, 60.0,
                                tmp_path)  # fmt: skip
        return PodJobResult("ok", "", {"a": "x"}, {}, {"exit": 0}, 0.1, 600.0, tmp_path)

    monkeypatch.setattr(evaluate, "run_pod_job", fake_job)
    asked = []

    class Client:
        def executors(self):
            return exs

        def spec_pick(self, gpu, **kw):
            asked.append((gpu, kw["min_disk_gb"]))
            return picks.get(gpu)

    key = tmp_path / "k"
    key.with_suffix(".pub").write_text("ssh-ed25519 AAAA x")
    sub = Submission("s1", "hk", bundle_url="https://h/b", bundle_sha256="a" * 64, bundle_bytes=48 * 10**9)
    return LiumRunner(Client(), key).run(sub, [], 0, tmp_path), tried, asked


def test_lium_s_pick_with_room_goes_first(tmp_path, monkeypatch):
    out, tried, asked = _runner(tmp_path, monkeypatch, {"H200": NVL})
    assert out.status == "ok" and tried == [NVL["id"]]
    assert [g for g, _ in asked] == ["H100", "H200"] and asked[0][
        1
    ] >= 48 * 2 + 16  # gzip assumed: 2x + slack


def test_a_pick_we_do_not_evaluate_on_is_ignored_and_the_ranked_list_is_the_fallback(tmp_path, monkeypatch):
    pcie = {
        "id": "bbbbbbbb-0000-0000-0000-000000000002",
        "machine_name": "NVIDIA H100 PCIe",
        "price_per_gpu": 2,
    }
    _, tried, _ = _runner(tmp_path, monkeypatch, {"H100": pcie})
    assert pcie["id"] not in tried and tried[:2] == ["small1", "small2"]
