from types import SimpleNamespace

from detector_eval.or_proxy import Proxy
from detector_eval.plan import _split, allowed_remote, estimate_remote_usd, load_config, make_plan
from humanizer_eval.budget import BudgetExceededError


def test_split_sums_exactly():
    assert _split(10, [1, 1, 1]) == [4, 3, 3]
    assert sum(_split(3750, [0.35, 0.40, 0.25])) == 3750
    assert _split(0, [1, 2]) == [0, 0]


def _with_proprietary():
    """The planned split of a later release (owner 2026-12-22: the first v5 release is open-source only)."""
    cfg = load_config()
    cfg["ai_split"] = {"open_source": 0.5, "proprietary": 0.5}
    cfg["in_the_middle_of_mixed"] = 0.184
    return cfg


def test_first_release_is_open_source_only():
    plan = make_plan(load_config(), seed=1)
    assert plan["n_human"] == 2500 and sum(m["n"] for m in plan["models"]) == 7500
    assert {m["backend"] for m in plan["models"]} == {"ollama"} and not allowed_remote(plan)


def test_full_plan_shape():
    plan = make_plan(_with_proprietary(), seed=1)
    ai = sum(m["n"] for m in plan["models"])
    assert plan["n_human"] == 2500 and ai == 7500
    os_n = sum(m["n"] for m in plan["models"] if m["backend"] == "ollama")
    assert os_n == 3750
    tiers = {}
    for m in plan["models"]:
        if m["backend"] == "remote":
            tiers[m["tier"]] = tiers.get(m["tier"], 0) + m["n"]
    assert tiers == {"frontier": 1313, "mid": 1500, "cheap": 937}
    # the weights of the validator's list: command-r-plus thrice, command-r twice
    by = {m["name"]: m["n"] for m in plan["models"]}
    assert by["command-r-plus:104b"] in (
        3 * by["llama3:70b"] - 1,
        3 * by["llama3:70b"],
        3 * by["llama3:70b"] + 1,
    )


def test_remote_only_plan_and_allowlist():
    plan = make_plan(_with_proprietary(), seed=1, n_texts=400, backends=("remote",))
    assert all(m["backend"] == "remote" for m in plan["models"])
    allowed = allowed_remote(plan)
    assert allowed["openai/gpt-6.3-astra"] == 3000 and allowed["anthropic/claude-opus-5.5"] == 3000
    est = estimate_remote_usd(plan, {m: (1e-6, 1e-5) for m in allowed})
    assert all(v > 0 for v in est.values())


class FakeOR:
    def __init__(self, cost=0.01, fail=None):
        self.cost, self.fail, self.calls = cost, fail, []

    def chat(self, model, messages, **kw):
        self.calls.append((model, kw))
        if self.fail:
            raise self.fail
        return SimpleNamespace(text="generated", provider="p", cost_usd=self.cost, completion_tokens=10)


def _msg():
    return [{"role": "user", "content": "hi"}]


def test_proxy_refuses_models_outside_the_plan():
    p = Proxy(FakeOR(), {"a/m": 900}, max_usd=1)
    code, _ = p.handle({"model": "b/x", "messages": _msg()})
    assert code == 403 and p.client.calls == []


def test_proxy_caps_max_tokens_and_uses_hidden_policy():
    f = FakeOR()
    p = Proxy(f, {"a/m": 900}, max_usd=1)
    code, out = p.handle(
        {
            "model": "a/m",
            "messages": _msg(),
            "max_tokens": 50000,
            "temperature": 0.7,
            "top_p": 0.9,
            "reasoning": {"enabled": False},
        }
    )
    assert code == 200 and out["text"] == "generated"
    kw = f.calls[0][1]
    assert kw["max_tokens"] == 900 and kw["policy"].name == "hidden" and kw["top_p"] == 0.9
    assert kw["reasoning"] == {"enabled": False}


def test_proxy_run_cap_and_ledger_refusal():
    p = Proxy(FakeOR(cost=0.6), {"a/m": 900}, max_usd=1)
    assert p.handle({"model": "a/m", "messages": _msg()})[0] == 200
    assert p.handle({"model": "a/m", "messages": _msg()})[0] == 200  # 1.2 spent: past the cap now
    assert p.handle({"model": "a/m", "messages": _msg()})[0] == 402
    assert p.stats()["calls"] == 2
    q = Proxy(FakeOR(fail=BudgetExceededError("cap")), {"a/m": 900}, max_usd=10)
    assert q.handle({"model": "a/m", "messages": _msg()})[0] == 402
    r = Proxy(FakeOR(fail=RuntimeError("provider down")), {"a/m": 900}, max_usd=10)
    assert r.handle({"model": "a/m", "messages": _msg()})[0] == 502


def test_proxy_rejects_bad_messages():
    p = Proxy(FakeOR(), {"a/m": 900}, max_usd=1)
    assert p.handle({"model": "a/m", "messages": "x"})[0] == 400


def test_modes_are_pinned_25_25_50():
    """Owner 2026-12-17: 25% human, 25% pure AI, 50% mixed (human_then_ai + in_the_middle), exactly."""
    cfg = load_config()
    assert cfg["period_days"] == 7
    for n in (10000, 400, 37):
        plan = make_plan(cfg, seed=1, n_texts=n)
        tot = {"ai": 0, "human_then_ai": 0, "in_the_middle": 0}
        for m in plan["models"]:
            assert sum(m["modes"].values()) == m["n"] and min(m["modes"].values()) >= 0
            if not m.get("in_the_middle"):
                assert m["modes"]["in_the_middle"] == 0
            for k, v in m["modes"].items():
                tot[k] += v
        assert plan["n_human"] == round(n * 0.25)
        assert tot["ai"] == round(n * 0.25)
        assert plan["n_human"] + sum(tot.values()) == n
    # full size: in_the_middle stays at ~15% of the mixed half, as full1 came out (739 of 5004), with or
    # without the proprietary half
    for c in (cfg, _with_proprietary()):
        plan = make_plan(c, seed=1)
        itm = sum(m["modes"]["in_the_middle"] for m in plan["models"])
        assert 650 <= itm <= 850


def test_proxy_run_cap_counts_calls_under_way():
    """The cap was checked, then the call made outside the lock: 8 concurrent calls all passed a cap that one
    call would reach. Each call's worst case is reserved under the lock now."""
    import threading

    gate = threading.Event()

    class Slow(FakeOR):
        pricing = SimpleNamespace(estimate=lambda model, chars, max_tokens: 0.4)

        def chat(self, model, messages, **kw):
            gate.wait(5)
            return super().chat(model, messages, **kw)

    p = Proxy(Slow(cost=0.3), {"a/m": 900}, max_usd=1)
    codes = []
    ts = [threading.Thread(target=lambda: codes.append(p.handle({"model": "a/m", "messages": _msg()})[0]))
          for _ in range(8)]  # fmt: skip
    for t in ts:
        t.start()
    for _ in range(100):
        if len(codes) >= 6:
            break
        threading.Event().wait(0.02)
    gate.set()
    for t in ts:
        t.join()
    assert sorted(codes) == [200, 200] + [402] * 6
    assert p.stats()["spent_usd"] <= 1 and p._inflight == 0


def test_per_model_pilot_scales_the_mode_counts():
    """--per-model 5 set n only: the generator follows ``modes`` (the full plan's ~100 per model) and the
    pilot spent the whole run cap."""
    from detector_eval.plan import set_count

    plan = make_plan(load_config(), seed=1)
    for m in plan["models"]:
        full = dict(m["modes"])
        set_count(m, 5)
        assert m["n"] == 5 and sum(m["modes"].values()) == 5
        for k, v in m["modes"].items():
            assert v <= full[k] and (full[k] > 0 or v == 0)
