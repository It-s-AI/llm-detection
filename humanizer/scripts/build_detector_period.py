"""Build the texts of a detector-competition period on a rented GPU pod (v5).

    python scripts/build_detector_period.py --period d1 [--seed N] [--n-texts 10000] [--backends ollama,remote]
        [--max-usd 60] [--max-hours 8] [--yes]

The pod is set up like a validator and runs ``detection/validator/period_generator.py`` (the validator's
own data pipeline). Proprietary models are reached through a local proxy (``detector_eval/or_proxy.py``)
over an ssh reverse tunnel: the pod never holds a key, every call is booked in the spend ledger and the
proxy refuses models outside the plan and anything past ``--max-usd``. The owner pays the build, never the
miners' money: its OpenRouter calls and its pod book to their own lines of the detector ledger
(``detector_build_openrouter``, ``detector_build_lium``: ``detector_eval.evaluate.BUILD_SERVICES``), outside
the dynamic pool; the build's own spend goes to ``build_spend.json``, the lines' totals to
``detector_cli.py spend``. The rows come back to
``<var>/detector_periods/<period>/rows.jsonl`` (with ``.report.json``); the pod is deleted in ``finally``.
The pod's Pile documents (human texts and prompts) come uniformly from ``pile_shards`` whole shards chosen by
the seed (``detection/validator/pile_shards.py``; 2 shards, ~22 GB downloaded per period), not from the head
of a shard, which an n-gram index of shard heads could look up.
Without ``--yes`` the Lium guard refuses to rent (a dry run prints the plan and the cost estimate).

The seed comes from the period's on-chain commitment (``detector_period.py commit``, then this once the seed
block is final): ``seed = H(secret || blockhash(B))`` (``detector_eval/commitments.py``, DD-17), so anyone can
check it after the reveal. ``--seed`` is for test builds only: such a period is not verifiable and the prod
intake does not serve it.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector_eval import commitments
from detector_eval.evaluate import (
    BUILD_SERVICES,
    OWNER_POD_PREFIX,
    detector_ledger,
    owner_lium_registry,
    trusted_only,
)
from detector_eval.or_proxy import Proxy, serve
from detector_eval.period import builder_rows
from detector_eval.plan import allowed_remote, estimate_remote_usd, load_config, make_plan, set_count
from humanizer_eval.config import get_settings
from humanizer_eval.evaluation.runners import rank_executors
from humanizer_eval.llm.openrouter import ModelPricing, OpenRouter
from humanizer_eval.paths import var_dir
from humanizer_eval.period.crypto import load_or_create_key, write_private
from humanizer_eval.runner.evaluate import TEMPLATE_DIND, WORKDIR_SETUP, PodSession, _ssh_target
from humanizer_eval.runner.lium import LiumClient, RentRefused

REPO = Path(__file__).resolve().parents[2]  # llm-detection: the validator's code runs on the pod
REPO_PARTS = ("detection", "cc_net", "neurons", "prompting", "setup.py", "requirements.txt", "README.md")
SETUP_SH = Path(__file__).resolve().parent / "detector_pod_setup.sh"
POD_PROXY_PORT = 8765


def repo_tar(dst: Path) -> Path:
    # cc_net's build outputs (rebuilt on the pod); cc_net/cc_net/data (cutoff.csv) is code and must go along
    skip_prefix = ("cc_net/bin", "cc_net/data", "cc_net/third_party", "cc_net/tmp_segments")

    def keep(ti):
        if "__pycache__" in ti.name or ti.name.endswith(".pyc") or ti.name.startswith(skip_prefix):
            return None
        return ti

    with tarfile.open(dst, "w:gz") as t:
        for part in REPO_PARTS:
            t.add(REPO / part, arcname=part, filter=keep)
    return dst


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def tunnel(sess: PodSession, local_port: int) -> subprocess.Popen:
    """ssh -R: the pod's 127.0.0.1:8765 reaches the local proxy."""
    return subprocess.Popen(
        ["ssh", "-i", str(sess.key), "-p", sess.port, *sess.opts, "-o", "ServerAliveInterval=30",
         "-o", "ExitOnForwardFailure=yes", "-N", "-R", f"{POD_PROXY_PORT}:127.0.0.1:{local_port}", sess.host],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", required=True)
    ap.add_argument("--seed", type=int, default=None,
                    help="TEST builds only: a seed of your own (the period is then not verifiable). Default: the "
                    "seed of the period's on-chain commitment (detector_period.py commit), or the one in its "
                    "plan.json when a build is resumed")
    ap.add_argument("--rpc", default=None, help="chain node for the seed block (default: finney lite node)")
    ap.add_argument("--no-notary", action="store_true", help="dev: accept a commitment that is not on chain")
    ap.add_argument("--n-texts", type=int, default=None)
    ap.add_argument("--backends", default="ollama,remote")
    ap.add_argument("--models", default="", help="comma-separated subset of the plan's models (pilots)")
    ap.add_argument("--per-model", type=int, default=0, help="pilot: this many texts per model instead")
    ap.add_argument("--n-human", type=int, default=None)
    ap.add_argument("--max-usd", type=float, default=60.0, help="OpenRouter cap of this run (the proxy's)")
    ap.add_argument("--max-hours", type=int, default=8)
    ap.add_argument("--max-price", type=float, default=4.5)
    ap.add_argument("--gpu", default="H100", help="machine-name substring of the pod's GPU")
    ap.add_argument("--ssh-key", default=str(Path.home() / ".ssh" / "lium_sn124"))
    ap.add_argument("--exclude-executor", default="", help="comma-separated executor ids to skip (bad network)")
    ap.add_argument("--state-dir", default=None, help="the detector instance's state (default <var>/detector-intake): "
                    "the build books to its ledger's own build lines, outside the miners' dynamic pool")
    ap.add_argument("--allow-untrusted", action="store_true",
                    help="ignore <state>/trusted_executors.json and rent any matching executor")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()

    s = get_settings()
    led = detector_ledger(s, a.state_dir)  # the detector's ledger; the build books to its own lines (owner-paid)
    or_line, lium_line = BUILD_SERVICES["openrouter"], BUILD_SERVICES["lium"]
    spent0 = {k: v["spent"] for k, v in led.summary().items() if k in (or_line, lium_line)}
    out_dir = var_dir() / "detector_periods" / a.period
    cfg = load_config()
    seed_source = "manual"
    fixed = commitments.fixed_reason(out_dir)
    if fixed is not None:
        print(f"{a.period} is fixed ({fixed}): its rows can no longer change")
        return 1
    if commitments.load(out_dir) is not None:  # a committed period: its seed and its make-up come from the commitment
        if a.seed is not None:
            print(f"{a.period} is committed: its seed is H(secret || blockhash), --seed is for test builds only")
            return 1
        extra = [f for f, v in (("--models", a.models), ("--per-model", a.per_model), ("--n-human", a.n_human),
                                ("--n-texts", a.n_texts if a.n_texts not in (None, cfg["n_texts"]) else None))
                 if v]  # fmt: skip
        if sorted(a.backends.split(",")) != ["ollama", "remote"]:
            extra.append("--backends")
        if extra or a.n_human is not None:
            print(f"{a.period} is committed: its counts, models and backends are the committed config's "
                  f"({', '.join(extra or ['--n-human'])} is for test builds only)")
            return 1
    if a.seed is None:
        rec = commitments.load(out_dir)
        if rec is not None:  # the committed seed (the same on a resumed build: same shards, other documents)
            from humanizer_eval.period.chain import FINNEY_RPC, Chain

            try:
                a.seed, _ = commitments.build_seed(out_dir, load_or_create_key(var_dir() / "keys" / "detector_period.key"),
                                                   Chain(a.rpc or FINNEY_RPC), cfg, require_notary=not a.no_notary)  # fmt: skip
            except commitments.NotReady as e:
                print(e)
                return 1
            seed_source = "commitment"
        elif (out_dir / "plan.json").exists():  # a test build resumed: its own seed
            a.seed = json.loads((out_dir / "plan.json").read_text())["seed"]
        else:
            print(f"{a.period} has no commitment: run `detector_period.py commit --period {a.period}` first "
                  "(or give --seed for a test build that nobody can verify)")
            return 1
    plan = make_plan(cfg, seed=a.seed, n_texts=a.n_texts, backends=tuple(a.backends.split(",")))
    plan["seed_source"] = seed_source
    # what the verifier needs to recompute the plan from the config and the seed (detector_eval/commitments.py)
    plan["overrides"] = {k: v for k, v in (("n_texts", a.n_texts), ("backends", a.backends.split(",")),
                                           ("models", a.models.split(",") if a.models else None),
                                           ("per_model", a.per_model or None), ("n_human", a.n_human))
                         if v is not None}  # fmt: skip
    if a.models:
        keep = set(a.models.split(","))
        plan["models"] = [m for m in plan["models"] if m["name"] in keep]
    if a.per_model:
        for m in plan["models"]:
            set_count(m, a.per_model)  # its per-mode counts too: the generator follows those
    if a.n_human is not None:
        plan["n_human"] = a.n_human
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir.chmod(0o700)  # rows.jsonl is the period's plaintext answer key until `detector_cli.py assemble`
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=1))
    pricing = ModelPricing(cache_path=var_dir() / "openrouter_prices.json")
    restored = None
    if (out_dir / "rows.jsonl.enc").exists():  # assembled before: those rows count (and go to the pod) too
        restored = builder_rows(out_dir, load_or_create_key(var_dir() / "keys" / "detector_period.key"))
    have: dict[str, int] = {}
    if restored is not None or (out_dir / "rows.jsonl").exists():  # a resumed build pays only for the rest
        for line in (restored if restored is not None else (out_dir / "rows.jsonl").read_text()).splitlines():
            try:
                k = json.loads(line).get("model_name") or "human"
            except ValueError:
                continue
            have[k] = have.get(k, 0) + 1
    rest = {**plan, "models": [{**m, "n": max(0, m["n"] - have.get(m["name"], 0))} for m in plan["models"]]}
    est = estimate_remote_usd(rest, {m: pricing.per_token(m) for m in allowed_remote(plan)}, completion_tokens=900)
    print(f"plan: {plan['n_human']} human, " + ", ".join(f"{m['name']}={m['n']}" for m in plan["models"]))
    # the pod draws its Pile documents uniformly from whole shards chosen by the seed, never a shard's head
    print(f"Pile: {plan['pile_shards']} whole shards (~{plan['pile_shards'] * 11.15:.0f} GB download on the pod)")
    print(f"OpenRouter estimate ${sum(est.values()):.2f} (run cap ${a.max_usd:.2f}, "
          f"{or_line} room ${led.remaining(or_line):.2f}); {lium_line} room ${led.remaining(lium_line):.2f}")  # fmt: skip
    if sum(est.values()) > a.max_usd:
        print("estimate above the run cap: refusing")
        return 1

    client = LiumClient(s.lium_api_key, led, owner_lium_registry(), enabled=a.yes,
                        auto_topup=s.lium_auto_topup, floor_hours=s.lium_balance_floor_hours, max_price_per_hour=a.max_price,
                        max_hours=a.max_hours, prefix=OWNER_POD_PREFIX)  # fmt: skip
    client.service = lium_line  # the owner pays the pod: its rent books to the build line, not the pool
    # --gpu is a comma-separated preference list: every match of the first, then of the next, ...
    exs, ranked = client.executors(), []
    for g in a.gpu.split(","):
        ranked += [e for e in rank_executors(exs, a.max_price, gpus=(g.strip(),)) if e not in ranked]
    bad = {x.strip() for x in a.exclude_executor.split(",") if x.strip()}
    ranked = [e for e in ranked if str(e.get("id")) not in bad]
    if not a.allow_untrusted:  # the pod writes the period's whole gold: only vetted hosts, when listed
        ranked = trusted_only(ranked, a.state_dir)
    if not ranked:
        print("no suitable executor (trusted_executors.json of the state dir, when present, limits the hosts; "
              "--allow-untrusted to ignore it)")
        return 1
    ex = ranked[0]
    print("executor:", ex["machine_name"], ex["price_per_gpu"], "$/h")
    if not a.yes:
        print("dry run (no --yes): nothing rented")
        return 0
    if restored is not None:  # the pod resumes from the plaintext rows; only a real build writes them back
        write_private(out_dir / "rows.jsonl", restored)
    print("guard:", client.check_can_rent(float(ex["price_per_gpu"]), a.max_hours))

    proxy = None
    if allowed_remote(plan):
        orc = OpenRouter(s.openrouter_api_key, led, pricing=pricing, log_path=out_dir / "openrouter.jsonl")
        orc.service = or_line  # the owner pays the texts: every call books to the build line, not the pool
        proxy = Proxy(orc, allowed_remote(plan), a.max_usd)
        local_port = free_port()
        srv = serve(proxy, local_port)
    key = Path(a.ssh_key)
    pod = None
    for ex in ranked[:6]:  # a refused rent created nothing: the next executor (a node may rent whole only)
        try:
            pod = client.rent(ex, purpose=f"detper-{a.period}"[:20],
                              ssh_public_key=Path(str(key) + ".pub").read_text().strip(), max_hours=a.max_hours,
                              template_id=TEMPLATE_DIND)  # fmt: skip
            break
        except RentRefused as e:
            print("rent refused on", ex["machine_name"], str(e)[:160], flush=True)
    if pod is None:
        if proxy:
            srv.shutdown()
        print("no executor rented")
        return 1
    print("rented:", ex["machine_name"], ex["price_per_gpu"], "$/h", "executor", ex.get("id"), flush=True)
    tun = None
    sess = None
    t0 = time.time()
    try:
        deadline = time.time() + 900
        while time.time() < deadline:
            live = next((p for p in client.pods() if p["id"] == pod.pod_id), None)
            if live and live.get("status") == "RUNNING" and live.get("ssh_connect_cmd"):
                break
            time.sleep(10)
        else:
            raise RuntimeError("pod not ready in 15 min")
        sess = PodSession(*_ssh_target(live), key)
        time.sleep(10)
        print(
            "pod",
            pod.name,
            "free on /work:",
            sess.run(WORKDIR_SETUP, timeout=300).stdout.strip()[-20:],
            flush=True,
        )
        sess.run("mkdir -p /work/repo", timeout=60)
        sess.put(repo_tar(out_dir / "repo.tar.gz"), "/work/repo.tar.gz")
        sess.put(SETUP_SH, "/work/setup.sh")
        sess.put(out_dir / "plan.json", "/work/plan.json")
        if (out_dir / "rows.jsonl").exists():  # a resumed build: the generator counts these and makes only the rest
            sess.put(out_dir / "rows.jsonl", "/work/rows.jsonl", timeout=1800)
            print("resuming from", sum(1 for _ in (out_dir / "rows.jsonl").open()), "rows", flush=True)
        with_ollama = int(any(m["backend"] == "ollama" for m in plan["models"]))
        r = sess.run(f"cd /work && tar -xzf repo.tar.gz -C repo && bash setup.sh {with_ollama} > setup.log 2>&1; "
                     "tail -30 setup.log", timeout=3600)  # fmt: skip
        if "SETUP_OK" not in r.stdout:
            raise RuntimeError(f"setup failed: {r.stdout[-1500:]}")
        print(f"setup done in {time.time() - t0:.0f} s", flush=True)
        if proxy:
            tun = tunnel(sess, local_port)
        launch = ("#!/bin/bash\ncd /work/repo\nexport OLLAMA_MODELS=/work/ollama\n"
                  "/work/venv/bin/python -m detection.validator.period_generator --plan /work/plan.json "
                  "--out /work/rows.jsonl > /work/gen.log 2>&1\necho $? > /work/DONE\n")
        (out_dir / "launch.sh").write_text(launch)
        sess.put(out_dir / "launch.sh", "/work/launch.sh")
        # nothing of the job may keep the ssh session's descriptors: a plain backgrounded script, all fds closed
        sess.run("nohup setsid bash /work/launch.sh </dev/null >/dev/null 2>&1 &", timeout=60)
        total = plan["n_human"] + sum(m["n"] for m in plan["models"])
        while True:
            time.sleep(60)
            if (
                proxy and tun.poll() is not None
            ):  # the tunnel dropped: reopen it (calls in flight are retried)
                tun = tunnel(sess, local_port)
            st = sess.run("cat /work/DONE 2>/dev/null; wc -l < /work/rows.jsonl 2>/dev/null; free -g | sed -n 2p; "
                          "echo cg $(cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.current "
                          "/sys/fs/cgroup/memory/memory.limit_in_bytes /sys/fs/cgroup/memory/memory.usage_in_bytes "
                          "2>/dev/null | tr '\\n' ' '); dmesg 2>/dev/null | grep -i kill | tail -1; "
                          "tail -c 200 /work/gen.log",
                          timeout=120)  # fmt: skip
            spent = proxy.stats()["spent_usd"] if proxy else 0
            print(f"[{(time.time() - t0) / 60:.0f} min] {st.stdout.strip()[:160]!r} of {total}; OpenRouter ${spent:.2f}",
                  flush=True)  # fmt: skip
            if sess.run("test -f /work/DONE", timeout=60).returncode == 0:
                break
            if time.time() - t0 > a.max_hours * 3600 - 900:
                print("out of pod time: fetching what there is")
                break
    finally:
        try:
            if tun:
                tun.terminate()
            if sess is not None:  # whatever ended the run (done, out of time, an interrupt): keep the rows so far
                # the jobs stop first: a pod at its memory limit answers too slowly to copy anything off it
                sess.run("pkill -f period_generator; pkill -f llama-server; true", timeout=60)
                for f in ("rows.jsonl", "rows.jsonl.report.json", "gen.log"):
                    tmp = out_dir / (f + ".fetch")
                    try:
                        sess.get(f"/work/{f}", tmp, timeout=900)
                        tmp.chmod(0o600)
                        old = out_dir / f
                        # never replace the rows with fewer (a pod that lost its file must not erase what we have)
                        if f != "rows.jsonl" or not old.exists() or tmp.stat().st_size >= old.stat().st_size:
                            tmp.replace(old)
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
                        print("could not fetch", f)
                    finally:  # a partial or smaller copy: plaintext rows that nothing would ever remove
                        tmp.unlink(missing_ok=True)
        except BaseException as e:  # a second interrupt or a dead ssh: the pod is deleted all the same
            print("fetch interrupted:", type(e).__name__)
        finally:
            client.delete(pod.pod_id)
            print(f"pod deleted after {(time.time() - t0) / 60:.0f} min")
            if proxy:
                (out_dir / "proxy_stats.json").write_text(json.dumps(proxy.stats(), indent=1))
                srv.shutdown()
                print("OpenRouter:", json.dumps(proxy.stats())[:2000])
            spent = {k: round(v["spent"] - spent0.get(k, 0.0), 4) for k, v in led.summary().items()
                     if k in (or_line, lium_line)}  # fmt: skip
            (out_dir / "build_spend.json").write_text(json.dumps({"period": a.period, "paid_by": "owner",
                                                                  "spent_usd": spent}, indent=1))  # fmt: skip
            print("build spend (owner's lines, outside the miners' pool):", spent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
