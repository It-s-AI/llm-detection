"""Does a 70B-class detector fit the detector competition's evaluation window? (v5, 2026-12-17)

Rents one pod of the evaluation's GPU (H100 HBM3, else an A100 80GB for a conservative bound) through the
guarded Lium client (the ledger's Lium cap applies), installs vLLM, downloads a public 4-bit 70B model and
times per-token log-probs (what a perplexity-style per-word detector computes) over public text of the
period's size. The pod is deleted in ``finally`` whatever happens. Prints download, load and scoring times.

    python scripts/bench_detector_70b.py --yes [--gpu A100] [--model Qwen/Qwen2.5-72B-Instruct-AWQ]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from humanizer_eval.budget import open_ledger
from humanizer_eval.config import get_settings
from humanizer_eval.evaluation.runners import EVAL_MACHINES, rank_executors
from humanizer_eval.paths import var_dir
from humanizer_eval.runner.evaluate import TEMPLATE_DIND, WORKDIR_SETUP, PodSession, _ssh_target
from humanizer_eval.runner.lium import LiumClient, Registry, RentRefused

POD_PY = Path(__file__).resolve().parent / "bench_detector_70b_pod.py"
PERIOD_TEXTS, PERIOD_WORDS = 9967, 1_445_319  # period full1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-72B-Instruct-AWQ")
    ap.add_argument("--gpu", default="", help="machine-name substring instead of the evaluation's H100/H200")
    ap.add_argument("--max-price", type=float, default=2.9)
    ap.add_argument("--max-hours", type=int, default=2)
    ap.add_argument("--frac", type=float, default=0.25, help="share of the period's volume to score")
    ap.add_argument("--max-scoring-s", type=float, default=1800)
    ap.add_argument("--ssh-key", default=str(Path.home() / ".ssh" / "lium_sn124"))
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    out_dir = var_dir() / "bench70b"
    out_dir.mkdir(parents=True, exist_ok=True)

    s = get_settings()
    led = open_ledger(s)
    client = LiumClient(s.lium_api_key, led, Registry(var_dir() / "lium" / "registry.json"), enabled=a.yes,
                        floor_hours=s.lium_balance_floor_hours, max_price_per_hour=a.max_price,
                        max_hours=a.max_hours)  # fmt: skip
    exs = client.executors()
    if a.gpu:
        ranked = rank_executors(exs, a.max_price, gpus=(a.gpu,))
    else:
        ranked = rank_executors(exs, a.max_price, exact=EVAL_MACHINES)
    print("Lium room", round(led.remaining("lium"), 2), "candidates",
          [(e["machine_name"], e["price_per_gpu"]) for e in ranked[:4]], flush=True)  # fmt: skip
    if not ranked or not a.yes:
        print("nothing rented")
        return 1
    key = Path(a.ssh_key)
    pod = ex = None
    for ex in ranked[:4]:
        try:
            pod = client.rent(ex, purpose="bench70b", ssh_public_key=Path(str(key) + ".pub").read_text().strip(),
                              max_hours=a.max_hours, template_id=TEMPLATE_DIND)  # fmt: skip
            break
        except RentRefused as e:
            print("rent refused", ex["machine_name"], str(e)[:120], flush=True)
    if pod is None:
        print("no executor rented")
        return 1
    res: dict = {"gpu": ex["machine_name"], "price_per_hour": ex["price_per_gpu"], "model": a.model}
    t0 = time.time()
    sess = None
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
        res["work_free_bytes"] = sess.run(WORKDIR_SETUP, timeout=300).stdout.strip()[-20:]
        res["disk"] = sess.run("df -h /work / | tail -2; nvidia-smi -L", timeout=60).stdout.strip()
        print(res, flush=True)
        sess.put(POD_PY, "/work/bench.py")

        def step(name, script, timeout):
            t = time.time()
            r = sess.run(script, timeout=timeout)
            res[name + "_s"] = round(time.time() - t, 1)
            print(name, res[name + "_s"], "s", r.stdout[-600:], r.stderr[-600:], flush=True)
            if r.returncode != 0:
                raise RuntimeError(f"{name} failed")
            return r

        step("install", "set -e; cd /work; (command -v uv || pip install -q uv) >/dev/null 2>&1; "
             "export PATH=$HOME/.local/bin:$PATH; uv venv -q -p 3.11 /work/v; "
             "VIRTUAL_ENV=/work/v uv pip install -q vllm datasets 'huggingface_hub[hf_transfer]' 2>&1 | tail -3; "
             "/work/v/bin/python -c 'import vllm; print(vllm.__version__)'", 2400)  # fmt: skip
        step("model_download", f"set -e; cd /work; HF_HUB_ENABLE_HF_TRANSFER=1 /work/v/bin/hf download {a.model} "
             "--local-dir /work/m >/work/dl.log 2>&1 || HF_HUB_ENABLE_HF_TRANSFER=1 "
             f"/work/v/bin/huggingface-cli download {a.model} --local-dir /work/m >>/work/dl.log 2>&1; "
             "du -sb /work/m | cut -f1", 3600)  # fmt: skip
        n = int(PERIOD_TEXTS * a.frac)
        wpt = round(PERIOD_WORDS / PERIOD_TEXTS)
        r = step("bench", f"cd /work; /work/v/bin/python bench.py /work/m {n} {wpt} {a.max_scoring_s} "
                 "> bench.log 2>&1; tail -5 bench.log", int(a.max_scoring_s) + 2400)  # fmt: skip
        _ = r
        res["model_bytes"] = sess.run("du -sb /work/m | cut -f1", timeout=120).stdout.strip()
    except BaseException as e:
        res["error"] = f"{type(e).__name__}: {e}"[:500]
        print("error:", res["error"], flush=True)
    finally:
        try:
            if sess is not None:
                g = subprocess.run(["scp", "-i", str(key), "-P", sess.port, *sess.opts, f"{sess.host}:/work/bench.log",
                                    str(out_dir / "bench.log")], capture_output=True, timeout=300)  # fmt: skip
                if g.returncode == 0:
                    lines = (out_dir / "bench.log").read_text(errors="replace").splitlines()
                    last = [x for x in lines if x.startswith(("RESULT ", "PARTIAL "))]
                    if last:
                        res.update(json.loads(last[-1].split(" ", 1)[1]))
        except BaseException as e:
            print("fetch failed:", type(e).__name__, flush=True)
        client.delete(pod.pod_id)
        res["pod_minutes"] = round((time.time() - t0) / 60, 1)
        res["pod_cost_usd"] = round(res["pod_minutes"] / 60 * float(ex["price_per_gpu"]), 2)
        print("pod deleted after", res["pod_minutes"], "min", flush=True)
        (out_dir / "result.json").write_text(json.dumps(res, indent=1))
        print("RESULT", json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
