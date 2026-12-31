"""Ways to get a submission's outputs on the period inputs.

* ``LiumRunner`` -- production: a fresh Lium pod per submission, hardened inner container (D-60..D-62).
* ``ReplayRunner`` -- outputs saved earlier (pilot submissions, re-scoring after a pause); no pod.
* ``LocalHarnessRunner`` -- tests and development only: runs ``harness/run.py`` on this machine with NO
  isolation, so only for bundles we wrote ourselves.

Status of a run: ``ok`` (outputs, possibly partial), ``miner_error`` (the bundle could not run; the miner
pays for the pod time used) or ``infra_error`` (our side failed; the hold is released).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from humanizer_eval.runner.bundle import BundleError, inspect_bundle

HARNESS_RUN = Path(__file__).resolve().parents[3] / "harness" / "run.py"


@dataclass
class Submission:
    submission_id: str
    hotkey: str
    bundle: Path | None = None  # local .tar (inspected here, uploaded to the pod)
    bundle_url: str | None = None  # https URL the pod downloads ...
    bundle_sha256: str | None = None  # ... and checks against this hash
    bundle_bytes: int | None = None  # the archive's size (Hub metadata): a pod without room for it is dropped
    name: str = ""
    reg_block: int | None = None  # registration block of the hotkey (kept on the king entry, D-66)

    def __post_init__(self) -> None:
        if not self.submission_id or any(c in self.submission_id for c in "/\\. "):
            raise ValueError("submission_id must be a plain token")
        if self.bundle_url and not self.bundle_sha256:
            raise ValueError("bundle_url needs bundle_sha256")


@dataclass
class RunOutput:
    status: str  # "ok" | "miner_error" | "infra_error"
    outputs: dict[str, str]
    pod_seconds: float = 0.0
    reason: str = ""  # short, our wording only (never text produced by the miner's code)
    meta: dict[str, Any] = field(default_factory=dict)  # harness meta: private, may hold miner text
    cost_usd: float | None = None  # what the pod cost the owner


class Runner(Protocol):
    def run(self, sub: Submission, items: list[dict[str, Any]], seed: int, workdir: Path) -> RunOutput: ...


class ReplayRunner:
    """Outputs produced earlier: a mapping id -> text or a list aligned with the items."""

    def __init__(self, outputs: Mapping[str, str] | Sequence[str], pod_seconds: float = 0.0):
        self.outputs = outputs
        self.pod_seconds = pod_seconds

    def run(self, sub: Submission, items: list[dict[str, Any]], seed: int, workdir: Path) -> RunOutput:
        if isinstance(self.outputs, Mapping):
            outs = {it["id"]: self.outputs[it["id"]] for it in items if it["id"] in self.outputs}
        else:
            if len(self.outputs) != len(items):
                raise ValueError("replayed outputs are not aligned with the period items")
            outs = {it["id"]: o for it, o in zip(items, self.outputs, strict=True) if isinstance(o, str)}
        return RunOutput("ok", outs, self.pod_seconds, meta={"replay": True})


class PrefilledRunner:
    """Outputs already known for some items (``prefill``: id -> text, e.g. the king's outputs on the items a
    rebuilt period inherited, period/inherit.py); ``inner`` runs the bundle on the other items only."""

    def __init__(self, prefill: Mapping[str, str], inner: Runner):
        self.prefill = dict(prefill)
        self.inner = inner

    def run(self, sub: Submission, items: list[dict[str, Any]], seed: int, workdir: Path) -> RunOutput:
        known = {it["id"]: self.prefill[it["id"]] for it in items if it["id"] in self.prefill}
        rest = [it for it in items if it["id"] not in known]
        if not rest:
            return RunOutput("ok", known, 0.0, meta={"replay": True, "prefilled": len(known)})
        r = self.inner.run(sub, rest, seed, workdir)
        return RunOutput(r.status, {**known, **r.outputs}, r.pod_seconds, r.reason,
                         {**r.meta, "prefilled": len(known)}, r.cost_usd)  # fmt: skip


class LocalHarnessRunner:
    """Development only: ``harness/run.py`` on this host, the bundle given as an unpacked directory."""

    def __init__(self, bundle_dir: Path, time_limit_s: int = 120):
        self.bundle_dir = Path(bundle_dir)
        self.time_limit_s = time_limit_s

    def run(self, sub: Submission, items: list[dict[str, Any]], seed: int, workdir: Path) -> RunOutput:
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "in", Path(tmp) / "out"
            inp.mkdir()
            (inp / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
            env = {
                **os.environ,
                "HUMEVAL_SUB": str(self.bundle_dir),
                "HUMEVAL_IN": str(inp),
                "HUMEVAL_OUT": str(out),
                "HUMEVAL_SEED": str(seed),
                "HUMEVAL_TIME_LIMIT": str(self.time_limit_s),
                "HUMEVAL_SITE": str(Path(tmp) / "site"),
            }
            subprocess.run(
                [sys.executable, str(HARNESS_RUN)],
                env=env,
                check=True,
                timeout=self.time_limit_s + 60,
                capture_output=True,
            )
            meta = json.loads((out / "meta.json").read_text())
            outs = {}
            for line in (out / "outputs.jsonl").read_text().splitlines():
                row = json.loads(line)
                outs[row["id"]] = row["text"]
        failed = bool(meta.get("errors"))
        status = "miner_error" if failed and not any(outs.values()) else "ok"
        return RunOutput(
            status, outs, round(time.time() - t0, 2), "entrypoint failed" if failed else "", meta
        )


def _usable(e: dict[str, Any], max_price: float, min_reliability: float) -> bool:
    return (
        e.get("tier") == "secure"
        and float(e.get("price_per_gpu", 1e9)) <= max_price
        and (e.get("reliability_score") or 0) >= min_reliability
        and e.get("available_gpu_count", 0) >= 1
        and not e.get("frequent_rent_failures")
        and e.get("disk_health_ok", True) is not False
        and _one_gpu_rentable(e)
    )


def _one_gpu_rentable(e: dict[str, Any]) -> bool:
    """A single GPU can be rented: Lium rents a multi-GPU node with GPU profiling counters on whole only,
    and some nodes set a minimum GPU count (both refuse a 1-GPU rent, seen 2026-11-26)."""
    if (e.get("min_gpu_count_for_rental") or 1) > 1:
        return False
    return not (e.get("ncu_profiling_enabled") and (e.get("gpu_count") or 1) > 1)


#: the GPU models an evaluation runs on, in order of preference: an H100 80GB HBM3 (SXM) when one GPU of it
#: can be rented, else an H200 (as fast or faster, 141 GB). Never the slower H100 PCIe: with one time limit
#: for everyone a run near the limit must not depend on which variant it drew. On 2026-11-26 every secure
#: HBM3 node rented whole only (8 GPUs), so H200 is the fallback that keeps evaluations running.
EVAL_MACHINES = ("NVIDIA H100 80GB HBM3", "NVIDIA H200", "NVIDIA H200 NVL")  # NVL: owner, 2026-12-29
EVAL_MACHINE = EVAL_MACHINES[0]


def rank_executors(
    executors: list[dict[str, Any]],
    max_price: float,
    gpus: tuple[str, ...] = ("H100",),
    min_reliability: float = 90,
    exact: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Usable executors whose name has one of ``gpus`` (or, with ``exact``, is exactly one of those
    machine names): single-GPU nodes first (a multi-GPU node may rent whole only), then by price."""

    def match(name: str) -> bool:
        return name in exact if exact is not None else any(g in name for g in gpus)

    ok = [e for e in executors if match(e.get("machine_name", "")) and _usable(e, max_price, min_reliability)]
    pref = {m: i for i, m in enumerate(exact or ())}  # with exact: the order given is the preference
    return sorted(ok, key=lambda e: (pref.get(e.get("machine_name", ""), 0), e.get("gpu_count", 1) != 1,
                                     float(e["price_per_gpu"])))  # fmt: skip


#: GPU types asked of Lium's spec pick (its gpu_type filter); the machine it picks must be in EVAL_MACHINES
SPEC_GPU_TYPES = ("H100", "H200")
#: pods whose disk proved too small: tried for room at most this many per attempt (each costs a few cents)
MAX_DISK_PROBES = 8
#: how long an executor's small pod disk is remembered (it is the executor's volume, not a passing state)
DISK_SEEN_TTL_S = 24 * 3600


class LiumRunner:
    """One fresh pod per submission; the pod never holds keys or secrets (D-62).

    A refused rent (node taken, node rents whole only) is retried on the next ranked executor, up to
    ``rent_attempts``; any failure after the pod exists is final for this attempt, and that executor is not
    used again for the submission (``failed_executors.json`` next to the run dir): its one retry runs
    elsewhere (owner, 2026-12-18).
    """

    def __init__(
        self,
        client: Any,  # runner.lium.LiumClient
        ssh_key: Path,
        *,
        max_price: float = 4.5,  # secure H100 HBM3 $3.5-3.75, H200 $4.2-4.25 on 2026-11-26
        time_limit_s: int = 3600,
        max_hours: int = 4,  # setup + inspect/unpack + 60 min + grace + slack (job deadline); billed as used
        rank: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
        rent_attempts: int = 3,
        gpus: bool = True,
        harness_dir: Path | None = None,
    ):
        self.client = client
        self.ssh_key = Path(ssh_key)
        self.max_price = max_price
        self.time_limit_s = time_limit_s
        self.max_hours = max_hours
        self.rank = rank or (lambda ex: rank_executors(ex, self.max_price, exact=EVAL_MACHINES))
        self.rent_attempts = rent_attempts
        self._disk_seen: dict[str, tuple[int, float]] = {}  # executor id -> (free bytes its pod had, when)
        self.gpus = gpus
        self.harness_dir = harness_dir  # None: the humanizer's harness

    def _spec_picks(self, need: int, bad: Sequence[str]) -> list[dict[str, Any]]:
        """Executors Lium picks for one GPU of each type with at least ``need`` bytes of pod disk (dry runs),
        kept when they are machines we evaluate on, under our price, and not failed for this submission."""
        pick = getattr(self.client, "spec_pick", None)
        if pick is None:
            return []
        try:
            from humanizer_eval.runner.evaluate import TEMPLATE_DIND

            pub = Path(str(self.ssh_key) + ".pub").read_text().strip()
        except OSError:
            return []
        out: list[dict[str, Any]] = []
        for gpu in SPEC_GPU_TYPES:
            gb = math.ceil(need / 1e9) + 1
            ex = pick(gpu, min_disk_gb=gb, max_price=self.max_price, hours=self.max_hours,
                      ssh_public_key=pub, template_id=TEMPLATE_DIND)  # fmt: skip
            if not ex or ex.get("machine_name") not in EVAL_MACHINES or ex.get("id") in bad:
                continue
            dup = any(e["id"] == ex["id"] for e in out)
            if float(ex.get("price_per_gpu", 1e9)) <= self.max_price and not dup:
                out.append(ex)
        pref = {m: i for i, m in enumerate(EVAL_MACHINES)}
        return sorted(out, key=lambda e: (pref.get(e["machine_name"], 9), float(e["price_per_gpu"])))

    def run(self, sub: Submission, items: list[dict[str, Any]], seed: int, workdir: Path) -> RunOutput:
        from humanizer_eval.runner.evaluate import DISK_SMALL, bundle_is_gzip, disk_needed, run_pod_job

        if sub.bundle is not None:
            try:
                inspect_bundle(sub.bundle)
            except (BundleError, OSError) as e:
                return RunOutput("miner_error", {}, 0.0, f"invalid bundle: {e}")
        try:
            ranked = self.rank(self.client.executors())
        except Exception as e:
            return RunOutput("infra_error", {}, 0.0, f"executor list failed: {type(e).__name__}")
        if not ranked:
            return RunOutput("infra_error", {}, 0.0, "no suitable executor")
        bad_file = Path(workdir).parent / "failed_executors.json"
        bad: list[str] = []
        with contextlib.suppress(Exception):
            bad = list(json.loads(bad_file.read_text()))
        ranked = [ex for ex in ranked if ex.get("id") not in bad]
        if not ranked:
            why = "no suitable executor (the others failed this submission)"
            return RunOutput("infra_error", {}, 0.0, why)
        tried: list[dict[str, Any]] = []
        size = sub.bundle.stat().st_size if sub.bundle is not None else sub.bundle_bytes
        need = disk_needed(size, stored=sub.bundle is not None,
                           gzip=bundle_is_gzip(sub.bundle, sub.bundle_url) if size else True)  # fmt: skip
        # executors whose pod disk was seen too small for this need recently: not rented again for it
        now = time.time()
        known_small = {i for i, (free, ts) in self._disk_seen.items()
                       if need and free < need and now - ts < DISK_SEEN_TTL_S}  # fmt: skip
        ranked = [ex for ex in ranked if ex.get("id") not in known_small] or ranked
        # the nodes Lium itself picks for a pod with that much disk (a dry run per GPU type: nothing rented)
        # go first; the ranked list stays the fallback when Lium has none or picks a machine we do not use
        picks = self._spec_picks(need, bad) if need else []
        if picks:
            ids = {p["id"] for p in picks}
            ranked = picks + [ex for ex in ranked if ex.get("id") not in ids]
        rents, probes = 0, 0
        r, ex = None, ranked[0]
        for ex in ranked:
            # a pod too small for the bundle costs cents (deleted after the disk check) and is not an attempt:
            # every ranked executor may be tried for room, at most MAX_DISK_PROBES of them
            if rents >= self.rent_attempts or probes >= MAX_DISK_PROBES:
                break
            r = run_pod_job(
                items,
                client=self.client,
                executor=ex,
                ssh_key=self.ssh_key,
                workdir=workdir,
                purpose=f"eval-{sub.submission_id}"[:20],
                bundle=sub.bundle,
                bundle_url=sub.bundle_url,
                bundle_sha256=sub.bundle_sha256,
                need_bytes=need,
                bundle_bytes=size,
                seed=seed,
                time_limit_s=self.time_limit_s,
                max_hours=self.max_hours,
                gpus=self.gpus,
                **({"harness_dir": self.harness_dir} if self.harness_dir else {}),
            )
            tried.append({"executor": ex.get("id"), "status": r.status, "reason": r.reason[:300]})
            # a refused rent, or a pod whose disk cannot hold the bundle (deleted at once): the next executor
            moved_on = ("rent failed", "rent refused", DISK_SMALL)
            if not (r.status == "infra_error" and r.reason.startswith(moved_on)):
                break
            if r.reason.startswith(DISK_SMALL):
                probes += 1
                m = re.search(r"(\d+) GB free", r.reason)
                if m and ex.get("id"):
                    self._disk_seen[ex["id"]] = (int(m.group(1)) << 30, time.time())
            else:
                rents += 1
        reason = r.reason
        if r.status == "infra_error" and not r.reason.startswith(moved_on) and ex.get("id"):
            with contextlib.suppress(Exception):  # the pod existed and failed: its retry runs elsewhere
                bad_file.parent.mkdir(parents=True, exist_ok=True)
                bad_file.write_text(json.dumps([*bad, ex["id"]]))
        if reason.startswith("rent refused") and any(t["reason"].startswith("rent failed") for t in tried):
            reason = "rent failed (an earlier executor's rent may have been billed); " + reason
        meta = {
            **r.meta,
            "executor": ex.get("machine_name"),
            "price_per_hour": ex.get("price_per_gpu"),
            "pod": r.pod,
            "pod_timings": r.timings,
            "attempts": tried,
        }
        # the miner pays the pod time of the run that happened, not our refused rents
        return RunOutput(r.status, r.outputs, r.seconds, reason, meta, r.cost_usd)
