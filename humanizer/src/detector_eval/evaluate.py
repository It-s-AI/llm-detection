"""Evaluate one detector bundle on a period (detector-spec DD-20..DD-34).

The run itself is the humanizer's (``LiumRunner``: a fresh pod, the hardened inner container, no network)
with the detector harness (``harness_detector/``); ``LocalRunner`` runs the harness as a plain process for
tests. The result: the score (the validator's reward over all words), its parts, how many texts had no
valid answer, and the same numbers per tier / generation mode / model (for us: where a detector is weak).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from detector_eval.metric import components, word_table
from humanizer_eval.evaluation.runners import RunOutput, Submission

HARNESS_DIR = Path(__file__).resolve().parents[2] / "harness_detector"
# DD-21: 38 minutes in total: about 5 minutes to start and load the model plus 0.2 s per text
# of a 10,000-text period
TIME_LIMIT_S = 38 * 60


class LocalRunner:
    """The detector harness as a local process (no container, no GPU): for tests and tiny bundles."""

    def __init__(self, time_limit_s: int = TIME_LIMIT_S):
        self.time_limit_s = time_limit_s

    def run(self, sub: Submission, items: list[dict[str, Any]], seed: int, workdir: Path) -> RunOutput:
        workdir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=workdir) as td:
            d = Path(td)
            (d / "sub").mkdir()
            (d / "in").mkdir()
            with tarfile.open(sub.bundle) as t:
                t.extractall(d / "sub", filter="data")
            (d / "in" / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
            env = {**os.environ, "HUMEVAL_SUB": str(d / "sub"), "HUMEVAL_IN": str(d / "in"),
                   "HUMEVAL_OUT": str(d / "out"), "HUMEVAL_SEED": str(seed),
                   "HUMEVAL_TIME_LIMIT": str(self.time_limit_s), "HUMEVAL_SITE": str(d / "site")}  # fmt: skip
            subprocess.run([sys.executable, str(HARNESS_DIR / "run.py")], env=env, check=True,
                           timeout=self.time_limit_s + 600)  # fmt: skip
            outputs = {}
            for line in (d / "out" / "outputs.jsonl").read_text().splitlines():
                row = json.loads(line)
                outputs[row["id"]] = row["text"]
            meta = json.loads((d / "out" / "meta.json").read_text())
        status = "miner_error" if meta.get("errors") and not any(outputs.values()) else "ok"
        return RunOutput(
            status, outputs, meta.get("seconds", 0.0), "entrypoint failed" if meta.get("errors") else "", meta
        )


# the owner's own pods (period builds, king-baseline / test evals): their own registry and pod-name prefix, so
# neither intake's sweep at start (it deletes every pod of its registry and adopts live pods with its prefix)
# deletes a running build, and those pods never take an intake's rent slots
OWNER_POD_PREFIX = "humdbld-"


def owner_lium_registry():
    from humanizer_eval.paths import var_dir
    from humanizer_eval.runner.lium import Registry

    return Registry(var_dir() / "detector-build" / "lium_registry.json")


def detector_state_dir(state_dir: Path | str | None = None) -> Path:
    """The detector instance's state (default <var>/detector-intake): its own ledger and pool live there."""
    from humanizer_eval.paths import var_dir

    return Path(state_dir) if state_dir else var_dir() / "detector-intake"


def load_trusted_executors(path: Path) -> set[str]:
    """``<state>/trusted_executors.json``: a JSON list of Lium executor ids the owner vetted (optional)."""
    try:
        data = json.loads(Path(path).read_text())
    except FileNotFoundError:
        return set()
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        raise SystemExit(f"{path}: give a JSON list of executor ids")
    return set(data)


def trusted_only(ranked: list[dict[str, Any]], state_dir: Path | str | None) -> list[dict[str, Any]]:
    """``ranked`` kept to the executors of ``<state>/trusted_executors.json`` when that list exists (every pod
    that sees a period's texts or gold: evaluations, king re-runs, owner evals and period builds)."""
    trusted = load_trusted_executors(detector_state_dir(state_dir) / "trusted_executors.json")
    return [e for e in ranked if str(e.get("id")) in trusted] if trusted else ranked


#: the period builds' own spend lines (owner 2026-12-18): the owner pays a period's data, never the miners'
#: money, so these services are not in the dynamic pool (``PoolLimit.services``) and are reported apart
#: (``detector_cli.py spend``). Prod: their caps are inf; each build is bounded by its --max-usd (the proxy)
#: and --max-hours x --max-price (the rent's reservation)
BUILD_SERVICES = {"openrouter": "detector_build_openrouter", "lium": "detector_build_lium"}


def spend_report(led) -> dict[str, Any]:
    """The detector ledger by line: the miners' dynamic pool (its services, what miners paid in and the room)
    and the owner's period builds, apart."""
    summ = led.summary()
    pool = getattr(led, "pool", None)
    pool_services = tuple(pool.services) if pool is not None else ("openrouter", "lium")
    build = {k: v for k, v in summ.items() if k in BUILD_SERVICES.values()}
    total = round(sum(v["spent"] + v["reserved"] for v in build.values()), 4)
    out: dict[str, Any] = {
        "detector_build": {**build, "total_usd": total},
        "miners_pool": {k: v for k, v in summ.items() if k in pool_services},
    }
    if pool is not None:
        out["miners_pool"]["paid_in_usd"] = pool.paid_in_usd()
        out["miners_pool"]["allowance_usd"] = pool.allowance_usd()
    return out


def detector_ledger(settings, state_dir: Path | str | None = None):
    """The detector instance's spend ledger: its own file and its own dynamic pool (this instance's spend
    against this instance's miners' payments), never the humanizer's. The intake, the period builds and the
    owner's evals all book here; the builds on their own lines (``BUILD_SERVICES``), outside the pool."""
    from humanizer_eval.budget import open_ledger

    state = detector_state_dir(state_dir)
    state.mkdir(parents=True, exist_ok=True)
    return open_ledger(settings, billing_db=state / "billing.sqlite", path=state / "spend.sqlite")


def lium_runner(client, ssh_key: Path, **kw):
    from humanizer_eval.evaluation.runners import LiumRunner

    return LiumRunner(client, ssh_key, harness_dir=HARNESS_DIR, **kw)


def breakdown(
    ids: list[str], gold: dict[str, dict[str, Any]], outputs: dict[str, str], key: str
) -> dict[str, Any]:
    """The score on each group of texts (by ``key`` of the gold: tier, mode, model). Human texts are added
    to every AI group, so each group's AP and F1 mean something (AI words of the group vs all human words)."""
    human = [i for i in ids if not gold[i]["label"]]
    groups: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        if gold[i]["label"]:
            groups[str(gold[i].get(key))].append(i)
    out = {}
    for g, gi in sorted(groups.items()):
        sub = gi + human
        c = components(word_table(sub, {i: gold[i]["labels"] for i in sub}, outputs))
        out[g] = {"n_texts": len(gi), **{k: round(v, 4) for k, v in c.items()}}
    return out


def score_outputs(
    items: list[dict[str, Any]], gold: dict[str, dict[str, Any]], outputs: dict[str, str]
) -> dict[str, Any]:
    ids = [it["id"] for it in items]
    table = word_table(ids, {i: gold[i]["labels"] for i in ids}, outputs)
    return {
        **{k: round(v, 6) for k, v in components(table).items()},
        "n_texts": len(ids),
        "missing": table.missing,
        "by_tier": breakdown(ids, gold, outputs, "tier"),
        "by_mode": breakdown(ids, gold, outputs, "mode"),
        "by_model": breakdown(ids, gold, outputs, "model"),
    }
