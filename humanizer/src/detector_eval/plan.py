"""The generation plan of a period: how many texts each model writes (``configs/detector_period.json``).

``make_plan`` turns the config into the plan ``detection/validator/period_generator.py`` runs: the human
count, and per model its backend, its count, its request extras and how many of its texts are made in
each mode. Counts are split by largest remainder, so they always add up to the total.

Modes (owner 2026-12-17, the validator's intent): of all texts ``mode_mix`` = 25% human, 25% pure AI
(``ai``: the model's continuation alone) and 50% mixed: ``human_then_ai`` (the human prompt, then the
continuation) and ``in_the_middle`` (a human text whose middle the model rewrote), the latter only for the
models that can (``in_the_middle``) and at ``in_the_middle_of_mixed`` of their mixed texts. The validator
draws the mode at random per text; a period pins the counts, so its mix is exact.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "detector_period.json"


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    return json.loads(Path(path or CONFIG).read_text())


def _split(total: int, weights: list[float]) -> list[int]:
    """Largest-remainder split of ``total`` by ``weights`` (sums to ``total`` exactly)."""
    if total <= 0 or not weights:
        return [0] * len(weights)
    s = sum(weights)
    raw = [total * w / s for w in weights]
    out = [math.floor(r) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: (out[i] - raw[i], i))[: total - sum(out)]:
        out[i] += 1
    return out


def make_plan(cfg: dict[str, Any], *, seed: int, n_texts: int | None = None,
              proxy: str = "http://127.0.0.1:8765", backends: tuple[str, ...] = ("ollama", "remote")
              ) -> dict[str, Any]:  # fmt: skip
    n = int(n_texts if n_texts is not None else cfg["n_texts"])
    n_human = round(n * cfg["human_share"])
    n_ai = n - n_human
    n_os, n_prop = _split(n_ai, [cfg["ai_split"]["open_source"], cfg["ai_split"]["proprietary"]])
    models: list[dict[str, Any]] = []
    if "ollama" in backends:
        os_models = cfg["open_source"]
        for m, k in zip(os_models, _split(n_os, [m.get("weight", 1) for m in os_models]), strict=True):
            models.append(
                {
                    "name": m["name"],
                    "backend": "ollama",
                    "n": k,
                    "in_the_middle": m.get("in_the_middle", False),
                }
            )
    if "remote" in backends:
        tiers = cfg["proprietary_tiers"]
        names = list(tiers)
        for tier, k_tier in zip(names, _split(n_prop, [tiers[t]["share"] for t in names]), strict=True):
            ms = tiers[tier]["models"]
            for m, k in zip(ms, _split(k_tier, [m.get("weight", 1) for m in ms]), strict=True):
                models.append({"name": m["name"], "backend": "remote", "n": k, "tier": tier,
                               "in_the_middle": m.get("in_the_middle", False), "extra": m.get("extra", {}),
                               "max_tokens": m.get("max_tokens", 3000),
                               "sampling": m.get("sampling", {})})  # fmt: skip
    models = [m for m in models if m["n"] > 0]
    mix = cfg.get("mode_mix")
    if mix:
        _assign_modes(models, n_pure=round(n * mix["ai"]), itm_of_mixed=float(cfg["in_the_middle_of_mixed"]))
    return {
        "seed": int(seed),
        "n_human": n_human,
        "in_the_middle_frac": cfg["in_the_middle_frac"],
        "pile_shards": int(cfg.get("pile_shards", 2)),  # whole Pile shards the pod downloads (~11 GB each)
        "proxy": proxy,
        "models": models,
    }


def _carry(targets: list[float]) -> list[int]:
    """Round each target so that every running sum is rounded too: the total is exact and each model is
    within one of its own target."""
    out, acc, done = [], 0.0, 0
    for t in targets:
        acc += t
        k = round(acc) - done
        out.append(k)
        done += k
    return out


def _assign_modes(models: list[dict[str, Any]], *, n_pure: int, itm_of_mixed: float) -> None:
    n_ai = sum(m["n"] for m in models)
    if n_ai <= 0:
        return
    n_pure = min(n_pure, n_ai)
    pure = _carry([m["n"] * n_pure / n_ai for m in models])
    mixed = [m["n"] - a for m, a in zip(models, pure, strict=True)]
    itm = _carry([k * itm_of_mixed if m.get("in_the_middle") else 0.0
                  for m, k in zip(models, mixed, strict=True)])  # fmt: skip
    for m, a, k, i in zip(models, pure, mixed, itm, strict=True):
        i = max(0, min(i, k))
        m["modes"] = {"ai": a, "human_then_ai": k - i, "in_the_middle": i}


def set_count(m: dict[str, Any], n: int) -> None:
    """A model's count changed (a ``--per-model`` pilot): its per-mode counts scaled to it, in the same
    proportions. The generator makes what ``modes`` says, not ``n``: unscaled, a pilot made the full plan."""
    m["n"] = int(n)
    modes = m.get("modes")
    if not modes:
        return
    keys = list(modes)
    total = sum(modes.values())
    if total <= 0:  # nothing to scale from: the generator's own per-text choice, ``n`` texts
        del m["modes"]
        return
    m["modes"] = dict(zip(keys, _carry([modes[k] * m["n"] / total for k in keys]), strict=True))


def allowed_remote(plan: dict[str, Any]) -> dict[str, int]:
    """What the proxy lets through: each remote model of the plan, with its ``max_tokens`` ceiling."""
    return {m["name"]: int(m.get("max_tokens", 3000)) for m in plan["models"] if m["backend"] == "remote"}


def estimate_remote_usd(
    plan: dict[str, Any],
    prices: dict[str, tuple[float, float]],
    *,
    prompt_tokens: int = 600,
    completion_tokens: int = 700,
) -> dict[str, float]:
    """Expected OpenRouter cost per remote model (``prices``: per-token in/out). An in-the-middle text costs
    two calls (summary, then the middle); ``completion_tokens`` includes any reasoning the model does."""
    out = {}
    for m in plan["models"]:
        if m["backend"] != "remote":
            continue
        p_in, p_out = prices[m["name"]]
        calls = 1 + plan["in_the_middle_frac"] if m.get("in_the_middle") else 1
        out[m["name"]] = m["n"] * calls * (prompt_tokens * p_in + completion_tokens * p_out)
    return out
