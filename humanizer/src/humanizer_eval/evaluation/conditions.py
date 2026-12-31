"""Identical scoring conditions for the king and every challenger (owner's requirement 2026-11-21).

A crown decision compares two runs. They must be judged and scored under exactly the same conditions,
even when an asymmetry would be unlikely or would favour nobody on average:

* **Scoring fingerprint.** A hash of everything that turns outputs into levels and scores: the source of
  the gates, the evaluation step, the metric, the bootstrap, the crown test and the detector clients,
  the gate configuration (judges, their pinned providers, thresholds), the detector set with each
  client's request configuration, and the crown parameters. The king's run carries the fingerprint it
  was scored under; if it differs from the current one, the king is rescored from his saved outputs
  before any challenger is compared with him (``intake/worker.py``), and the pipeline refuses to
  compare runs with different fingerprints.
* **Detector models.** A vendor can change its model silently, between periods (then cached scores of
  H come from the old model) or in the middle of a period. H, the king and every challenger must be
  scored by the same model. Every scored text is checked by the model version the vendor reports (GPTZero,
  Pangram). On top of that, for every detector and every language of H, the two texts of H in that language
  whose scores are closest to 0.5 (where a model change shows) are canaries: when the period is loaded
  they are scored again without the cache and must match H's stored scores, and before each evaluation
  they are scored again and must still match. Any difference pauses the evaluations
  (``ConditionsChanged``) until the owner rescores H and the king (``scripts/rescore_period.py``); a
  problem found when the period is loaded does the same (the server stays up, nothing is evaluated).
  ``canary_tol`` absorbs the vendor's own noise only.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PKG = Path(__file__).resolve().parents[1]
#: the modules that turn a run's outputs into levels, scores and a crown decision
SCORING_MODULES = (
    "gates/judges.py",
    "gates/meaning.py",
    "gates/normalize.py",
    "lang.py",
    "evaluation/pipeline.py",
    "evaluation/conditions.py",
    "scoring/metric.py",
    "scoring/bootstrap.py",
    "scoring/crown.py",
    "detectors/base.py",
    "detectors/vendors.py",
    "llm/openrouter.py",
)
CANARIES_PER_DETECTOR = 2
#: the paid vendors return exactly the same score for the same text (difference 0, checked live 2026-11-21);
#: a GPU-served model such as It's AI jitters around 1e-5. A model change moves mid-range texts far more.
CANARY_TOL = 1e-3
#: GPTZero answers the same text with one of two close values (two backends?): 0.3892 / 0.3964 on a
#: mid-range H text, measured on the production key 2026-11-25; a model change moves such texts much more
CANARY_TOL_BY_DETECTOR = {"gptzero": 0.02, "winston": 0.005}  # Winston: odd answers within 0.0044 seen
#: Winston AI (version 5.2) mostly answers a text with the same score, but about one call in ten is another
#: value (8 of 82 calls on p2 H texts, production key, 2026-11-28; most within 0.005, two 0.035 and 0.14
#: off): its canaries are the median of 5 calls, a difference is confirmed by 5 more calls before it counts
#: (a model change moves every answer, an odd answer is outvoted), and a canary is only a text whose single
#: stored H score agrees with that median (an odd stored answer is skipped, never a hold)
#: Originality.ai (model-5.0) answers a text the same way almost always: on a fixed 40-text panel 17 of 520
#: answers were off (2026-11-28..30), mostly by 0.01, but once 8 of 40 in one run by up to 0.07, all back
#: 30 s later: median of 3 calls, a difference confirmed by 3 more calls a minute later (out of the burst)
#: GPTZero (2026-11-04-base) has two backends that answer the same text with different values, about half
#: the calls each, independently per text: 30 calls on the p2 canaries 2026-12-03 gave 0.5992 / 0.6062 on
#: one and 0.3178 / 0.2496 on the other (the 0.0682 "move" that held the queue 2026-11-27 and 2026-12-02).
#: A median of a 50/50 mix is a coin toss, so a GPTZero canary passes when ANY of 5 calls gives its stored
#: value (a model change moves every answer); a miss is confirmed by 5 more (P(false hold) ~ 2^-10 per text)
CANARY_REPEATS = {"winston": 5, "originality": 3, "gptzero": 5}
CANARY_MATCH_ANY = frozenset({"gptzero"})
CANARY_CONFIRM_DELAY_S = {"originality": 60.0}
#: candidates tried per repeated detector to find ``CANARIES_PER_DETECTOR`` agreeing ones: most must agree
CANARY_CANDIDATES = 6


def canary_tol(name: str) -> float:
    return CANARY_TOL_BY_DETECTOR.get(name, CANARY_TOL)


def scoring_fingerprint(
    gates_cfg: Mapping[str, Any], detectors: Mapping[str, Any], crown_kw: Mapping[str, Any]
) -> str:
    h = hashlib.sha256()
    for m in SCORING_MODULES:
        h.update(m.encode())
        h.update((PKG / m).read_bytes())
    h.update(json.dumps(gates_cfg, sort_keys=True, default=str).encode())
    dets = {n: getattr(d, "config", None) or type(d).__name__ for n, d in sorted(detectors.items())}
    h.update(json.dumps(dets, sort_keys=True).encode())
    h.update(json.dumps(dict(crown_kw), sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def versions(results: Sequence[Any]) -> list[str]:
    """Model versions reported in detector results (sorted, distinct; empty if the vendor reports none)."""
    return sorted({r.version for r in results if getattr(r, "ok", True) and r.version})


def versions_by_lang(results: Sequence[Any], langs: Sequence[str]) -> dict[str, list[str]]:
    """``versions`` per language of the texts: a vendor may route each language to its own model (GPTZero:
    ``...-base`` for English, ``...-multilingual`` for Arabic), which is not a model change."""
    by: dict[str, list[Any]] = {}
    for r, lang in zip(results, langs, strict=True):
        by.setdefault(lang or "en", []).append(r)
    return {lang: versions(rs) for lang, rs in sorted(by.items())}


class CanaryUnavailable(RuntimeError):
    """A canary got no answer (the detector is down): an outage, never a model change."""


def _score_texts(det: Any, texts: Sequence[str], tries: int = 3) -> list[float]:
    res = det.score(list(texts))
    for _ in range(tries - 1):  # like the H texts: a passing outage is asked again
        bad = [i for i, r in enumerate(res) if not r.ok]
        if not bad:
            break
        for i, r in zip(bad, det.score([texts[i] for i in bad]), strict=True):
            res[i] = r
    bad = [r for r in res if not r.ok]
    if bad:
        raise CanaryUnavailable(f"{getattr(det, 'name', '?')}: canary not scored ({bad[0].error})")
    return [float(r.score) for r in res]


def _median(col: Sequence[float]) -> float:
    c = sorted(col)
    return c[(len(c) - 1) // 2]


def _canary_runs(name: str, det: Any, texts: Sequence[str], n: int | None = None) -> list[list[float]]:
    """``n`` (default ``CANARY_REPEATS[name]``, 1) uncached calls per text: one list of answers per text."""
    runs = [_score_texts(det, texts) for _ in range(n or CANARY_REPEATS.get(name, 1))]
    return [list(col) for col in zip(*runs, strict=True)]


def _gap(name: str, answers: Sequence[float], want: float) -> float:
    """How far a canary's answers now are from its stored score: the median's distance, or for a vendor
    with several backends (``CANARY_MATCH_ANY``) the nearest answer's."""
    if name in CANARY_MATCH_ANY:
        return min(abs(a - want) for a in answers)
    return abs(_median(answers) - want)


def _canary_score(name: str, answers: Sequence[float], want: float) -> float:
    """The score kept for a canary: the median, or the answer nearest H's stored one (CANARY_MATCH_ANY)."""
    if name in CANARY_MATCH_ANY:
        return min(answers, key=lambda a: abs(a - want))
    return _median(answers)


def pick_canaries(texts: Sequence[str], scores: Sequence[float], k: int = CANARIES_PER_DETECTOR) -> list[int]:
    """Indices of the ``k`` texts whose scores are closest to 0.5 (saturated 0 or 1 hide a model change)."""
    order = sorted(range(len(texts)), key=lambda i: (scores[i] in (0.0, 1.0), abs(scores[i] - 0.5)))
    return order[:k]


def take_baseline(
    human_versions: Mapping[str, Sequence[str]],
    watch: Mapping[str, Any] | None,
    human_texts: Sequence[str] = (),
    human_scores: Mapping[str, Sequence[float]] | None = None,
    human_langs: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The detector models H was scored by: their versions, and canaries (texts of H scored again now,
    without the cache, which must match H's stored scores). ``watch`` holds the same detectors uncached.

    Canaries are picked per language of H (``human_langs``, default all English): ``CANARIES_PER_DETECTOR``
    per (detector, language), since a vendor can change its non-English model or routing alone (design 08).
    An English-only H gets exactly the canaries it got before."""
    out: dict[str, Any] = {}
    langs = list(human_langs) if human_langs is not None else ["en"] * len(human_texts)
    if len(langs) != len(human_texts):
        raise ValueError("human_langs must name the language of every human text")
    groups: dict[str, list[int]] = {}
    for i, lang in enumerate(langs):
        groups.setdefault(lang or "en", []).append(i)
    for name, vers in sorted(human_versions.items()):
        # per language (a dict) when the caller knows the texts' languages: one model per language
        per_lang = vers if isinstance(vers, Mapping) else {"": vers}
        for lang, vs in per_lang.items():
            if len(set(vs)) > 1:
                where = f" ({lang})" if lang else ""
                raise RuntimeError(
                    f"{name}: the human reference set{where} was scored across a model change {sorted(vs)}"
                )
        vers = sorted({v for vs in per_lang.values() for v in vs})
        entry: dict[str, Any] = {"versions": vers}
        hs = (human_scores or {}).get(name)
        if watch is not None and name in watch and human_texts and hs is not None:
            k = CANARIES_PER_DETECTOR
            repeated = name in CANARY_REPEATS
            # per language: candidates among that language's texts (indices into H), one batch of calls
            n_pick = CANARY_CANDIDATES if repeated else k
            per = [
                [g[j] for j in pick_canaries([human_texts[i] for i in g], [hs[i] for i in g], n_pick)]
                for _, g in sorted(groups.items(), key=lambda kv: (kv[0] != "en", kv[0]))
            ]
            idx = [i for p in per for i in p]
            runs = _canary_runs(name, watch[name], [human_texts[i] for i in idx])
            fresh = [_canary_score(name, r, float(hs[i])) for r, i in zip(runs, idx, strict=True)]
            use: list[int] = []
            start = 0
            for p in per:
                js = list(range(start, start + len(p)))
                start += len(p)
                agree = [j for j in js if _gap(name, runs[j], float(hs[idx[j]])) <= canary_tol(name)]
                # a repeated detector: a stored H answer can be the odd one; a stale H (older model)
                # moves most
                if (repeated and 2 * len(agree) <= len(js)) or (not repeated and len(agree) < len(js)):
                    stale = max(abs(fresh[j] - float(hs[idx[j]])) for j in js)
                    raise RuntimeError(
                        f"{name}: H's stored scores differ from the vendor's current model by {stale:.4g} "
                        "(cached from an older model?): rescore with scripts/rescore_period.py"
                    )
                use += agree[:k] if repeated else js
            entry["canary"] = {"texts": [human_texts[idx[j]] for j in use], "scores": [fresh[j] for j in use]}
        out[name] = entry
    return out


def check(baseline: Mapping[str, Any] | None, watch: Mapping[str, Any] | None,
          seen: Mapping[str, Sequence[str]] | None = None) -> list[str]:  # fmt: skip
    """Differences from the period's detector models: versions ``seen`` in this run's results, and the
    canaries re-scored now (uncached). An empty list means the conditions are the period's."""
    if not baseline:
        return []
    if baseline.get("_problem"):  # found when the period was loaded: nothing is compared until rescored
        return [str(baseline["_problem"])]
    problems: list[str] = []
    for name, b in baseline.items():
        got = sorted(set((seen or {}).get(name, ())))
        if b.get("versions") and got and set(got) - set(b["versions"]):  # a run may see one language only
            problems.append(f"{name}: model version {got} differs from the period's {b['versions']}")
        if b.get("canary") and watch is not None and name in watch:
            texts, want = b["canary"]["texts"], b["canary"]["scores"]
            runs = _canary_runs(name, watch[name], texts)
            diff = max((_gap(name, r, y) for r, y in zip(runs, want, strict=True)), default=0.0)
            if diff > canary_tol(name) and name in CANARY_REPEATS:  # confirm: an odd answer is outvoted
                time.sleep(CANARY_CONFIRM_DELAY_S.get(name, 0.0))
                more = _canary_runs(name, watch[name], texts)
                runs = [r + m for r, m in zip(runs, more, strict=True)]
                diff = max((_gap(name, r, y) for r, y in zip(runs, want, strict=True)), default=0.0)
            if diff > canary_tol(name):
                problems.append(
                    f"{name}: canary scores moved by {diff:.4g} since the period's human texts were scored"
                )
    return problems
