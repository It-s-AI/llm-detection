"""Detector competition (v5) operations on a period built by ``build_detector_period.py``.

    python scripts/detector_cli.py assemble --period d1 [--seed 123]   # default: the plan's (committed) seed
    python scripts/detector_cli.py eval --period d1 --bundle b.tar.gz --name const [--local | --yes]
    python scripts/detector_cli.py crown --period d1 --king const --challenger roberta-openai
    python scripts/detector_cli.py eval --period d1 --bundle var/bundles/random.tar.gz --name random --local
    python scripts/detector_cli.py king-baseline --period d1 [--run random] [--state-dir var/detector-intake]
    python scripts/detector_cli.py spend [--state-dir var/detector-intake]   # the pool and the builds, apart

Periods live in ``<var>/detector_periods/<period>/``: the builder's ``rows.jsonl``, then (``assemble``)
``items.enc``/``gold.enc`` (encrypted at rest with ``<var>/keys/detector_period.key``) and
``manifest.json``, the rows themselves encrypted to ``rows.jsonl.enc`` (the plaintext removed); ``eval`` writes ``runs/<name>/{outputs.json, result.json}`` (outputs encrypted too:
they are a miner's predictions on hidden data).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector_eval.crown import crown_test
from detector_eval.evaluate import TIME_LIMIT_S, LocalRunner, lium_runner, score_outputs
from detector_eval.metric import word_table
from detector_eval.period import assemble, builder_rows, load, write
from detector_eval.plan import load_config
from detector_eval.worker import scrub_workdir
from humanizer_eval.evaluation.runners import Submission
from humanizer_eval.paths import var_dir
from humanizer_eval.period.crypto import decrypt_at_rest, encrypt_at_rest, load_or_create_key, write_private


def _key() -> bytes:
    return load_or_create_key(var_dir() / "keys" / "detector_period.key")


def _pdir(p: str) -> Path:
    return var_dir() / "detector_periods" / p


def assemble_period(d: Path, seed: int, period_id: str, key: bytes) -> dict:
    """The builder's rows -> ``items.enc``/``gold.enc``/``manifest.json``. The plaintext ``rows.jsonl`` (texts,
    per-word labels, models: the whole answer key) is then encrypted to ``rows.jsonl.enc`` and removed, so
    no plaintext gold stays next to the encrypted period; a second assemble reads the encrypted copy, merged
    with the rows of a build resumed since (``builder_rows``). A leftover ``rows.jsonl.fetch`` goes too."""
    plain, enc = d / "rows.jsonl", d / "rows.jsonl.enc"
    text = builder_rows(d, key)
    rows = [json.loads(x) for x in text.split("\n") if x]
    # a committed period is assembled with the config it committed to (the reveal checks it against that)
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else load_config()
    tiers = {m["name"]: t for t, v in cfg["proprietary_tiers"].items() for m in v["models"]}
    items, gold, manifest = assemble(rows, seed=seed, period_id=period_id, tiers=tiers)
    write(d, items, gold, manifest, key)
    if plain.exists():
        write_private(enc, encrypt_at_rest(key, text.encode()))
        plain.unlink()
    for left in d.glob("*.fetch"):  # the builder's partial or smaller copies off the pod: plaintext rows too
        left.unlink()
    return manifest


def cmd_assemble(a) -> int:
    from detector_eval import commitments

    d = _pdir(a.period)
    fixed = commitments.fixed_reason(d)
    if fixed is not None:
        raise SystemExit(f"{a.period} is fixed ({fixed}): it is not assembled again")
    plan_seed = json.loads((d / "plan.json").read_text())["seed"] if (d / "plan.json").exists() else None
    seed = a.seed if a.seed is not None else plan_seed
    if seed is None:
        raise SystemExit("no plan.json: give --seed")
    rec = commitments.load(d)
    if rec is not None and seed != plan_seed:  # a committed period is shuffled with its committed seed only
        raise SystemExit(f"{a.period} is committed: its seed is the plan's ({plan_seed}), not {seed}")
    if rec is not None and rec.get("block_hash"):
        want = commitments.seed_of(commitments.secret_of(d, _key()), rec["block_hash"])
        if seed != want:
            raise SystemExit(f"{a.period} is committed: its seed is H(secret || blockhash) = {want}, "
                             f"the plan has {seed}")  # fmt: skip
    manifest = assemble_period(d, seed, a.period, _key())
    if rec is not None:
        manifest = commitments.stamp_manifest(d)
    print(json.dumps(manifest, indent=1))
    return 0


def cmd_eval(a) -> int:
    d = _pdir(a.period)
    items, gold = load(d, _key())
    run_dir = d / "runs" / a.name
    sub = Submission(
        submission_id=a.name.replace(".", "-"), hotkey="owner", bundle=Path(a.bundle), name=a.name
    )
    if a.local:
        runner = LocalRunner()
    else:
        from detector_eval.evaluate import (
            OWNER_POD_PREFIX,
            detector_ledger,
            owner_lium_registry,
            trusted_only,
        )
        from humanizer_eval.config import get_settings
        from humanizer_eval.evaluation.runners import EVAL_MACHINES, rank_executors
        from humanizer_eval.runner.lium import LiumClient

        s = get_settings()
        client = LiumClient(s.lium_api_key, detector_ledger(s, a.state_dir), owner_lium_registry(),
                            enabled=a.yes, auto_topup=s.lium_auto_topup, floor_hours=s.lium_balance_floor_hours, max_price_per_hour=a.max_price,
                            max_hours=a.max_hours, prefix=OWNER_POD_PREFIX)  # fmt: skip
        def rank(ex):
            if a.gpu:  # tests on a cheaper GPU; the competition itself runs on H100/H200 only (DD-21)
                ranked = rank_executors(ex, a.max_price, gpus=(a.gpu,))
            else:
                ranked = rank_executors(ex, a.max_price, exact=EVAL_MACHINES)
            # the pod sees the period's texts: only vetted hosts, when <state>/trusted_executors.json lists them
            return ranked if a.allow_untrusted else trusted_only(ranked, a.state_dir)

        kw = {"rank": rank}
        runner = lium_runner(client, Path(a.ssh_key), max_price=a.max_price, max_hours=a.max_hours,
                             time_limit_s=a.time_limit, **kw)  # fmt: skip
    run_dir.mkdir(parents=True, exist_ok=True)
    run_dir.chmod(0o700)
    try:
        r = runner.run(sub, items, seed=a.seed, workdir=run_dir / "work")
    finally:  # the period's texts and the plaintext answers: kept encrypted only (outputs.enc)
        scrub_workdir(run_dir / "work")
    write_private(run_dir / "outputs.enc", encrypt_at_rest(_key(), json.dumps(r.outputs).encode()))
    res = {"status": r.status, "reason": r.reason, "pod_seconds": r.pod_seconds, "cost_usd": r.cost_usd,
           "meta": {k: v for k, v in (r.meta or {}).items() if k in ("seconds", "n_items", "n_outputs", "n_invalid",
                                                                      "errors", "executor", "price_per_hour")}}  # fmt: skip
    if r.status == "ok" or r.outputs:
        res["score"] = score_outputs(items, gold, r.outputs)
    (run_dir / "result.json").write_text(json.dumps(res, indent=1))
    sc = res.get("score", {})
    print(json.dumps({k: res[k] for k in ("status", "reason", "pod_seconds", "cost_usd")}),
          {k: sc.get(k) for k in ("reward", "fp_score", "f1_score", "ap_score", "missing")})  # fmt: skip
    return 0


def cmd_crown(a) -> int:
    d = _pdir(a.period)
    items, gold = load(d, _key())
    ids = [it["id"] for it in items]
    labels = {i: gold[i]["labels"] for i in ids}

    def table(name):
        out = json.loads(decrypt_at_rest(_key(), (d / "runs" / name / "outputs.enc").read_bytes()))
        return word_table(ids, labels, out)

    v = crown_test(table(a.king), table(a.challenger), seed=a.seed, n_boot=a.n_boot, delta_min=a.delta_min)
    print(json.dumps(v.to_dict(), indent=1))
    return 0


def cmd_king_baseline(a) -> int:
    """The owner's baseline as the starting king of a period (DD-34): its stored run's answers become the
    king's answers the intake compares challengers with."""
    from detector_eval.context import load_period
    from detector_eval.kings import KingOutputs, KingRunOutputs
    from humanizer_eval.intake.worker import BASELINE_ID

    d = _pdir(a.period)
    ctx = load_period(d, _key())
    outs = json.loads(decrypt_at_rest(_key(), (d / "runs" / a.run / "outputs.enc").read_bytes()))
    from detector_eval.metric import parse_output

    # the harness writes a row for every text ("" when the answer is invalid): an answer must parse
    missing = [it["id"] for it in ctx.items
               if parse_output(outs.get(it["id"], ""), len(ctx.gold[it["id"]]["labels"])) is None]  # fmt: skip
    if missing:
        raise SystemExit(f"run {a.run} has no valid answer for {len(missing)} texts of {a.period}")
    res_path = d / "runs" / a.run / "result.json"
    status = json.loads(res_path.read_text()).get("status") if res_path.exists() else None
    if status != "ok":
        raise SystemExit(f"run {a.run} did not finish ok (status {status!r}): not a king's answers")
    state = Path(a.state_dir) if a.state_dir else var_dir() / "detector-intake"
    ko = KingRunOutputs(a.period, ctx.h_id, BASELINE_ID, "owner-baseline", outs)
    KingOutputs(state / "kings", _key()).save(ko)
    print(f"baseline {a.run} is the king's answers on {a.period} ({len(outs)} texts)")
    return 0


def cmd_spend(a) -> int:
    """The detector ledger by line: the miners' dynamic pool, and the owner's period builds apart."""
    from detector_eval.evaluate import detector_ledger, spend_report
    from humanizer_eval.config import get_settings

    print(json.dumps(spend_report(detector_ledger(get_settings(), a.state_dir)), indent=1, default=str))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("assemble")
    p.add_argument("--period", required=True)
    p.add_argument("--seed", type=int, default=None, help="default: the plan's seed (a committed period: only that)")
    p = sp.add_parser("eval")
    p.add_argument("--period", required=True)
    p.add_argument("--bundle", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--local", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--max-price", type=float, default=4.5)
    p.add_argument("--max-hours", type=int, default=3)
    p.add_argument("--time-limit", type=int, default=TIME_LIMIT_S)
    p.add_argument("--ssh-key", default=str(Path.home() / ".ssh" / "lium_sn124"))
    p.add_argument("--gpu", default="", help="tests only: a machine-name substring instead of H100/H200")
    p.add_argument("--state-dir", default=None, help="the detector instance's state: its ledger pays the pod")
    p.add_argument("--allow-untrusted", action="store_true",
                   help="ignore <state>/trusted_executors.json and rent any matching executor")
    p = sp.add_parser("crown")
    p.add_argument("--period", required=True)
    p.add_argument("--king", required=True)
    p.add_argument("--challenger", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--delta-min", type=float, default=0.005)
    p = sp.add_parser("king-baseline")
    p.add_argument("--period", required=True)
    p.add_argument("--run", default="random", help="a run made by `eval` on this period (default: the random baseline)")
    p.add_argument("--state-dir", default=None)
    p = sp.add_parser("spend")
    p.add_argument("--state-dir", default=None)
    a = ap.parse_args()
    cmds = {"assemble": cmd_assemble, "eval": cmd_eval, "crown": cmd_crown, "king-baseline": cmd_king_baseline,
            "spend": cmd_spend}  # fmt: skip
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
