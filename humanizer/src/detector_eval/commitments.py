"""Commit-reveal of a detector period's build seed (detector-spec DD-17), checkable by anyone.

The humanizer's scheme (D-57, ``humanizer_eval/period``), for the period builder:

1. **commit** (before the build): a 32-byte secret, kept encrypted (``secret.enc``); ``commitment.json``
   holds ``c = sha256(secret)``, a future block ``B`` and the sha256 of the period config (models, counts,
   mix). A notary remark puts them on chain before ``B``:

       sn32-detector/1 {"commitment":"<c>","config_sha256":"...","kind":"commitment","netuid":32,
                        "period":"d2","seed_block":B}      (one line)

2. **build** (once ``B`` is final): ``seed = subseed(sha256(secret || blockhash(B)), "detector-build")``. We
   knew the secret but not ``B``'s hash when we committed, so the seed could not be chosen. The seed decides
   the plan (``make_plan``), the Pile shards and documents, the generator's draws and the shuffle of
   ``assemble``. It stays secret until the reveal: ``B``'s hash is public, the secret is not.

3. **manifest** (after assembly, before the first evaluation): a second remark fixes the texts and the
   answers (``items_sha256``, ``gold_sha256`` of ``manifest.json``). The intake serves no period that lacks
   it (``is_notarized``; ``detector_intake_server.py`` in prod).

4. **reveal** (after the period closes): the secret, the builder's rows, the texts and the answers, the plan,
   the config and the evaluations, with ``files.json``. ``verify_reveal`` recomputes from that folder alone:
   the commitment, the seed, the plan, the shards, ``assemble`` (same texts and answers bit for bit), and,
   with
   a chain node, the seed block's hash and both remarks (commitment before ``B``, manifest before the first
   evaluation). ``scripts/verify_detector_period.py`` runs it.

The LLM texts themselves are not reproducible bit for bit (sampling on a GPU); the seed proves that the
choice of shards, documents, models, modes and order was not picked by hand, the manifest remark that the
texts were fixed before any detector saw them.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from humanizer_eval.period.crypto import decrypt_at_rest, encrypt_at_rest, write_private
from humanizer_eval.period.notary import block_time, find_remark, ss58_pubkey
from humanizer_eval.period.seed import commitment, derive_seed, make_secret, subseed, verify_commitment

PREFIX = "sn32-detector/1 "
SEED_LABEL = "detector-build"
MIN_LEAD_BLOCKS = 50  # B at least this far ahead of the commitment (~10 min)
FINALITY_BLOCKS = 12  # the build starts once B is this deep under the finalized head
NOTARY_MARGIN_BLOCKS = 10  # the commitment remark must land this far before B


class NotReady(RuntimeError):
    """The seed block is not final yet (or a remark is missing): try again later."""


def config_sha256(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def remark_text(kind: str, **fields: Any) -> str:
    return PREFIX + json.dumps({"kind": kind, **fields}, sort_keys=True, separators=(",", ":"))


def commitment_text(rec: dict[str, Any]) -> str:
    return remark_text(
        "commitment",
        netuid=int(rec["netuid"]),
        period=rec["period_id"],
        commitment=rec["commitment"],
        seed_block=int(rec["seed_block"]),
        config_sha256=rec["config_sha256"],
    )


def manifest_text(rec: dict[str, Any], manifest: dict[str, Any]) -> str:
    return remark_text(
        "manifest",
        netuid=int(rec["netuid"]),
        period=rec["period_id"],
        block_hash=rec["block_hash"],
        n_texts=int(manifest["n_texts"]),
        items_sha256=manifest["items_sha256"],
        gold_sha256=manifest["gold_sha256"],
    )


def seed_of(secret: bytes, block_hash: str) -> int:
    """The build seed (63 bits): the plan's ``seed``."""
    return subseed(derive_seed(secret, block_hash), SEED_LABEL)


def _path(pdir: Path) -> Path:
    return Path(pdir) / "commitment.json"


def load(pdir: Path) -> dict[str, Any] | None:
    p = _path(pdir)
    return json.loads(p.read_text()) if p.exists() else None


def _save(pdir: Path, rec: dict[str, Any]) -> None:
    p = _path(pdir)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(p)


def secret_of(pdir: Path, key: bytes) -> bytes:
    return decrypt_at_rest(key, (Path(pdir) / "secret.enc").read_bytes())


def commit(
    pdir: Path,
    key: bytes,
    chain: Any,
    notary: Any,
    cfg: dict[str, Any],
    *,
    netuid: int = 32,
    lead_blocks: int = MIN_LEAD_BLOCKS,
    now: float | None = None,
) -> dict[str, Any]:
    """Draw the period's secret and commit to it (and to the config) on chain, before a future block ``B``.
    ``notary`` None: a dev period with no remark (the prod intake will not serve it)."""
    pdir = Path(pdir)
    old = load(pdir)
    if old and (old.get("notary_commitment") or old.get("block_hash")):
        raise RuntimeError(f"{pdir.name} is committed already (seed block {old['seed_block']})")
    if (pdir / "rows.jsonl").exists() or (pdir / "rows.jsonl.enc").exists():
        raise RuntimeError(f"{pdir.name} has builder rows: a committed period is built from scratch")
    pdir.mkdir(parents=True, exist_ok=True)
    pdir.chmod(0o700)
    secret = make_secret()
    write_private(pdir / "secret.enc", encrypt_at_rest(key, secret))
    (pdir / "config.json").write_text(json.dumps(cfg, indent=1))  # the committed config, revealed as is
    head = int(chain.head())
    rec = {
        "period_id": pdir.name,
        "netuid": int(netuid),
        "commitment": commitment(secret),
        "seed_block": head + max(int(lead_blocks), MIN_LEAD_BLOCKS),
        "committed_block": head,
        "committed_at": time.time() if now is None else now,
        "config_sha256": config_sha256(cfg),
        "seed_label": SEED_LABEL,
    }
    _save(pdir, rec)
    if notary is not None:
        text = commitment_text(rec)
        receipt = notary.post(text)
        if int(receipt["block"]) >= rec["seed_block"]:
            rec["notary_commitment_late"] = {**receipt, "text": text}
            _save(pdir, rec)
            raise RuntimeError(
                f"the commitment landed in block {receipt['block']}, not before the seed block "
                f"{rec['seed_block']}: commit again"
            )
        rec["notary_commitment"] = {**receipt, "text": text}
        _save(pdir, rec)
    return rec


def build_seed(
    pdir: Path, key: bytes, chain: Any, cfg: dict[str, Any], *, require_notary: bool = True
) -> tuple[int, str]:
    """The build seed and ``B``'s hash, once ``B`` is final; the config must be the committed one."""
    rec = load(pdir)
    if rec is None:
        raise RuntimeError(f"{Path(pdir).name} has no commitment: run `detector_period.py commit` first")
    if require_notary and not rec.get("notary_commitment"):
        raise RuntimeError(f"{rec['period_id']}: the commitment is not on chain (no notary remark)")
    if config_sha256(cfg) != rec["config_sha256"]:
        raise RuntimeError("configs/detector_period.json changed since the commitment: commit a new period")
    head = int(chain.head())
    left = int(rec["seed_block"]) + FINALITY_BLOCKS - head
    if left > 0:
        raise NotReady(
            f"seed block {rec['seed_block']} is not final yet: {left} blocks (~{left * 12 // 60 + 1} min)"
        )
    bh = str(chain.block_hash(int(rec["seed_block"]))).removeprefix("0x")
    if rec.get("block_hash") not in (None, bh):
        raise RuntimeError(f"{rec['period_id']}: the seed block's hash changed ({rec['block_hash']} != {bh})")
    if rec.get("block_hash") is None:
        rec["block_hash"] = bh
        _save(pdir, rec)
    return seed_of(secret_of(pdir, key), bh), bh


def stamp_manifest(pdir: Path) -> dict[str, Any]:
    """The commitment's public fields into ``manifest.json`` (after ``assemble``)."""
    rec = load(pdir)
    p = Path(pdir) / "manifest.json"
    m = json.loads(p.read_text())
    if rec is not None:
        m.update({k: rec.get(k) for k in ("commitment", "seed_block", "block_hash", "config_sha256")})
        p.write_text(json.dumps(m, indent=1))
    return m


def notarize_manifest(pdir: Path, notary: Any) -> dict[str, Any]:
    """The second remark: the texts and the answers fixed (their sha256), after ``B``. Idempotent."""
    rec = load(pdir)
    if rec is None or not rec.get("block_hash"):
        raise RuntimeError(f"{Path(pdir).name}: not built from a commitment")
    m = stamp_manifest(pdir)
    text = manifest_text(rec, m)
    done = rec.get("notary_manifest")
    if done and done.get("text") == text:
        return rec
    if done:
        raise RuntimeError(f"{rec['period_id']}: another manifest was notarized already; the period is fixed")
    if (Path(pdir) / "rows.jsonl").exists():  # builder rows added since the last assemble (or never assembled)
        raise RuntimeError(f"{rec['period_id']}: rows.jsonl is there: run `detector_cli.py assemble` first "
                           "(the manifest must name the texts of every builder row)")  # fmt: skip
    receipt = notary.post(text)
    if int(receipt["block"]) <= int(rec["seed_block"]):
        raise RuntimeError(f"manifest remark in block {receipt['block']}, not after the seed block")
    rec["notary_manifest"] = {**receipt, "text": text}
    _save(pdir, rec)
    return rec


def fixed_reason(pdir: Path) -> str | None:
    """Why the period's rows and texts can no longer change (its manifest notarized, served or revealed),
    or None: a build or an assemble on it would make texts that no longer match what is fixed."""
    from .context import REVEALED, SERVED

    pdir = Path(pdir)
    rec = load(pdir)
    if rec is not None and rec.get("notary_manifest"):
        return "its manifest is notarized"
    if (pdir / REVEALED).exists():
        return "it is revealed"
    if (pdir / SERVED).exists():
        return "it has been served"
    return None


def is_notarized(pdir: Path) -> bool:
    """Both remarks are recorded and the manifest remark names this period's texts and answers."""
    rec = load(pdir)
    mp = Path(pdir) / "manifest.json"
    if not rec or not rec.get("notary_commitment") or not rec.get("notary_manifest") or not mp.exists():
        return False
    return rec["notary_manifest"].get("text") == manifest_text(rec, json.loads(mp.read_text()))


def public(rec: dict[str, Any]) -> dict[str, Any]:
    """What ``/v1/detector/periods`` shows of a commitment (never the secret)."""
    keep = (
        "period_id",
        "netuid",
        "commitment",
        "seed_block",
        "committed_block",
        "committed_at",
        "config_sha256",
        "seed_label",
        "block_hash",
        "notary_commitment",
        "notary_manifest",
    )
    return {k: rec[k] for k in keep if k in rec}


# --- the reveal ------------------------------------------------------------------------------------------
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_reveal(
    pdir: Path,
    key: bytes,
    out: Path,
    *,
    rows_text: str,
    items: bytes,
    gold: bytes,
    evaluations: list[dict[str, Any]],
    code_commit: str | None = None,
) -> dict[str, Any]:
    """Everything ``verify_reveal`` needs, in one public folder (replaced if it exists)."""
    pdir, out = Path(pdir), Path(out)
    rec = load(pdir)
    if rec is None:
        raise RuntimeError(f"{pdir.name}: no commitment to reveal")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "commitment.json").write_text(json.dumps(public(rec), indent=1))
    (out / "secret.hex").write_text(secret_of(pdir, key).hex() + "\n")
    shutil.copy(pdir / "manifest.json", out / "manifest.json")
    shutil.copy(pdir / "plan.json", out / "plan.json")
    shutil.copy(pdir / "config.json", out / "config.json")
    (out / "rows.jsonl").write_text(rows_text)
    (out / "items.jsonl").write_bytes(items)
    (out / "gold.jsonl").write_bytes(gold)
    (out / "evaluations.json").write_text(json.dumps(evaluations, indent=1, default=str))
    (out / "evaluator.json").write_text(json.dumps({"code_commit": code_commit}, indent=1))
    files = {p.name: _sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    (out / "files.json").write_text(json.dumps(files, indent=1))
    return {"period_id": pdir.name, "files": len(files), "evaluations": len(evaluations)}


def verify_reveal(root: Path, *, chain: Any = None, notary_address: str | None = None) -> dict[str, Any]:
    """Recompute a revealed period from its folder alone; ``chain`` (an archive node) adds the chain part."""
    from detector_eval.period import _jsonl, assemble
    from detector_eval.plan import make_plan, set_count

    root = Path(root)
    ok: list[str] = []
    bad: list[str] = []

    def check(cond: bool, what: str) -> bool:
        (ok if cond else bad).append(what)
        return bool(cond)

    def read(name: str) -> Any:
        return json.loads((root / name).read_text())

    files = read("files.json")
    for name, sha in files.items():
        p = root / name
        check(p.is_file() and _sha(p) == sha, f"{name}: sha256 as in files.json")
    rec, man, plan, cfg = (
        read("commitment.json"),
        read("manifest.json"),
        read("plan.json"),
        read("config.json"),
    )
    pid = rec["period_id"]
    secret = bytes.fromhex((root / "secret.hex").read_text().strip())
    check(verify_commitment(rec["commitment"], secret), "H(secret) equals the commitment")
    check(config_sha256(cfg) == rec["config_sha256"], "config.json is the committed config")
    bh = rec.get("block_hash") or ""
    if chain is not None:
        check(
            str(chain.block_hash(int(rec["seed_block"]))).removeprefix("0x") == bh,
            f"block {rec['seed_block']} has the hash the seed was made with",
        )
    seed = seed_of(secret, bh)
    check(
        plan.get("seed") == seed, f"the plan's seed is H(secret || blockhash({rec['seed_block']})) -> {seed}"
    )
    ov = plan.get("overrides") or {}
    check(
        not any(ov.get(k) for k in ("models", "per_model")) and ov.get("n_human") is None
        and ov.get("n_texts") in (None, cfg.get("n_texts"))
        and sorted(ov.get("backends") or ("ollama", "remote")) == ["ollama", "remote"],
        "the counts, models and backends are the committed config's (no build-time overrides)",
    )
    want = make_plan(
        cfg,
        seed=seed,
        n_texts=ov.get("n_texts"),
        backends=tuple(ov.get("backends") or ("ollama", "remote")),
        proxy=plan.get("proxy"),
    )
    if ov.get("models"):
        want["models"] = [m for m in want["models"] if m["name"] in set(ov["models"])]
    if ov.get("per_model"):
        for m in want["models"]:
            set_count(m, ov["per_model"])
    if ov.get("n_human") is not None:
        want["n_human"] = ov["n_human"]
    keep = ("n_human", "models", "pile_shards", "in_the_middle_frac", "seed")
    check(
        {k: want.get(k) for k in keep} == {k: plan.get(k) for k in keep},
        "the plan (models, counts, modes, shards) follows from the config and the seed",
    )
    shards = _shard_names(seed, int(plan.get("pile_shards", 2)))
    if shards:
        ok.append(f"Pile shards drawn by the seed: {', '.join(shards)}")
    rows = [json.loads(x) for x in (root / "rows.jsonl").read_text().split("\n") if x.strip()]
    tiers = {m["name"]: t for t, v in cfg.get("proprietary_tiers", {}).items() for m in v["models"]}
    items, gold, m2 = assemble(rows, seed=seed, period_id=pid, tiers=tiers)
    check(
        _jsonl(items) == (root / "items.jsonl").read_bytes(), "assemble(rows, seed) gives the published texts"
    )
    check(
        _jsonl(gold) == (root / "gold.jsonl").read_bytes(), "assemble(rows, seed) gives the published answers"
    )
    check(
        m2["items_sha256"] == man["items_sha256"] and m2["gold_sha256"] == man["gold_sha256"],
        "the texts and answers are those of manifest.json",
    )
    planned = {m["name"]: m["n"] for m in plan["models"]}
    made: dict[str, int] = {}
    for r in rows:
        k = r.get("model_name") or "human"
        made[k] = made.get(k, 0) + 1
    over = {k: v for k, v in made.items() if k != "human" and v > planned.get(k, 0)}
    check(not over and made.get("human", 0) <= plan["n_human"], "no model made more texts than planned")
    if chain is not None:
        _verify_chain(rec, man, read("evaluations.json"), chain, notary_address, check)
    return {"period_id": pid, "ok": not bad, "checks": ok, "failures": bad, "seed": seed}


def _shard_names(seed: int, n: int) -> list[str] | None:
    """``detection/validator/pile_shards.shard_names`` (standard library only), loaded by path: the
    ``detection`` package itself pulls in the validator's dependencies."""
    import importlib.util

    p = Path(__file__).resolve().parents[3] / "detection" / "validator" / "pile_shards.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location("_sn32_pile_shards", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return list(mod.shard_names(seed, n))


def _verify_chain(rec, man, evaluations, chain, notary_address, check) -> None:
    nc, nm = rec.get("notary_commitment"), rec.get("notary_manifest")
    if not check(bool(nc and nm), "both remarks recorded (commitment and manifest)"):
        return
    signer = nc["signer_pubkey"].removeprefix("0x")
    if notary_address is not None:
        check(ss58_pubkey(notary_address) == signer, f"remarks signed by {notary_address}")
    check(nm["signer_pubkey"].removeprefix("0x") == signer, "both remarks have the same signer")
    ct = commitment_text(rec)
    check(
        nc["text"] == ct and find_remark(chain, int(nc["block"]), ct, signer) is not None,
        f"commitment on chain in block {nc['block']}",
    )
    check(
        int(nc["block"]) < int(rec["seed_block"]),
        f"commitment block {nc['block']} < seed block {rec['seed_block']}",
    )
    mt = manifest_text(rec, man)
    check(
        nm["text"] == mt and find_remark(chain, int(nm["block"]), mt, signer) is not None,
        f"manifest (texts and answers) on chain in block {nm['block']}",
    )
    check(int(nm["block"]) > int(rec["seed_block"]), f"manifest block {nm['block']} after the seed block")
    starts = [float(e["started_at"]) for e in evaluations if e.get("started_at")]
    if starts:
        check(
            block_time(chain, int(nm["block"])) < min(starts), "manifest on chain before the first evaluation"
        )
