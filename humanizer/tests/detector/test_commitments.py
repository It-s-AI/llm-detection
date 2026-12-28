"""DD-17: a detector period's seed is committed on chain before its seed block, its texts and answers before
the first evaluation, and the reveal recomputes all of it."""

import json

import pytest

from detector_eval import commitments as cm
from detector_eval.context import NotNotarized, load_period
from detector_eval.period import _jsonl, assemble, load, write
from detector_eval.plan import load_config, make_plan
from humanizer_eval.period.crypto import decrypt_at_rest

KEY = b"k" * 32
SIGNER = "b853864e1d747a09c664e15b5b3a9a30a1298e4af270c985122a2fefeab5ec7f"
SIGNER_SS58 = "5GEPUnnRQu2h4EURMQBchrgsiFYTm62mXcV2URaX5xC99kE7"
TS_EXTRINSIC = "0x280502000b800880f9a101"  # a testnet timestamp inherent: 1795187280.0
TS = 1795187280.0


class FakeChain:
    def __init__(self, head=1000):
        self.h, self.remarks = head, {}

    def head(self):
        return self.h

    def block_hash(self, n):
        return f"{n:064x}"

    def block_extrinsics(self, n):
        ex = [TS_EXTRINSIC]
        if n in self.remarks:
            ex.append("0x" + "45028400" + SIGNER + "01" * 64 + self.remarks[n].encode().hex())
        return ex


class FakeNotary:
    def __init__(self, chain, delay=2):
        self.chain, self.delay = chain, delay

    def post(self, text):
        self.chain.h += self.delay
        self.chain.remarks[self.chain.h] = text
        return {"block": self.chain.h, "signer_pubkey": SIGNER}


def _rows(plan):
    """Builder rows as the generator writes them: what the plan asked for (a little short of it)."""
    rows = []
    for i in range(plan["n_human"]):
        words = f"human text number {i}".split()
        rows.append({"text_auged": " ".join(words), "auged_segmentation_labels": [0] * len(words), "label": False,
                     "model_name": None, "mode": "human", "data_source": "pile"})  # fmt: skip
    for m in plan["models"]:
        for j in range(max(0, m["n"] - 1)):
            words = f"{m['name']} wrote {j}".split()
            rows.append({"text_auged": " ".join(words), "auged_segmentation_labels": [1] * len(words), "label": True,
                         "model_name": m["name"], "mode": "ai", "data_source": "pile"})  # fmt: skip
    return rows


def _built(tmp_path, *, lead=60, overrides=None, before_notarize=None):
    """commit -> (B final) -> plan + rows -> assemble -> manifest remark, as the scripts do."""
    cfg = {**load_config(), "n_texts": 60}  # a small period, committed as such
    chain = FakeChain()
    notary = FakeNotary(chain)
    d = tmp_path / "d2"
    rec = cm.commit(d, KEY, chain, notary, cfg, lead_blocks=lead, now=TS - 7200)
    assert rec["notary_commitment"]["block"] < rec["seed_block"]
    with pytest.raises(cm.NotReady):
        cm.build_seed(d, KEY, chain, cfg)
    chain.h = rec["seed_block"] + cm.FINALITY_BLOCKS
    seed, bh = cm.build_seed(d, KEY, chain, cfg)
    assert bh == f"{rec['seed_block']:064x}" and seed == cm.seed_of(cm.secret_of(d, KEY), bh)
    plan = make_plan(cfg, seed=seed)
    plan["overrides"] = {"backends": ["ollama", "remote"], **(overrides or {})}
    if (overrides or {}).get("n_human") is not None:
        plan["n_human"] = overrides["n_human"]
    (d / "plan.json").write_text(json.dumps(plan))
    rows = _rows(plan)
    tiers = {m["name"]: t for t, v in cfg["proprietary_tiers"].items() for m in v["models"]}
    items, gold, manifest = assemble(rows, seed=seed, period_id="d2", tiers=tiers)
    write(d, items, gold, manifest, KEY)
    if before_notarize:
        before_notarize(d)
    cm.notarize_manifest(d, notary)
    return d, chain, rows


def _reveal(d, tmp_path, rows, started_at):
    out = tmp_path / "pub" / "d2"
    cm.write_reveal(d, KEY, out, rows_text="".join(json.dumps(r) + "\n" for r in rows),
                    items=decrypt_at_rest(KEY, (d / "items.enc").read_bytes()),
                    gold=decrypt_at_rest(KEY, (d / "gold.enc").read_bytes()),
                    evaluations=[{"submission_id": "s1", "started_at": started_at}], code_commit="abc")  # fmt: skip
    return out


def test_commit_build_notarize_reveal_verify(tmp_path):
    d, chain, rows = _built(tmp_path)
    assert cm.is_notarized(d)
    assert load_period(d, KEY, require_notarized=True).n == len(rows)
    m = json.loads((d / "manifest.json").read_text())
    assert m["commitment"] and m["block_hash"]  # stamped from the commitment
    pub = cm.public(cm.load(d))
    assert "secret" not in json.dumps(pub) and pub["notary_manifest"]["text"].startswith(cm.PREFIX)

    out = _reveal(d, tmp_path, rows, started_at=TS + 60)
    rep = cm.verify_reveal(out, chain=chain, notary_address=SIGNER_SS58)
    assert rep["ok"], rep["failures"]
    text = "\n".join(rep["checks"])
    for want in ("H(secret) equals the commitment", "the plan (models, counts, modes, shards) follows",
                 "assemble(rows, seed) gives the published answers", f"remarks signed by {SIGNER_SS58}",
                 "manifest on chain before the first evaluation", "Pile shards drawn by the seed"):  # fmt: skip
        assert want in text


@pytest.mark.parametrize("ov", [{"n_human": 0}, {"backends": ["remote"]}])
def test_a_build_time_override_of_the_counts_fails_the_reveal(tmp_path, ov):
    d, chain, rows = _built(tmp_path, overrides=ov)
    rep = cm.verify_reveal(_reveal(d, tmp_path, rows, started_at=TS + 60), chain=chain, notary_address=SIGNER_SS58)
    assert not rep["ok"] and any("no build-time overrides" in f for f in rep["failures"])


def test_unnotarized_period_is_not_served(tmp_path):
    cfg = load_config()
    chain = FakeChain()
    d = tmp_path / "d3"
    cm.commit(d, KEY, chain, None, cfg)  # a dev commitment: no remark
    with pytest.raises(RuntimeError, match="not on chain"):
        cm.build_seed(d, KEY, chain, cfg)
    chain.h += 100
    seed, _ = cm.build_seed(d, KEY, chain, cfg, require_notary=False)
    items, gold, manifest = assemble(_rows(make_plan(cfg, seed=seed, n_texts=8)), seed=seed, period_id="d3")
    write(d, items, gold, manifest, KEY)
    assert not cm.is_notarized(d)
    with pytest.raises(NotNotarized):
        load_period(d, KEY, require_notarized=True)
    assert load_period(d, KEY).n == len(items)  # test mode serves it


def test_a_changed_period_fails_the_checks(tmp_path):
    d, _, _ = _built(tmp_path)
    # the answers swapped after the manifest remark: the intake stops serving it
    items, gold = load(d, KEY)
    gl = [gold[i["id"]] for i in items]
    gl[0] = {**gl[0], "labels": [1 - x for x in gl[0]["labels"]]}
    m = json.loads((d / "manifest.json").read_text())
    write(d, items, gl, {**m, "gold_sha256": "x"}, KEY)
    assert not cm.is_notarized(d)


def test_reveal_catches_a_late_manifest_and_a_wrong_secret(tmp_path):
    d, chain, rows = _built(tmp_path)
    out = _reveal(d, tmp_path, rows, started_at=TS - 60)  # evaluated before the manifest's block time
    rep = cm.verify_reveal(out, chain=chain)
    assert not rep["ok"] and any("before the first evaluation" in f for f in rep["failures"])

    out = _reveal(d, tmp_path, rows, started_at=TS + 60)
    (out / "secret.hex").write_text("00" * 32)
    rep = cm.verify_reveal(out, chain=None)
    fails = "\n".join(rep["failures"])
    assert "H(secret) equals the commitment" in fails and "the plan's seed" in fails


def test_reveal_catches_cherry_picked_rows(tmp_path):
    d, chain, rows = _built(tmp_path)
    out = _reveal(d, tmp_path, rows[1:], started_at=TS + 60)  # a row dropped after the manifest remark
    rep = cm.verify_reveal(out, chain=chain)
    assert not rep["ok"] and any("assemble(rows, seed)" in f for f in rep["failures"])


def test_commitment_rules(tmp_path):
    cfg = load_config()
    chain = FakeChain()
    d, _, _ = _built(tmp_path)
    with pytest.raises(RuntimeError, match="committed already"):
        cm.commit(d, KEY, chain, FakeNotary(chain), cfg)
    late = tmp_path / "d4"
    with pytest.raises(RuntimeError, match="not before the seed block"):
        cm.commit(late, KEY, chain, FakeNotary(chain, delay=500), cfg)
    other = tmp_path / "d5"
    cm.commit(other, KEY, chain, FakeNotary(chain), cfg)
    chain.h += 1000
    with pytest.raises(RuntimeError, match="changed since the commitment"):
        cm.build_seed(other, KEY, chain, {**cfg, "n_texts": 1})
    assert _jsonl([{"a": 1}]) == b'{"a": 1}\n'


def test_a_notarized_served_or_revealed_period_is_fixed(tmp_path):
    from detector_eval.context import REVEALED, SERVED

    d, _, _ = _built(tmp_path)
    assert "notarized" in cm.fixed_reason(d)
    other = tmp_path / "d3"
    other.mkdir()
    assert cm.fixed_reason(other) is None
    (other / SERVED).write_text("1\n")
    assert "served" in cm.fixed_reason(other)
    (other / REVEALED).write_text("revealed\n")
    assert "revealed" in cm.fixed_reason(other)


def test_assemble_refuses_a_fixed_period(tmp_path, monkeypatch):
    import importlib.util
    import types
    from pathlib import Path

    d, _, _ = _built(tmp_path)
    spec = importlib.util.spec_from_file_location(
        "detector_cli", Path(__file__).resolve().parents[2] / "scripts" / "detector_cli.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "_pdir", lambda pid: d)
    before = (d / "manifest.json").read_text()
    with pytest.raises(SystemExit, match="fixed"):
        cli.cmd_assemble(types.SimpleNamespace(period="d2", seed=None))
    assert (d / "manifest.json").read_text() == before and cm.is_notarized(d)


def test_notarize_refuses_builder_rows_not_assembled(tmp_path):
    def resumed(d):  # a build resumed after the assemble added rows the manifest does not name
        (d / "rows.jsonl").write_text('{"text_auged": "more"}\n')

    with pytest.raises(RuntimeError, match="assemble"):
        _built(tmp_path, before_notarize=resumed)
    assert not cm.load(tmp_path / "d2").get("notary_manifest")
