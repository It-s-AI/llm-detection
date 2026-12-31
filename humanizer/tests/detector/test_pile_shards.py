"""The period builder's Pile documents: whole shards chosen by the seed, drawn uniformly, never the head.

Offline: fake shards (plain and zstd jsonl) stand in for the hub's. ``detection/validator/pile_shards.py`` is
loaded by path (it needs no bittensor or detection models)."""

import ast
import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("pile_shards", ROOT / "detection" / "validator" / "pile_shards.py")
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)

N_PER_SHARD = 5000


def fake_download(tmp, calls=None, zst=False):
    def dl(name, cache_dir):
        shard = int(name.split("/")[1][:2])
        if calls is not None:
            calls.append(name)
        lines = "".join(json.dumps({"text": f"s{shard} d{i} " + "w " * 5, "meta": {}}) + "\n"
                        for i in range(N_PER_SHARD))  # fmt: skip
        p = Path(cache_dir) / name.replace("/", "_")
        if zst:
            import zstandard

            p.write_bytes(zstandard.ZstdCompressor().compress(lines.encode()))
        else:
            p = p.with_suffix("")  # .jsonl
            p.write_text(lines)
        return str(p)

    return dl


def pos(doc):
    s, d = doc["text"].split()[:2]
    return int(s[1:]), int(d[1:])


def test_shards_are_chosen_by_the_seed():
    a = ps.shard_names(123, 2)
    assert a == ps.shard_names(123, 2)  # reproducible
    assert len(set(a)) == 2 and all(n.startswith("train/") and n.endswith(".jsonl.zst") for n in a)
    picks = {tuple(ps.shard_names(s, 2)) for s in range(200)}
    assert len(picks) > 100  # the seed decides, not a fixed pair
    used = {n for p in picks for n in p}
    assert len(used) == ps.PILE_N_SHARDS  # every shard can be drawn
    with pytest.raises(ValueError):
        ps.shard_names(1, 0)


@pytest.mark.parametrize("zst", [False, True])
def test_documents_are_uniform_over_whole_shards_not_the_head(tmp_path, zst):
    calls = []
    pool = ps.PileShardPool(7, 600, str(tmp_path), n_shards=2, download=fake_download(tmp_path, calls, zst), total=30)
    assert calls == ps.shard_names(7, 2)  # it downloads exactly the seed's whole shards
    docs = [pool.take() for _ in range(600)]
    assert pool.n_lines == 2 * N_PER_SHARD  # it read every line of both shards
    where = [pos(d) for d in docs]
    assert len(set(where)) == 600  # each document handed out once
    shards = {s for s, _ in where}
    assert shards == {int(n.split("/")[1][:2]) for n in calls}
    idx = [i for _, i in where]
    # uniform over [0, N): ~10% per tenth, the mean in the middle, the tail reached
    head = sum(i < N_PER_SHARD // 10 for i in idx) / len(idx)
    assert 0.04 < head < 0.17
    assert 0.4 * N_PER_SHARD < sum(idx) / len(idx) < 0.6 * N_PER_SHARD
    assert max(idx) > 0.95 * N_PER_SHARD
    for k in range(10):  # every tenth of the shard gets its share
        part = sum(k * N_PER_SHARD // 10 <= i < (k + 1) * N_PER_SHARD // 10 for i in idx)
        assert 30 < part < 95
    # the order is random too: the first documents handed out are not the shards' first lines
    assert sum(idx[:50]) / 50 > 0.25 * N_PER_SHARD


def test_same_seed_same_documents_salt_changes_them(tmp_path):
    dl = fake_download(tmp_path)
    take = lambda pool, n: [pool.take()["text"] for _ in range(n)]  # noqa: E731
    a = take(ps.PileShardPool(9, 200, str(tmp_path), download=dl), 200)
    b = take(ps.PileShardPool(9, 200, str(tmp_path), download=dl), 200)
    assert a == b  # a period is reproducible
    c = take(ps.PileShardPool(9, 200, str(tmp_path), download=dl, salt=1), 200)
    assert len(set(a) & set(c)) < 40  # a resumed build draws other documents from the same shards
    d = take(ps.PileShardPool(10, 200, str(tmp_path), download=dl), 200)
    assert len(set(a) & set(d)) < 40


def test_an_empty_pool_takes_a_fresh_pass(tmp_path):
    pool = ps.PileShardPool(3, 50, str(tmp_path), download=fake_download(tmp_path))
    first = [pool.take()["text"] for _ in range(50)]
    more = [pool.take()["text"] for _ in range(50)]
    assert pool.passes == 2 and first != more


def test_generator_builds_its_pool_from_the_plan(tmp_path):
    """period_generator.pile_pool: the plan's seed and shard count, sized to the texts still to make; 0 shards
    (or nothing left to make) is the online stream."""
    src = (ROOT / "detection" / "validator" / "period_generator.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pile_pool")
    ns = {"os": os, "pile_shards": ps, "PILE_PROB": 2 / 3}
    exec(compile(ast.Module([fn], []), "period_generator", "exec"), ns)
    plan = {"seed": 5, "n_human": 100, "pile_shards": 2, "models": [{"name": "m", "n": 200}],
            "pile_dir": str(tmp_path / "pile")}  # fmt: skip
    pool = ns["pile_pool"](plan, str(tmp_path / "rows.jsonl"), {"human": 40, "m": 10}, download=fake_download(tmp_path))
    assert pool.names == ps.shard_names(5, 2) and pool.salt == 50
    assert pool.n_docs == int((60 + 190) * 2 / 3 * 2) + 1000
    assert ns["pile_pool"]({**plan, "pile_shards": 0}, "x", {}) is None
    assert ns["pile_pool"](plan, "x", {"human": 100, "m": 200}) is None
    # run() hands the same pool to the human and the prompt dataset
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    body = ast.unparse(run)
    assert "pool = pile_pool(plan, out, have)" in body
    assert "HumanDataset(pile_pool=pool)" in body and "PromptDataset(pile_pool=pool)" in body


def test_plan_carries_the_shard_count():
    import sys

    sys.path.insert(0, str(ROOT / "humanizer" / "src"))
    from detector_eval.plan import load_config, make_plan

    plan = make_plan(load_config(), seed=1)
    assert plan["pile_shards"] == 2
