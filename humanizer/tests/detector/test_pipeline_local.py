import io
import json
import tarfile

from detector_eval.crown import crown_test
from detector_eval.evaluate import LocalRunner, score_outputs
from detector_eval.metric import word_table
from detector_eval.period import assemble, load, write
from humanizer_eval.evaluation.runners import Submission


def _rows(n=40):
    rows = []
    for k in range(n):
        words = [f"w{k}_{j}" for j in range(40)]
        if k % 4 == 0:
            lab, label, model, mode = [0] * 40, False, None, "human"
        elif k % 4 == 1:
            lab, label, model, mode = [1] * 40, True, "openai/gpt-6.2-sol", "ai"
        elif k % 4 == 2:
            lab, label, model, mode = [0] * 15 + [1] * 25, True, "llama3:70b", "human_then_ai"
        else:
            lab, label, model, mode = [1] * 40, True, "anthropic/claude-haiku-5.5", "in_the_middle"
        text = " ".join(
            ("AI" if y else "") + w for w, y in zip(words, lab, strict=True)
        )  # a leak a detector can use
        rows.append(
            {
                "text_auged": text,
                "auged_segmentation_labels": lab,
                "label": label,
                "model_name": model,
                "mode": mode,
                "data_source": "pile",
                "augmentations": [],
            }
        )
    rows.append(
        {"text_auged": "a b", "auged_segmentation_labels": [0], "label": False}
    )  # inconsistent: dropped
    return rows


def _bundle(tmp_path, name, src):
    p = tmp_path / f"{name}.tar.gz"
    with tarfile.open(p, "w:gz") as t:
        for fname, data in (("submission.json", json.dumps({"name": name, "entrypoint": "detect:detect",
                                                             "license": "MIT"})),
                            ("src/detect.py", src)):  # fmt: skip
            b = data.encode()
            ti = tarfile.TarInfo(fname)
            ti.size = len(b)
            t.addfile(ti, io.BytesIO(b))
    return p


SMART = """def detect(texts):
    return [[1.0 if w.startswith("AI") else 0.0 for w in t.split()] for t in texts]
"""
CONST = """def detect(texts):
    return [1.0 for _ in texts]
"""
BROKEN = """def detect(texts):
    return [[0.5] for _ in texts]
"""


def test_assemble_load_and_run(tmp_path):
    tiers = {"openai/gpt-6.2-sol": "mid", "anthropic/claude-haiku-5.5": "cheap"}
    items, gold, manifest = assemble(_rows(), seed=3, period_id="p0", tiers=tiers)
    assert manifest["n_texts"] == 40 and manifest["n_dropped"] == 1
    assert manifest["by_tier"] == {"human": 10, "mid": 10, "open_source": 10, "cheap": 10}
    key = b"k" * 32
    write(tmp_path / "p", items, gold, manifest, key)
    items2, gold2 = load(tmp_path / "p", key)
    assert items2 == items and set(gold2) == {g["id"] for g in gold}

    results = {}
    for name, src in (("smart", SMART), ("const", CONST), ("broken", BROKEN)):
        sub = Submission(submission_id=name, hotkey="h", bundle=_bundle(tmp_path, name, src))
        r = LocalRunner(time_limit_s=120).run(sub, items, seed=0, workdir=tmp_path / "w" / name)
        results[name] = (r, score_outputs(items, gold2, r.outputs))
    smart, const, broken = (results[k][1] for k in ("smart", "const", "broken"))
    assert smart["reward"] == 1.0 and smart["missing"] == 0
    assert 0 < const["reward"] < smart["reward"]
    assert broken["missing"] == 40 and broken["reward"] < const["reward"]
    assert results["broken"][0].meta["n_invalid"] == 40
    assert set(smart["by_tier"]) == {"mid", "open_source", "cheap"}
    ids = [it["id"] for it in items]
    labels = {i: gold2[i]["labels"] for i in ids}
    v = crown_test(word_table(ids, labels, results["const"][0].outputs),
                   word_table(ids, labels, results["smart"][0].outputs), seed=0, n_boot=200)  # fmt: skip
    assert v.crowned


def test_assemble_leaves_no_plaintext_gold(tmp_path):
    """rows.jsonl (texts + per-word labels) stayed in plaintext next to items.enc/gold.enc for the period."""
    import importlib.util
    import stat
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[2] / "scripts"
    sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location("detector_cli", scripts / "detector_cli.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    key = b"k" * 32
    d = tmp_path / "p"
    d.mkdir()
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows()))
    m1 = cli.assemble_period(d, 3, "p0", key)
    assert not (d / "rows.jsonl").exists()
    enc = d / "rows.jsonl.enc"
    assert stat.S_IMODE(enc.stat().st_mode) == 0o600 and b"text_auged" not in enc.read_bytes()
    assert cli.assemble_period(d, 3, "p0", key) == m1  # again, from the encrypted copy
    items, _ = load(d, key)
    assert len(items) == 40


def _cli():
    import importlib.util
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[2] / "scripts"
    sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location("detector_cli", scripts / "detector_cli.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


def test_assemble_after_a_resumed_build_keeps_the_earlier_rows(tmp_path):
    """assemble removed rows.jsonl; a build resumed after it saw no rows (paid for the whole plan again) and the
    next assemble replaced rows.jsonl.enc with the new rows only. A leftover .fetch (plaintext) stayed."""
    from detector_eval.period import builder_rows
    from humanizer_eval.period.crypto import write_private

    cli = _cli()
    key = b"k" * 32
    d = tmp_path / "p"
    d.mkdir()
    lines = [json.dumps(r) + "\n" for r in _rows(40)]
    (d / "rows.jsonl").write_text("".join(lines[:24]))
    cli.assemble_period(d, 3, "p0", key)
    # the builder resuming: it restores every row so far (they count and go to the pod), the pod adds the rest
    restored = builder_rows(d, key)
    assert restored == "".join(lines[:24])
    write_private(d / "rows.jsonl", restored + "".join(lines[24:]) + '{"text_auged": "cut off')
    (d / "rows.jsonl.fetch").write_text("".join(lines[:5]))  # a smaller copy off the pod, never moved in
    cli.assemble_period(d, 3, "p0", key)
    items, _ = load(d, key)
    assert len(items) == 40
    assert not (d / "rows.jsonl").exists() and not (d / "rows.jsonl.fetch").exists()
    assert builder_rows(d, key) == "".join(lines)


def test_generator_cuts_a_partial_last_row(tmp_path):
    """A generator killed mid-row left a line without its newline; the resumed one appended onto it."""
    import ast
    import os
    from pathlib import Path

    src = (Path(__file__).resolve().parents[3] / "detection" / "validator" / "period_generator.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_drop_partial_tail")
    ns = {"os": os}
    exec(compile(ast.Module([fn], []), "period_generator", "exec"), ns)
    p = tmp_path / "rows.jsonl"
    good = '{"a": 1}\n' + '{"b": ' + "x" * 70000 + "}\n"
    p.write_text(good + '{"c": "cut' + "y" * 100000)
    ns["_drop_partial_tail"](str(p))
    assert p.read_text() == good
    ns["_drop_partial_tail"](str(p))  # whole lines: untouched
    assert p.read_text() == good
    p.write_text("no newline at all")
    ns["_drop_partial_tail"](str(p))
    assert p.read_text() == ""


def test_king_baseline_refuses_a_run_without_valid_answers(tmp_path, monkeypatch):
    """The harness writes a row ("" when invalid) for every text: a crashed baseline run passed the 'no answer'
    check and became the starting king's answers (every challenger then beat it)."""
    from types import SimpleNamespace

    import pytest

    from detector_eval.context import load_period
    from detector_eval.kings import KingOutputs
    from humanizer_eval.intake.worker import BASELINE_ID
    from humanizer_eval.period.crypto import encrypt_at_rest, write_private

    cli = _cli()
    key = b"k" * 32
    d = tmp_path / "p"
    d.mkdir()
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows()))
    cli.assemble_period(d, 3, "p0", key)
    monkeypatch.setattr(cli, "_key", lambda: key)
    monkeypatch.setattr(cli, "_pdir", lambda p: d)
    ctx = load_period(d, key)
    run = d / "runs" / "random"
    run.mkdir(parents=True)

    def store(outs, status):
        write_private(run / "outputs.enc", encrypt_at_rest(key, json.dumps(outs).encode()))
        (run / "result.json").write_text(json.dumps({"status": status}))

    a = SimpleNamespace(period="p0", run="random", state_dir=str(tmp_path / "state"))
    store({it["id"]: "" for it in ctx.items}, "miner_error")
    with pytest.raises(SystemExit):
        cli.cmd_king_baseline(a)
    good = {it["id"]: json.dumps([0.5] * len(ctx.gold[it["id"]]["labels"])) for it in ctx.items}
    store(good, "miner_error")  # valid answers but the run did not finish ok
    with pytest.raises(SystemExit):
        cli.cmd_king_baseline(a)
    assert not (tmp_path / "state" / "kings").exists() or not list((tmp_path / "state" / "kings").rglob("*"))
    store(good, "ok")
    assert cli.cmd_king_baseline(a) == 0
    assert KingOutputs(tmp_path / "state" / "kings", key).load("p0").submission_id == BASELINE_ID


def test_a_text_with_unicode_line_separators_loads(tmp_path):
    from detector_eval.period import assemble, builder_rows, load, write

    texts = ["hello world foo", "a b c", "x\x85y z", "plain text here"]
    rows = [{"text_auged": t, "auged_segmentation_labels": [0] * len(t.split()), "label": 0} for t in texts]
    items, gold, man = assemble(rows, seed=1, period_id="d9")
    assert len(items) == 4
    write(tmp_path, items, gold, man, b"k" * 32)
    items2, gold2 = load(tmp_path, b"k" * 32)
    assert items2 == items and set(gold2) == {g["id"] for g in gold}
    import json

    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    assert len([x for x in builder_rows(tmp_path, b"k" * 32).split("\n") if x]) == 4


def test_assemble_uses_the_committed_config_tiers(tmp_path):
    import importlib.util
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[2] / "scripts"
    sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location("detector_cli", scripts / "detector_cli.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    key = b"k" * 32
    d = tmp_path / "p"
    d.mkdir()
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows()))
    committed = {"proprietary_tiers": {"frozen": {"models": [{"name": "openai/gpt-6.2-sol"}]}}}
    (d / "config.json").write_text(json.dumps(committed))
    m = cli.assemble_period(d, 3, "p0", key)
    assert m["by_tier"].get("frozen") == 10 and "anthropic/claude-haiku-5.5" not in json.dumps(committed)
    _, gold = load(d, key)
    assert {g["tier"] for g in gold.values() if g["model"] == "anthropic/claude-haiku-5.5"} == {"open_source"}
