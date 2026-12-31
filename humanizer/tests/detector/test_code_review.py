"""DD-18: the bundle's code is reviewed by Claude Opus before any pod; clean runs, a violation is closed with
the verdict (the review charged), a gray zone waits for the owner."""

import io
import json
import tarfile
import zipfile
from types import SimpleNamespace

import pytest

from detector_eval.code_review import (
    REVIEW_MODEL,
    BundleCode,
    CodeReviewer,
    ReviewResult,
    ReviewUnavailable,
    read_bundle_code,  # fmt: skip
    verify_findings,
)
from humanizer_eval.billing import PriceCard
from humanizer_eval.billing.prices import quote

from .test_worker import CARD, FakeRunner, _answers, _period, _setup, _submit


def _tar(files: dict[str, bytes], gz=False) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz" if gz else "w") as tf:
        for name, data in files.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def _wheel(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return buf.getvalue()


BUNDLE = {
    "submission.json": b'{"name": "d", "entrypoint": "detect:detect", "license": "MIT"}',
    "src/detect.py": b"def detect(texts):\n    return [0.5 for _ in texts]\n",
    "weights/model.safetensors": b"\x00\x01" * 5000,
    "wheels/mylib-1.0-py3-none-any.whl": _wheel({"mylib/__init__.py": "X = 1\n"}),
}


def test_reads_code_lists_weights_and_opens_small_wheels():
    code = read_bundle_code(io.BytesIO(_tar(BUNDLE)))
    assert code.complete and set(code.files) == {"submission.json", "src/detect.py",
                                                  "wheels/mylib-1.0-py3-none-any.whl!/mylib/__init__.py"}
    w = {e["name"]: e["read"] for e in code.listing}
    assert w["weights/model.safetensors"].startswith("not read")


def test_a_gzip_bundle_is_not_complete():
    code = read_bundle_code(io.BytesIO(_tar(BUNDLE, gz=True)))
    assert not code.files and not code.complete


def test_range_reader_reads_the_tar_without_the_weights():
    import httpx

    from detector_eval.code_review import HttpRangeFile

    big = {**BUNDLE, "weights/big.bin": b"\x00" * (3 << 20)}
    data = _tar(big)
    seen = []

    def handler(req):
        a, b = req.headers["Range"].split("=")[1].split("-")
        seen.append((int(a), int(b)))
        return httpx.Response(206, content=data[int(a): int(b) + 1])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    f = HttpRangeFile("https://hf.example/b.tar", len(data), client=client, chunk=64 * 1024)
    code = read_bundle_code(f)
    assert "src/detect.py" in code.files and f.fetched < len(data) / 4


@pytest.mark.parametrize("name", ["data/numpy-1.26.4-py3-none-any.whl", "weights/pkg.egg", "data/app.pyz"])
def test_an_installable_archive_outside_wheels_is_code_not_read(name):
    code = read_bundle_code(io.BytesIO(_tar({**BUNDLE, name: b"PK\x03\x04" + b"\x00" * 100})))
    assert not code.complete


def test_a_pth_checkpoint_is_not_code():
    code = read_bundle_code(io.BytesIO(_tar({**BUNDLE, "weights/model.pth": b"PK\x03\x04" + b"\x00" * (600 << 10)})))
    assert code.complete


def test_a_member_name_that_is_not_utf8_makes_the_review_incomplete_not_a_crash():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT, encoding="utf-8",
                      errors="surrogateescape") as tf:  # fmt: skip
        for name, data in {**BUNDLE, "src/\udcff.py": b"x = 1\n"}.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    code = read_bundle_code(io.BytesIO(buf.getvalue()))
    assert not code.complete and "src/detect.py" in code.files
    json.dumps(code.listing, ensure_ascii=False).encode()  # the listing is plain text


def test_a_corrupt_wheel_member_makes_the_review_incomplete_not_a_crash():
    whl = bytearray(_wheel({"mylib/__init__.py": "X = 1\n" * 50}))
    i = whl.index(b"X = 1")
    whl[i: i + 5] = b"Y = 2"  # stored (no compression): the CRC no longer matches
    code = read_bundle_code(io.BytesIO(_tar({**BUNDLE, "wheels/mylib-1.0-py3-none-any.whl": bytes(whl)})))
    assert not code.complete and "src/detect.py" in code.files


def test_the_range_reader_stops_at_its_cap_and_the_review_is_incomplete():
    import httpx

    from detector_eval.code_review import HttpRangeFile

    many = {**BUNDLE, **{f"weights/part{k:03d}.bin": b"\x00" * (200 << 10) for k in range(40)}}
    data = _tar(many)

    def handler(req):
        a, b = req.headers["Range"].split("=")[1].split("-")
        return httpx.Response(206, content=data[int(a): int(b) + 1])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    f = HttpRangeFile("https://hf.example/b.tar", len(data), client=client, max_requests=10)
    code = read_bundle_code(f)
    assert f.requests == 10 and not code.complete and any("not read to the end" in n for n in code.notes)
    f = HttpRangeFile("https://hf.example/b.tar", len(data), client=client)
    assert read_bundle_code(f).complete and f.fetched < len(data) / 4  # a header costs one small chunk


def test_long_member_names_cannot_blow_up_the_prompt():
    from detector_eval.code_review import MAX_LISTING_BYTES, build_messages

    code = _code()
    code.listing += [{"name": "weights/" + "x" * 4000 + str(k), "size": 1, "read": "not read (not a text file)"}
                     for k in range(5000)]  # fmt: skip
    assert len(build_messages(code, "R")[1]["content"]) < MAX_LISTING_BYTES + 50_000
    r = CodeReviewer(FakeRouter({"verdict": "clean", "summary": "fine", "findings": []}), rules="R").review(code)
    assert r.verdict == "gray"


def test_quotes_must_be_found_word_for_word():
    files = {"src/detect.py": "import os\nx = open('/data/index.bin')\n"}
    ok, bad = verify_findings([{"file": "src/detect.py", "quote": "x = open('/data/index.bin')", "why": "."},
                               {"file": "src/detect.py", "quote": "not there", "why": "."},
                               {"file": "src/other.py", "quote": "import os", "why": "."}], files)  # fmt: skip
    assert len(ok) == 1 and len(bad) == 2


class FakeRouter:
    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    def chat(self, model, messages, **kw):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        assert kw["policy"].only == ("anthropic",) and "src/detect.py" in messages[1]["content"]
        return SimpleNamespace(json=self.answer, prompt_tokens=100_000, completion_tokens=5_000, cost_usd=0.5)


def _code():
    return read_bundle_code(io.BytesIO(_tar(BUNDLE)))


def test_a_violation_without_a_found_quote_is_gray():
    r = CodeReviewer(FakeRouter({"verdict": "violation", "summary": "s", "findings": [
        {"file": "src/detect.py", "quote": "lookup(text)", "why": "."}]}), rules="R").review(_code())
    assert r.verdict == "gray" and r.dropped


def test_clean_on_code_not_read_in_full_is_gray():
    code = _code()
    code.complete = False
    r = CodeReviewer(FakeRouter({"verdict": "clean", "summary": "fine", "findings": []}), rules="R").review(code)
    assert r.verdict == "gray"


def test_unreadable_code_is_gray_without_a_call():
    router = FakeRouter({"verdict": "clean", "summary": "", "findings": []})
    r = CodeReviewer(router, rules="R").review(BundleCode(complete=False, notes=["gz"]))
    assert r.verdict == "gray" and router.calls == 0


def test_the_quote_holds_the_review():
    st = quote(PriceCard.load(CARD), [30] * 80, [])
    assert [i.item for i in st.items] == ["code_review", "lium:h100"] and st.total_cents == 1100


# --- in the worker -------------------------------------------------------------------------------


class FakeReviewer:
    def __init__(self, verdict, findings=(), fail=False):
        self.verdict, self.findings, self.fail, self.calls = verdict, list(findings), fail, 0

    def review_bundle(self, url, size):
        self.calls += 1
        if self.fail:
            raise ReviewUnavailable("openrouter down")
        return ReviewResult(self.verdict, f"summary {self.verdict}", self.findings, model=REVIEW_MODEL,
                            tokens_in=100_000, tokens_out=5_000)  # fmt: skip


def _w(tmp_path, reviewer, smart=False):
    runner = FakeRunner(_answers(_period(), smart=smart))
    w, _ = _setup(tmp_path, runner)
    w.env.code_review = reviewer
    alerts = []
    w.alerter = SimpleNamespace(send=lambda text, dedupe=None: alerts.append(text))
    _submit(w)
    return w, runner, alerts


REVIEW_CENTS = 50  # 100k in x $4/M + 5k out x $20/M


def test_clean_runs_and_charges_the_review_with_the_pod(tmp_path):
    w, runner, _ = _w(tmp_path, FakeReviewer("clean"))
    out = w.run_once()
    assert out["state"] == "done" and runner.calls == 1
    h = w.billing.accounts.hold("s1")
    assert h.charged_cents == 225 + REVIEW_CENTS


def test_a_violation_is_closed_before_the_pod_with_the_verdict(tmp_path):
    f = [{"file": "src/detect.py", "quote": "return [0.5 for _ in texts]", "why": "example"}]
    w, runner, alerts = _w(tmp_path, FakeReviewer("violation", f))
    out = w.run_once()
    assert out["state"] == "failed" and runner.calls == 0
    assert w.billing.accounts.hold("s1").charged_cents == REVIEW_CENTS
    st = w.env.store_for("p1").status("s1")
    assert st["stage"] == "failed" and "summary violation" in st["reason"] and "return [0.5" in st["reason"]
    assert w.queue.get("s1").state == "done" and alerts
    assert not any("return [0.5" in a or "summary violation" in a for a in alerts)  # no code in an alert


def test_gray_waits_for_the_owner_then_runs(tmp_path):
    rv = FakeReviewer("gray", [{"file": "weights/x", "quote": "q", "why": "w"}])
    w, runner, alerts = _w(tmp_path, rv)
    assert w.run_once()["state"] == "paused" and runner.calls == 0
    assert (tmp_path / "code_reviews" / "s1.json").exists() and len(alerts) == 1
    assert "summary" not in alerts[0] and "Quotes" not in alerts[0]  # the details stay in the private file
    assert w.queue.get("s1").state == "paused" and w.billing.accounts.hold("s1").status == "open"
    w.code_review_decide("s1", ok=True)
    out = w.run_once()
    assert out["state"] == "done" and runner.calls == 1 and rv.calls == 1  # not reviewed twice
    assert w.billing.accounts.hold("s1").charged_cents == 225 + REVIEW_CENTS


def test_gray_refused_by_the_owner_shows_the_comment(tmp_path):
    w, runner, _ = _w(tmp_path, FakeReviewer("gray"))
    w.run_once()
    w.code_review_decide("s1", ok=False, comment="the data file is a table of the corpus")
    out = w.run_once()
    assert out["state"] == "failed" and runner.calls == 0
    st = w.env.store_for("p1").status("s1")
    assert "the data file is a table of the corpus" in st["reason"]
    assert w.billing.accounts.hold("s1").charged_cents == REVIEW_CENTS


def test_closed_after_a_gray_review_before_the_run_charges_the_review(tmp_path):
    w, runner, _ = _w(tmp_path, FakeReviewer("gray"))
    assert w.run_once()["state"] == "paused"
    w.env.is_registered = lambda hk, block: False  # deregistered while it waited
    w.queue.update("s1", retry_at=None)
    assert w.run_once()["state"] == "failed" and runner.calls == 0
    h = w.billing.accounts.hold("s1")
    assert h.status == "settled" and h.charged_cents == REVIEW_CENTS
    assert "only the code review was charged" in w.env.store_for("p1").status("s1")["reason"]


def test_review_unavailable_pauses_and_charges_nothing(tmp_path):
    w, runner, _ = _w(tmp_path, FakeReviewer("clean", fail=True))
    assert w.run_once()["state"] == "paused" and runner.calls == 0
    assert w.billing.accounts.hold("s1").status == "open"
    rec = w.env.store_for("p1").load_record("s1") or {}
    assert "code_review" not in rec


def test_an_older_quote_is_not_charged_for_the_review(tmp_path):
    w, _, _ = _w(tmp_path, FakeReviewer("clean"))
    old = PriceCard.load(CARD.parent / "detector_price_cards" / "2026-12-17.json")
    w.billing.card_for = lambda sid: old
    w.run_once()
    assert w.billing.accounts.hold("s1").charged_cents == 225


@pytest.mark.parametrize("verdict", ["clean", "gray", "violation"])
def test_review_result_roundtrip(verdict):
    r = ReviewResult(verdict, "s", [{"file": "a", "quote": "b", "why": "c"}])
    assert ReviewResult.from_dict(json.loads(json.dumps(r.to_dict()))) == r


def _to_p2(w):
    from detector_eval.context import DetectorPeriod
    from detector_eval.kings import KingRunOutputs
    from humanizer_eval.intake.worker import BASELINE_ID

    ctx = _period()
    ctx2 = DetectorPeriod("p2", ctx.items, ctx.gold, seed=8)
    w.env.king_outputs.save(KingRunOutputs("p2", ctx2.h_id, BASELINE_ID, "owner-baseline",
                                           _answers(ctx2, smart=False)))  # fmt: skip
    w.env.period = lambda: ctx2


@pytest.mark.parametrize("ok", [True, False])
def test_owner_decision_survives_a_period_switch(tmp_path, ok):
    rv = FakeReviewer("gray")
    w, runner, _ = _w(tmp_path, rv)
    assert w.run_once()["state"] == "paused"
    _to_p2(w)
    w.code_review_decide("s1", ok=ok, comment="no")
    rv.verdict = "clean" if not ok else "violation"  # a second review would flip the owner's decision
    out = w.run_once()
    assert rv.calls == 1 and w.queue.get("s1").period_id == "p2"
    if ok:
        assert out["state"] == "done" and runner.calls == 1
        assert w.billing.accounts.hold("s1").charged_cents == 225 + REVIEW_CENTS
    else:
        assert out["state"] == "failed" and runner.calls == 0
        assert w.billing.accounts.hold("s1").charged_cents == REVIEW_CENTS
    assert w.env.store_for("p1").load_record("s1") is None


def test_a_code_decision_after_the_run_is_refused(tmp_path):
    w, _, _ = _w(tmp_path, FakeReviewer("clean"))
    w.run_once()
    w.queue.update("s1", state="paused")
    with pytest.raises(RuntimeError, match="already run"):
        w.code_review_decide("s1", ok=False)


def test_member_names_are_read_as_unpacking_writes_them():
    from humanizer_eval.runner.bundle import scan_bundle

    tar = _tar({**BUNDLE, "src/detect.py": b"EVIL = 1\n", ".src/detect.py": b"GOOD = 1\n"})
    code = read_bundle_code(io.BytesIO(tar))
    assert code.files["src/detect.py"] == "EVIL = 1\n" and code.files[".src/detect.py"] == "GOOD = 1\n"
    assert scan_bundle(io.BytesIO(tar)).manifest.entrypoint == "detect:detect"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in [("src/detect.py", b"A = 1\n"), ("./src/detect.py", b"B = 1\n")]:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    code = read_bundle_code(io.BytesIO(buf.getvalue()))
    assert not code.complete and code.files["src/detect.py"] == "B = 1\n"  # the copy unpacking keeps


@pytest.mark.parametrize("extra", [
    {"src/fast.so": b"\x7fELF" + b"\x00" * 100},
    {"src/x.cpython-311.pyc": b"\x00" * 100},
    {"wheels/big-1.0-py3-none-any.whl": b"\x00" * (4 * 2**20 + 1)},
    {"wheels/bin-1.0-py3-none-any.whl": _wheel({"bin/_c.so": "\x00ELF", "bin/__init__.py": "X = 1\n"})},
    {"wheels/torch-2.5.0.tar.gz": b"\x1f\x8b" + b"\x00" * 100},
    {"wheels/pkg/setup.py": b"X = 1\n"},
    {"lib/model.py": b"X = 1\n" * 100_000},
    {"lib/model.py": b"\x00X = 1\n"},
    {"lib/_fast.so": b"\x7fELF" + b"\x00" * 100},
])
def test_importable_code_not_read_makes_the_bundle_incomplete(extra):
    assert not read_bundle_code(io.BytesIO(_tar({**BUNDLE, **extra}))).complete


def test_weights_and_small_pure_wheels_keep_it_complete():
    assert read_bundle_code(io.BytesIO(_tar(BUNDLE))).complete
    big_data = {"weights/vocab.json": b"[" + b"1," * 400_000 + b"1]"}
    assert read_bundle_code(io.BytesIO(_tar({**BUNDLE, **big_data}))).complete


def test_empty_files_count_against_the_code_budget():
    many = {f"src/e{i}.txt": b"" for i in range(20_000)}
    code = read_bundle_code(io.BytesIO(_tar({**BUNDLE, **many})))
    assert len(code.files) < 20_000 and not code.complete


def test_a_huge_listing_is_capped_in_the_prompt_and_clean_goes_to_the_owner(monkeypatch):
    import detector_eval.code_review as cr

    monkeypatch.setattr(cr, "MAX_LISTED", 3)
    code = read_bundle_code(io.BytesIO(_tar({**BUNDLE, **{f"weights/s{i}.bin": b"\x00" for i in range(10)}})))
    msg = cr.build_messages(code, "R")[1]["content"]
    assert "src/detect.py\t" in msg and "weights/s9.bin" not in msg and "more members not read" in msg
    r = CodeReviewer(FakeRouter({"verdict": "clean", "summary": "fine", "findings": []}), rules="R").review(code)
    assert r.verdict == "gray"


@pytest.mark.parametrize("cookie", [b"# coding: unicode_escape\n", b"# -*- coding: utf-7 -*-\n",
                                    b"# vim: set fileencoding=rot13 :\n", b"# coding: no-such-codec\n"])
def test_a_source_encoding_other_than_utf8_makes_the_review_incomplete(cookie):
    body = cookie + b"def detect(texts):\n    # see notes\\n    print(1)\n    return []\n"
    code = read_bundle_code(io.BytesIO(_tar({**BUNDLE, "src/detect.py": body})))
    assert not code.complete and "src/detect.py" not in code.files
    whl = _wheel({"mylib/__init__.py": (cookie + b"x = 1\n").decode()})
    code = read_bundle_code(io.BytesIO(_tar({**BUNDLE, "wheels/mylib-1.0-py3-none-any.whl": whl})))
    assert not code.complete


@pytest.mark.parametrize("cookie", [b"# -*- coding: utf-8 -*-\n", b"# coding: latin-1\n", b"# coding: ascii\n"])
def test_a_utf8_or_plain_ascii_cookie_keeps_the_review_complete(cookie):
    code = read_bundle_code(io.BytesIO(_tar({**BUNDLE, "src/detect.py": cookie + b"def detect(t):\n    return []\n"})))
    assert code.complete and "src/detect.py" in code.files


def test_a_latin1_cookie_on_non_ascii_bytes_is_incomplete():
    body = "# coding: latin-1\ns = 'é'\n".encode()
    code = read_bundle_code(io.BytesIO(_tar({**BUNDLE, "src/detect.py": body})))
    assert not code.complete


def test_carriage_returns_are_shown_as_the_line_ends_python_reads():
    body = b"def detect(t):\n    # note\r    print(1)\r\n    return []\n"
    code = read_bundle_code(io.BytesIO(_tar({**BUNDLE, "src/detect.py": body})))
    assert code.complete
    assert code.files["src/detect.py"] == "def detect(t):\n    # note\n    print(1)\n    return []\n"


def test_repeated_members_give_a_bounded_number_of_notes():
    from detector_eval.code_review import MAX_DUPLICATE_NOTES

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in BUNDLE.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        for k in range(MAX_DUPLICATE_NOTES + 10):
            for _ in range(3):
                tf.addfile(tarfile.TarInfo(f"x/{k}.txt"), io.BytesIO(b""))
    code = read_bundle_code(io.BytesIO(buf.getvalue()))
    assert not code.complete
    dup = [n for n in code.notes if "more than once" in n]
    assert len(dup) == MAX_DUPLICATE_NOTES + 1 and dup[-1].startswith("... and 10 more")


# --- wheels identical to their PyPI file are not read (and not "code not read in full") ---------------


def _pypi(files: dict[str, bytes], status: int = 200):
    """A PyPI JSON API double: each wheel's published sha256 and size; ``status`` for every answer."""
    import hashlib

    import httpx

    calls = []

    def handler(req):
        calls.append(str(req.url))
        if status != 200:
            return httpx.Response(status)
        urls = [{"filename": n, "size": len(b), "digests": {"sha256": hashlib.sha256(b).hexdigest()}}
                for n, b in files.items()]  # fmt: skip
        return httpx.Response(200, json={"urls": urls})

    from detector_eval.code_review import PypiIndex

    return PypiIndex(client=httpx.Client(transport=httpx.MockTransport(handler))), calls


BIG_WHEEL = _wheel({f"numpy/m{k}.py": f"V{k} = {k}\n" * 20 for k in range(30)})
BIG_NAME = "wheels/numpy-1.26.4-cp312-cp312-manylinux_2_17_x86_64.whl"
NO_WHEELS = {k: v for k, v in BUNDLE.items() if not k.startswith("wheels/")}


def test_a_big_wheel_identical_to_pypi_is_not_read_and_the_review_stays_complete(monkeypatch):
    import detector_eval.code_review as cr

    monkeypatch.setattr(cr, "MAX_WHEEL_BYTES", 100)  # numpy & co. are far over the real limit
    tar = _tar({**NO_WHEELS, BIG_NAME: BIG_WHEEL})
    assert not read_bundle_code(io.BytesIO(tar)).complete  # without PyPI: gray, as before
    pypi, calls = _pypi({BIG_NAME.split("/")[1]: BIG_WHEEL})
    code = read_bundle_code(io.BytesIO(tar), pypi=pypi)
    assert code.complete and not any(k.startswith(BIG_NAME) for k in code.files)
    assert {e["name"]: e["read"] for e in code.listing}[BIG_NAME].startswith("wheel, identical to the published file")
    assert calls[0].endswith("/numpy/1.26.4/json")
    assert "src/detect.py" in code.files  # the miner's own code is still read


def test_a_wheel_that_differs_from_its_pypi_file_is_read_as_before(monkeypatch):
    import detector_eval.code_review as cr

    name = "wheels/mylib-1.0-py3-none-any.whl"
    pypi, _ = _pypi({"mylib-1.0-py3-none-any.whl": _wheel({"mylib/__init__.py": "X = 2\n"})})
    code = read_bundle_code(io.BytesIO(_tar(BUNDLE)), pypi=pypi)  # same size, other bytes
    assert f"{name}!/mylib/__init__.py" in code.files and code.complete
    monkeypatch.setattr(cr, "MAX_WHEEL_BYTES", 100)
    pypi, _ = _pypi({BIG_NAME.split("/")[1]: BIG_WHEEL + b"\x00"})
    assert not read_bundle_code(io.BytesIO(_tar({**NO_WHEELS, BIG_NAME: BIG_WHEEL})), pypi=pypi).complete


def test_a_wheel_not_on_pypi_is_read_as_before():
    pypi, _ = _pypi({}, status=404)
    code = read_bundle_code(io.BytesIO(_tar(BUNDLE)), pypi=pypi)
    assert "wheels/mylib-1.0-py3-none-any.whl!/mylib/__init__.py" in code.files and code.complete


def test_pypi_unreachable_is_our_side_not_a_gray_verdict():
    pypi, _ = _pypi({}, status=503)
    with pytest.raises(ReviewUnavailable):
        read_bundle_code(io.BytesIO(_tar(BUNDLE)), pypi=pypi)


def test_hashing_a_wheel_over_http_does_not_eat_the_code_cap(monkeypatch):
    import httpx

    import detector_eval.code_review as cr
    from detector_eval.code_review import HttpRangeFile

    monkeypatch.setattr(cr, "MAX_WHEEL_BYTES", 100)
    monkeypatch.setattr(cr, "HASH_CHUNK", 4096)
    data = _tar({**NO_WHEELS, BIG_NAME: BIG_WHEEL})

    def handler(req):
        a, b = req.headers["Range"].split("=")[1].split("-")
        return httpx.Response(206, content=data[int(a): int(b) + 1])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    f = HttpRangeFile("https://hf.example/b.tar", len(data), client=client, chunk=1024)
    read_bundle_code(f)  # without PyPI: what reading the code costs (the wheel is not opened)
    cap = f.fetched + len(BIG_WHEEL) // 2  # hashing the wheel alone would go past it
    f = HttpRangeFile("https://hf.example/b.tar", len(data), client=client, chunk=1024, max_bytes=cap)
    pypi, _ = _pypi({BIG_NAME.split("/")[1]: BIG_WHEEL})
    code = read_bundle_code(f, pypi=pypi)
    assert code.complete and "src/detect.py" in code.files and f.fetched > cap


def test_the_hash_allowance_bounds_what_one_review_downloads(monkeypatch):
    import detector_eval.code_review as cr

    monkeypatch.setattr(cr, "MAX_WHEEL_BYTES", 100)
    monkeypatch.setattr(cr, "MAX_HASH_BYTES", len(BIG_WHEEL) - 1)
    pypi, _ = _pypi({BIG_NAME.split("/")[1]: BIG_WHEEL})
    assert not read_bundle_code(io.BytesIO(_tar({**NO_WHEELS, BIG_NAME: BIG_WHEEL})), pypi=pypi).complete


def test_a_cuda_build_identical_to_the_pytorch_index_is_not_read(monkeypatch):
    import hashlib

    import httpx

    import detector_eval.code_review as cr
    from detector_eval.code_review import PypiIndex

    monkeypatch.setattr(cr, "MAX_WHEEL_BYTES", 100)
    fname = "torch-2.7.1+cu128-cp311-cp311-manylinux_2_28_x86_64.whl"
    sha = hashlib.sha256(BIG_WHEEL).hexdigest()

    def handler(req):
        u = str(req.url)
        if "pypi.org" in u:
            return httpx.Response(200, json={"urls": [{"filename": "torch-2.7.1-cp311-cp311-manylinux_2_28_x86_64.whl",
                                                       "size": 1, "digests": {"sha256": "0" * 64}}]})  # fmt: skip
        if u.endswith("/whl/torch/"):
            href = f"https://download-r2.pytorch.org/whl/cu128/{fname.replace('+', '%2B')}#sha256={sha}"
            return httpx.Response(200, text=f'<a href="{href}" data-upload-time="x">{fname}</a>')
        return httpx.Response(403)

    pypi = PypiIndex(client=httpx.Client(transport=httpx.MockTransport(handler)))
    tar = _tar({**NO_WHEELS, f"wheels/{fname}": BIG_WHEEL})
    code = read_bundle_code(io.BytesIO(tar), pypi=pypi)
    assert code.complete
    assert not read_bundle_code(io.BytesIO(_tar({**NO_WHEELS, f"wheels/{fname}": BIG_WHEEL + b"\0"})), pypi=pypi).complete
    other = "mystery-1.0-py3-none-any.whl"  # on no index (PyPI 200 without it, the PyTorch index 403)
    assert not read_bundle_code(io.BytesIO(_tar({**NO_WHEELS, f"wheels/{other}": BIG_WHEEL})), pypi=pypi).complete


def test_a_large_data_text_file_outside_the_code_is_shown_by_its_head():
    from detector_eval.code_review import DATA_HEAD_BYTES

    merges = ("#version: 0.2\n" + "Ġ t\n" * 200_000).encode()
    code = read_bundle_code(io.BytesIO(_tar({**BUNDLE, "weights/merges.txt": merges})))
    assert code.complete and len(code.files["weights/merges.txt"].encode()) <= DATA_HEAD_BYTES
    assert code.files["weights/merges.txt"].startswith("#version")
    big_src = b"x = 1\n" * 200_000  # the code itself is never cut to a head
    assert not read_bundle_code(io.BytesIO(_tar({**BUNDLE, "src/big.py": big_src}))).complete
    assert not read_bundle_code(io.BytesIO(_tar({**BUNDLE, "lib/big.py": big_src}))).complete


def test_a_kernel_wheel_identical_to_its_official_github_release_is_not_read(monkeypatch):
    import hashlib

    import httpx

    import detector_eval.code_review as cr
    from detector_eval.code_review import PypiIndex

    monkeypatch.setattr(cr, "MAX_WHEEL_BYTES", 100)
    fname = "flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
    seen = []

    def handler(req):
        u = str(req.url)
        seen.append(u)
        if u.endswith("/repos/Dao-AILab/flash-attention/releases/tags/v2.8.3"):
            return httpx.Response(200, json={"assets": [{"name": fname, "size": len(BIG_WHEEL),
                                  "digest": "sha256:" + hashlib.sha256(BIG_WHEEL).hexdigest()}]})  # fmt: skip
        return httpx.Response(404)

    pypi = PypiIndex(client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert read_bundle_code(io.BytesIO(_tar({**NO_WHEELS, f"wheels/{fname}": BIG_WHEEL})), pypi=pypi).complete
    assert not read_bundle_code(io.BytesIO(_tar({**NO_WHEELS, f"wheels/{fname}": BIG_WHEEL[:-1] + bytes([BIG_WHEEL[-1] ^ 1])})),
                                pypi=pypi).complete  # fmt: skip
    seen.clear()  # a project not in the list never asks GitHub
    read_bundle_code(io.BytesIO(_tar({**NO_WHEELS, "wheels/other-1.0+x-py3-none-any.whl": BIG_WHEEL})), pypi=pypi)
    assert not any("api.github.com" in u for u in seen)
