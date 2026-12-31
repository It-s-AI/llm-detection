"""The detector competition's intake pieces: price card in the intake, private archive, leaderboard, weights."""

import hashlib
import json
import os
import stat
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from nacl.signing import SigningKey

from detector_eval import leaderboard as dlb
from detector_eval.context import CurrentDetectorPeriod, DetectorPeriod, load_period, period_seed
from detector_eval.kings import PrivateArchive, decrypt_file, encrypt_file
from detector_eval.period import write
from detector_eval.weights import DETECTOR_SHARE, detector_weights
from humanizer_eval.billing import Accounts, BillingService, PriceCard
from humanizer_eval.evaluation.pipeline import SubmissionStore
from humanizer_eval.intake import IntakeService, SubmissionQueue
from humanizer_eval.intake.archive import ArchiveError
from humanizer_eval.publish.leaderboard import LeaderboardError
from humanizer_eval.scoring.crown import KingState

CARD = Path(__file__).resolve().parents[2] / "configs" / "detector_price_card.json"
HUMANIZER_CARD = Path(__file__).resolve().parents[2] / "configs" / "price_card.json"
KEY = b"q" * 32


def _ctx():
    items = [{"id": f"p-{k}", "text": "a b c d"} for k in range(10)]
    gold = {it["id"]: {"labels": [0, 0, 1, 1], "label": True} for it in items}
    return DetectorPeriod("p", items, gold, seed=1)


# --- price card and intake ------------------------------------------------------------------------
def test_intake_info_and_quote_are_the_review_and_the_pod(tmp_path):
    billing = BillingService(PriceCard.load(CARD), Accounts(tmp_path / "b.sqlite"))
    ctx = _ctx()
    svc = IntakeService(SubmissionQueue(tmp_path / "q.sqlite"), billing, lambda: ctx,
                        lambda pid: SubmissionStore(tmp_path / pid, KEY), lambda hk: 0,
                        about={"competition": "detector"})  # fmt: skip
    info = svc.info()
    assert info["crown_detectors"] == [] and info["n_inputs"] == 10
    assert info["quote_total_usdc"] == "11.00" and info["competition"] == "detector"
    q = billing.make_quote("5F", ctx.input_words(), detectors=svc._card_detectors(ctx))
    assert [i["item"] for i in q["items"]] == ["code_review", "lium:h100"] and q["hold_cents"] == 1100


def test_humanizer_card_still_has_judges_and_detectors():
    from humanizer_eval.billing.prices import quote

    card = PriceCard.load(HUMANIZER_CARD)
    items = [i.item for i in quote(card, [100, 200]).items]
    assert "judges" in items and any(i.startswith("detector:") for i in items) and items[-1] == "lium:h100"


def test_statement_charges_pod_hours_only():
    from humanizer_eval.billing.prices import statement

    st = statement(PriceCard.load(CARD), detector_words={}, judge_tokens={}, pod_hours=1.0)
    assert [(i.item, i.amount_cents) for i in st.items] == [("lium:h100", 450)]


# --- period context -------------------------------------------------------------------------------
def test_current_period_reads_CURRENT(tmp_path):
    from detector_eval.period import assemble

    rows = [{"text_auged": "x y z", "auged_segmentation_labels": [0, 1, 1], "label": True, "model_name": "m",
             "mode": "ai"} for _ in range(5)]  # fmt: skip
    items, gold, man = assemble(rows, seed=1, period_id="d1")
    write(tmp_path / "d1", items, gold, man, KEY)
    (tmp_path / "CURRENT").write_text("d1\n")
    ctx = CurrentDetectorPeriod(tmp_path, KEY)()
    assert ctx.period_id == "d1" and ctx.n == 5 and ctx.seed == period_seed("d1")
    assert ctx.h_id == load_period(tmp_path / "d1", KEY).h_id
    (tmp_path / "CURRENT").write_text("../etc")
    with pytest.raises(RuntimeError):
        CurrentDetectorPeriod(tmp_path, KEY)()


def test_a_revealed_period_is_never_served_and_serving_marks_it(tmp_path):
    from detector_eval.context import REVEALED, SERVED
    from detector_eval.period import assemble

    rows = [{"text_auged": "x y z", "auged_segmentation_labels": [0, 1, 1], "label": True, "model_name": "m",
             "mode": "ai"} for _ in range(5)]  # fmt: skip
    items, gold, man = assemble(rows, seed=1, period_id="d1")
    write(tmp_path / "d1", items, gold, man, KEY)
    (tmp_path / "CURRENT").write_text("d1\n")
    assert not (tmp_path / "d1" / SERVED).exists()
    CurrentDetectorPeriod(tmp_path, KEY)()
    assert (tmp_path / "d1" / SERVED).exists()
    (tmp_path / "d1" / REVEALED).write_text("x")
    with pytest.raises(RuntimeError, match="revealed"):
        CurrentDetectorPeriod(tmp_path, KEY)()


def test_a_pinned_period_has_the_same_checks(tmp_path):
    from detector_eval.context import REVEALED, SERVED, FixedDetectorPeriod
    from detector_eval.period import assemble

    rows = [{"text_auged": "x y z", "auged_segmentation_labels": [0, 1, 1], "label": True, "model_name": "m",
             "mode": "ai"} for _ in range(5)]  # fmt: skip
    items, gold, man = assemble(rows, seed=1, period_id="d1")
    write(tmp_path / "d1", items, gold, man, KEY)
    (tmp_path / "CURRENT").write_text("d2\n")  # CURRENT names another period
    p = FixedDetectorPeriod(tmp_path, "d1", KEY)
    assert p().period_id == "d1" and (tmp_path / "d1" / SERVED).exists()
    (tmp_path / "d1" / REVEALED).write_text("x")
    with pytest.raises(RuntimeError, match="revealed"):
        p()


# --- private archive (closed source) --------------------------------------------------------------
def _http(data: bytes):
    return httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=data)))


def test_private_archive_keeps_only_ciphertext(tmp_path, monkeypatch):
    import detector_eval.kings as kings

    monkeypatch.setattr(kings, "CHUNK", 7)  # several chunks
    data = b"the king's weights " * 5
    sha = hashlib.sha256(data).hexdigest()
    arch = PrivateArchive(tmp_path / "arch", KEY, http=_http(data))
    p = arch.store("s1", "https://hf.example/b.tar", sha, 10_000)
    assert arch.has("s1") and arch.ids() == ["s1"]
    assert not (tmp_path / "arch" / "s1" / "bundle.tar").exists()  # no plaintext left
    assert data not in p.read_bytes() and b"weights" not in p.read_bytes()
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(tmp_path / "arch").st_mode) == 0o700
    out = arch.open_to("s1", tmp_path / "plain.tar")
    assert out.read_bytes() == data
    with pytest.raises(PermissionError):
        arch.publish_url("s1")


def test_private_archive_after_a_kill_mid_store(tmp_path):
    data = b"the king's weights"
    sha = hashlib.sha256(data).hexdigest()
    arch = PrivateArchive(tmp_path / "arch", KEY, http=_http(data))
    d = tmp_path / "arch" / "s1"
    d.mkdir(parents=True)
    encrypt_file(KEY, _write(d / "bundle.tar", data), arch.path("s1"))  # killed before sha256 and the unlink
    assert not arch.has("s1")  # not crowned on a bundle that cannot be re-run
    arch.store("s1", "https://hf.example/b.tar", sha, 10_000)
    assert arch.has("s1") and not (d / "bundle.tar").exists()
    assert arch.open_to("s1", tmp_path / "p.tar").read_bytes() == data
    _write(d / "bundle.tar", data)  # a plaintext left after the store finished: removed on the next store
    arch.store("s1", "https://hf.example/b.tar", sha, 10_000)
    assert not (d / "bundle.tar").exists()
    _write(d / "bundle.tar", data)  # or at the worker's start
    assert arch.remove_plaintext() == ["s1"] and not (d / "bundle.tar").exists() and arch.has("s1")


def _write(p, data):
    p.write_bytes(data)
    return p


def test_private_archive_refuses_a_changed_bundle(tmp_path):
    arch = PrivateArchive(tmp_path / "arch", KEY, http=_http(b"other bytes"))
    with pytest.raises(ArchiveError):
        arch.store("s1", "https://hf.example/b.tar", "0" * 64, 10_000)
    assert not arch.has("s1")


def test_encrypt_roundtrip_detects_tampering(tmp_path):
    src = tmp_path / "a"
    src.write_bytes(os.urandom(1000))
    sha = encrypt_file(KEY, src, tmp_path / "a.enc")
    assert decrypt_file(KEY, tmp_path / "a.enc", tmp_path / "b") == sha
    blob = bytearray((tmp_path / "a.enc").read_bytes())
    blob[-1] ^= 1
    (tmp_path / "a.enc").write_bytes(bytes(blob))
    with pytest.raises(Exception):  # noqa: B017 (nacl's CryptoError)
        decrypt_file(KEY, tmp_path / "a.enc", tmp_path / "c")


# --- leaderboard ----------------------------------------------------------------------------------
def _state():
    t = datetime(2026, 12, 17, tzinfo=UTC)
    st = KingState.initial("baseline-identity", "owner-baseline", t)
    for k, hk in enumerate(["5A", "5B", "5C", "5D"]):
        st.apply_crown(f"s{k}", hk, t.replace(hour=k + 1), 0.01, registered_at=k)
    return st


def test_leaderboard_hotkeys_and_scores_only():
    p = dlb.build_payload(_state(), lambda sid: {"s3": 0.81, "s2": 0.8, "s1": 0.79}.get(sid), now=1000.0)
    assert p["schema"] == "sn32-detector-leaderboard/1" and p["mechid"] == 2
    assert p["kings"] == ["5D", "5C", "5B"] and p["shares_bp"] == [8500, 1000, 500]
    assert [s["S"] for s in p["scores"]] == [0.81, 0.8, 0.79]
    body = json.dumps(p)
    assert "s3" not in body.replace('"S"', "") and "submission_id" not in body  # no ids, repos or links
    sk = SigningKey.generate()
    env = dlb.sign(p, sk)
    got = dlb.verify(env, sk.verify_key.encode().hex(), netuid=32, now=1001.0)
    assert got["kings"] == ["5D", "5C", "5B"]


def test_leaderboard_baseline_reign_pays_nobody():
    st = KingState.initial("baseline-identity", "owner-baseline", datetime(2026, 12, 17, tzinfo=UTC))
    p = dlb.build_payload(st, lambda sid: None, now=1000.0)
    assert p["kings"] == [] and p["scores"] == []


def test_leaderboard_verify_rejects_humanizer_schema_and_extra_fields():
    sk = SigningKey.generate()
    pk = sk.verify_key.encode().hex()
    p = dlb.build_payload(_state(), lambda sid: 0.8, now=1000.0)
    bad = {**p, "schema": "sn32-humanizer-leaderboard/2"}
    with pytest.raises(LeaderboardError):
        dlb.verify(dlb.sign(bad, sk), pk, netuid=32, now=1001.0)
    leak = {**p, "scores": [{**s, "repo": "x/y"} for s in p["scores"]]}
    with pytest.raises(LeaderboardError):
        dlb.verify(dlb.sign(leak, sk), pk, netuid=32, now=1001.0)
    with pytest.raises(LeaderboardError):
        dlb.verify(dlb.sign(p, sk), pk, netuid=32, now=1000.0 + 4 * 3600)  # expired


# --- weights (DD-02: 50/50 with the humanizer) -----------------------------------------------------
def test_detector_weights_are_half_of_all():
    assert DETECTOR_SHARE == 0.5
    p = {"kings": ["5D", "5C", "5B"]}
    assert detector_weights(p) == pytest.approx({"5D": 0.425, "5C": 0.05, "5B": 0.025})
    assert detector_weights({"kings": []}) == {}
    assert detector_weights(None) == {}


# --- the random baseline king -------------------------------------------------------------------------
def test_random_baseline_is_per_word_and_does_not_depend_on_batching():
    import importlib.util

    p = Path(__file__).resolve().parents[2] / "scripts" / "make_detector_baselines.py"
    spec = importlib.util.spec_from_file_location("mdb", p)
    mdb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mdb)
    ns: dict = {}
    exec(mdb.RANDOM_SRC, ns)  # the bundle's detect.py
    texts = ["one two three", "a b", "one two three"]
    a = ns["detect"](texts)
    assert [len(x) for x in a] == [3, 2, 3] and all(0.0 <= v < 1.0 for x in a for v in x)
    assert a[0] == a[2] == ns["detect"](["one two three"])[0]  # seeded by the text
    assert a[0][:2] != a[1]
