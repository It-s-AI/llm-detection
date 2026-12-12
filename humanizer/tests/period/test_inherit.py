"""A rebuilt period that inherits its English part from the abandoned build (period/inherit.py)."""

import json
from collections import Counter

import pytest

from humanizer_eval.detectors.cache import DetectorCache
from humanizer_eval.detectors.vendors import Extracted, VendorDetector
from humanizer_eval.evaluation.context import load_period
from humanizer_eval.evaluation.runners import PrefilledRunner, RunOutput
from humanizer_eval.period import inherit as inh
from humanizer_eval.period.build import build_period, save_period
from humanizer_eval.period.crypto import decrypt_at_rest
from humanizer_eval.period.lifecycle import Lifecycle
from humanizer_eval.period.merkle import leaf_hash, merkle_root
from humanizer_eval.period.pool_adapter import PoolAdapter
from humanizer_eval.period.reveal import verify_reveal, write_reveal
from humanizer_eval.period.seed import commitment
from humanizer_eval.pool.store import PoolStore

from .test_arabic_period import BiLLM, _ar_rows, _multi, _rows
from .test_lifecycle import FakeChain, _p1
from .test_period import BLOCK, CFG, FakeLLM

KEY = b"k" * 32
OLD_SECRET, NEW_SECRET = b"o" * 32, b"n" * 32
NEW_BLOCK = "0x" + "cd" * 32


def _old_p4(tmp_path, n=12):
    """p4 as built on prod: English only (a config without ``languages``)."""
    r = build_period(
        "p4", OLD_SECRET, BLOCK, PoolAdapter(PoolStore(_rows("en"))), FakeLLM(), CFG, n=n, workers=2
    )
    r.manifest["block"] = 100
    d = tmp_path / "old-p4"
    save_period(r, d, KEY)
    (d / "secret.hex").write_text(OLD_SECRET.hex())
    return d, r


def _data(d):
    return json.loads(decrypt_at_rest(KEY, (d / "dataset.enc").read_bytes()))


class RecLLM(BiLLM):
    def __init__(self):
        super().__init__()
        self.calls = []

    def chat(self, model, messages, **kw):
        self.calls.append((kw.get("purpose"), messages[-1]["content"]))
        return super().chat(model, messages, **kw)


def _rebuild(tmp_path, old_dir, llm=None):
    part = inh.load_inherited(old_dir, KEY, "en", period_id="p4")
    llm = llm or RecLLM()
    r = build_period("p4", NEW_SECRET, NEW_BLOCK, _multi(), llm, CFG, n=999, workers=2, inherit={"en": part})
    out = tmp_path / "p4"
    save_period(r, out, KEY)
    (out / "secret.hex").write_text(NEW_SECRET.hex())
    inh.write_inherited_secrets({"en": part}, out)
    return r, out, llm


def test_the_default_path_is_unchanged():
    """No ``inherit``: the same result as before (the golden values of the English-only and mixed builds are
    in test_arabic_period.py); ``inherit=None`` and ``{}`` are the default."""
    a = build_period("p1", b"s" * 32, BLOCK, _multi(), BiLLM(), CFG, n=10, workers=2)
    for inherit in (None, {}):
        b = build_period("p1", b"s" * 32, BLOCK, _multi(), BiLLM(), CFG, n=10, workers=2, inherit=inherit)
        assert b.items == a.items and b.manifest["merkle_root"] == a.manifest["merkle_root"]
        assert "inherited" not in b.manifest


def test_inherited_english_items_are_the_old_ones_byte_for_byte(tmp_path):
    old_dir, _old = _old_p4(tmp_path)
    _r, out, llm = _rebuild(tmp_path, old_dir)
    old_data, new_data = _data(old_dir), _data(out)
    en = [it for it in new_data["items"] if it["lang"] == "en"]
    # identical but for the lang tags a mixed build sets on every item
    stripped = [inh._untag_item(it) for it in en]
    assert json.dumps(stripped, sort_keys=True) == json.dumps(old_data["items"], sort_keys=True)
    assert all(it["slot"]["lang"] == "en" for it in en)
    assert [h["id"] for h in new_data["human_ref"] if h["lang"] == "en"] == [
        h["id"] for h in old_data["human_ref"]
    ]
    # nothing English was generated again: every generation of the rebuild was asked in Arabic
    gens = [u for p, u in llm.calls if p == "period:generate"]
    assert gens and all("كلمة" in u for u in gens)
    assert all("Modern Standard Arabic" in s for s in llm.systems)  # topics: Arabic ones only


def test_arabic_items_are_drawn_from_the_new_seed_with_a_count_matching_english(tmp_path):
    old_dir, old = _old_p4(tmp_path, n=12)
    r, _out, _ = _rebuild(tmp_path, old_dir)
    m = r.manifest
    n_en = len(old.items)
    assert m["lang_counts"] == {"en": n_en, "ar": n_en} and m["lang_requested"] == {"en": n_en, "ar": n_en}
    assert m["n_items"] == 2 * n_en and m["n_requested"] == 2 * n_en  # --n is ignored
    assert Counter(h["lang"] for h in r.human_ref) == {"en": len(old.human_ref), "ar": n_en}
    # the Arabic slots are exactly those a full mixed build from the new seed draws (lang_seed(seed, "ar"))
    full = build_period("p4", NEW_SECRET, NEW_BLOCK, _multi(), BiLLM(), CFG, n=2 * n_en, workers=2)
    slot = lambda its: [it["slot"] for it in its if it["lang"] == "ar"]  # noqa: E731
    assert slot(r.items) == slot(full.items)
    # same layout as a full build: English first, then Arabic, every item with the same keys
    assert [it["lang"] for it in r.items] == ["en"] * n_en + ["ar"] * n_en
    assert {tuple(sorted(it)) for it in r.items} == {tuple(sorted(it)) for it in full.items}
    assert {tuple(sorted(it["slot"])) for it in r.items} == {tuple(sorted(it["slot"])) for it in full.items}
    assert len({it["id"] for it in r.items if it["lang"] == "ar"} & {it["id"] for it in old.items}) == 0


@pytest.mark.parametrize(("shares", "n_en", "want"), [({"en": 0.5, "ar": 0.5}, 484, {"ar": 484}),
                                                      ({"en": 0.75, "ar": 0.25}, 300, {"ar": 100}),
                                                      ({"en": 1.0, "ar": 0.0}, 300, {})])  # fmt: skip
def test_fresh_counts_follow_the_shares_relative_to_the_inherited_ones(shares, n_en, want):
    assert inh.fresh_slots({"en": n_en}, shares) == want


def test_the_commitment_covers_every_item_and_the_reveal_checks_the_inherited_part(tmp_path):
    old_dir, old = _old_p4(tmp_path)
    _r, out, _ = _rebuild(tmp_path, old_dir)
    data = _data(out)
    m = json.loads((out / "manifest.json").read_text())
    root = merkle_root(
        [leaf_hash(it) for it in data["items"]]
        + [leaf_hash({"human_id": h["id"]}) for h in data["human_ref"]]
    )
    assert root.hex() == m["merkle_root"] != old.manifest["merkle_root"]
    assert m["commitment"] == commitment(NEW_SECRET) and m["block_hash"] == NEW_BLOCK
    rec = m["inherited"]["en"]
    assert rec["commitment"] == commitment(OLD_SECRET) and rec["merkle_root"] == old.manifest["merkle_root"]
    assert rec["whole"] and rec["lang_tagged"] and rec["lang_items"] == len(old.items)
    # the reveal publishes the old secret and anyone recomputes the old root from the inherited items
    hs = {"ids": [h["id"] for h in data["human_ref"]], "scores": {"c": [0.1] * len(data["human_ref"])}}
    write_reveal("p4", period_dir=out, submissions_dir=tmp_path / "none", king_runs=[], human_scores=hs, key=KEY,
                 out_dir=tmp_path / "reveal")  # fmt: skip
    res = verify_reveal(tmp_path / "reveal")
    assert res["ok"], res["failures"]
    assert any("recompute the old Merkle root" in c for c in res["checks"])
    assert any("H(old secret)" in c for c in res["checks"])
    # a tampered inherited item is caught
    rv = tmp_path / "reveal"
    ds = json.loads((rv / "dataset.json").read_text())
    ds["items"][0]["text"] += " x"
    _ok, bad = inh.check_inherited(m, ds["items"], ds["human_ref"], rv)
    assert bad


def test_only_the_same_period_and_an_intact_build_are_inherited(tmp_path):
    old_dir, _ = _old_p4(tmp_path)
    with pytest.raises(ValueError, match="not 'p5'"):
        inh.load_inherited(old_dir, KEY, "en", period_id="p5")
    with pytest.raises(ValueError, match="no 'ar' part"):
        inh.load_inherited(old_dir, KEY, "ar", period_id="p4")
    m = json.loads((old_dir / "manifest.json").read_text())
    (old_dir / "manifest.json").write_text(json.dumps({**m, "merkle_root": "00" * 32}))
    with pytest.raises(ValueError, match="Merkle root"):
        inh.load_inherited(old_dir, KEY, "en", period_id="p4")


class CountingDetector(VendorDetector):
    """A vendor adapter with the real cache path (cache -> call -> cache); counts the paid calls."""

    name = "mock"

    def __init__(self, cache):
        super().__init__(None, ledger=None, cache=cache)
        self.sent = []

    def _call(self, text):
        self.sent.append(text)
        return {"p": (len(text) % 97) / 97}

    def _extract(self, payload):
        return Extracted(payload["p"], {"p": payload["p"]}, "v1", payload)


def test_inherited_human_texts_hit_the_detector_cache(tmp_path):
    old_dir, old = _old_p4(tmp_path)
    r, out, _ = _rebuild(tmp_path, old_dir)
    texts = {row["text_id"]: row["text"] for row in _rows("en") + _ar_rows()}
    det = CountingDetector(DetectorCache(tmp_path / "cache.sqlite"))
    load_period(
        old_dir,
        KEY,
        human_texts=texts,
        detectors={"mock": det},
        human_cache=old_dir / "human_scores.mock.enc",
    )
    assert len(det.sent) == len(old.human_ref)  # the old build's H, scored once
    det.sent.clear()
    ctx = load_period(
        out, KEY, human_texts=texts, detectors={"mock": det}, human_cache=out / "human_scores.mock.enc"
    )
    ar = [h for h in r.human_ref if h["lang"] == "ar"]
    assert sorted(det.sent) == sorted(texts[h["id"]] for h in ar)  # only the Arabic texts are paid for
    old_scores = {i: s for i, s in zip(ctx.human_ids, ctx.human_scores["mock"], strict=True)}
    assert all(old_scores[h["id"]] == (len(texts[h["id"]]) % 97) / 97 for h in old.human_ref)


def test_the_kings_inherited_outputs_are_replayed_and_the_rest_run():
    class Inner:
        def __init__(self):
            self.got = None

        def run(self, sub, items, seed, workdir):
            self.got = [it["id"] for it in items]
            return RunOutput("ok", {it["id"]: "new " + it["id"] for it in items}, 12.0)

    inner = Inner()
    items = [{"id": "e1"}, {"id": "e2"}, {"id": "a1"}]
    out = PrefilledRunner({"e1": "old e1", "e2": "old e2"}, inner).run(None, items, 7, None)
    assert inner.got == ["a1"] and out.outputs == {"e1": "old e1", "e2": "old e2", "a1": "new a1"}
    assert out.meta["prefilled"] == 2 and out.pod_seconds == 12.0
    only = PrefilledRunner({"e1": "x"}, inner).run(None, [{"id": "e1"}], 7, None)
    assert only.outputs == {"e1": "x"} and only.pod_seconds == 0.0


def test_king_outputs_are_collected_from_the_old_period_and_bound_to_that_king(tmp_path):
    from humanizer_eval.evaluation.context import KingRun
    from humanizer_eval.evaluation.pipeline import SubmissionStore

    old_state = tmp_path / "intake" / "periods" / ".p4.abandoned-1"
    SubmissionStore(old_state / "submissions", KEY).save_run(
        "k1-kingrun-x", RunOutput("ok", {"e1": "o1", "e2": "o2"})
    )
    KingRun("k1", "hk", ["e1", "e2"], [1, 1], {"c": [0.1, 0.2]}, record_id="k1-kingrun-x").save(
        old_state / "king_run.c.enc", KEY
    )
    ko = inh.collect_king_outputs(old_state, KEY, "c", ["e1", "e3"])
    assert ko == {"submission_id": "k1", "record_id": "k1-kingrun-x", "outputs": {"e1": "o1"}}
    inh.save_king_outputs(tmp_path, KEY, ko)
    assert inh.load_king_outputs(tmp_path, KEY, "k1") == {"e1": "o1"}
    assert inh.load_king_outputs(tmp_path, KEY, "k2") is None  # another king now: run on everything


# --------------------------------------------------------------------------- the lifecycle
def _built_world(tmp_path):
    d = tmp_path / "periods"
    _p1(d)
    clock, chain = [1_000_000.0], FakeChain()

    def builder(pid, secret, bh, block):
        (d / pid).mkdir()
        (d / pid / "manifest.json").write_text("{}")
        (d / pid / "LOADED").touch()
        return {"commitment": commitment(secret), "block_hash": bh, "merkle_root": "mr-" + secret.hex()[:6],
                "n_items": 7}  # fmt: skip

    lc = Lifecycle(d, chain, builder, now=lambda: clock[0])
    lc.step()  # adopt p1, commit p2
    chain.h = 10**6
    assert lc.step() == ["built p2"]
    return lc, d, clock, chain


def test_a_built_next_period_is_abandoned_and_recommitted_with_its_inheritance_public(tmp_path):
    lc, d, _clock, _chain = _built_world(tmp_path)
    old = lc.schedule()["periods"]["p2"]
    info = lc.abandon_built("add Arabic", ["en"], extra={"king_outputs": True})
    assert not (d / "p2").exists() and (d / info["from"] / "manifest.json").exists()
    assert not (d / "NEXT").exists()
    sch = lc.schedule()
    assert sch["next"] is None and sch["abandoned"][0]["merkle_root"] == old["merkle_root"]
    assert sch["abandoned"][0]["inherited_by_rebuild"] == ["en"]
    f = inh.read_inherit_file(d, "p2")
    assert f["commitment"] == old["commitment"] and f["king_outputs"] and f["from"] == info["from"]
    out = lc.step()
    assert out[0].startswith("committed p2")
    rec = lc.schedule()["periods"]["p2"]
    # the choice to inherit is public with the new commitment, before its seed block
    assert rec["commitment"] != old["commitment"]
    assert rec["inherits"] == {
        "en": {"period": "p2", "commitment": old["commitment"], "merkle_root": old["merkle_root"]}
    }


def test_a_started_or_unbuilt_period_is_never_abandoned_as_built(tmp_path):
    lc, _d, _clock, _chain = _built_world(tmp_path)
    lc.abandon_built("once")
    with pytest.raises(RuntimeError, match="no built next period"):
        lc.abandon_built("twice")  # the new commitment is not built yet


def test_the_builder_refuses_an_inheritance_not_published_with_the_commitment(tmp_path):
    old_dir, _ = _old_p4(tmp_path)
    d = tmp_path / "periods"
    d.mkdir()
    old_dir.rename(d / ".p4.abandoned-1")
    sch = {"periods": {"p4": {"commitment": "c-new"}}}
    (d / "schedule.json").write_text(json.dumps(sch))
    assert inh.resolve_inherit(d, "p4", KEY) is None  # nothing asked: a normal build
    inh.inherit_file(d, "p4").write_text(json.dumps({"from": ".p4.abandoned-1", "langs": ["en"],
                                                     "commitment": commitment(OLD_SECRET)}))  # fmt: skip
    with pytest.raises(RuntimeError, match="disagree"):  # written after the commitment: refused
        inh.resolve_inherit(d, "p4", KEY)
    sch["periods"]["p4"]["inherits"] = {"en": {"period": "p4", "commitment": commitment(OLD_SECRET)}}
    (d / "schedule.json").write_text(json.dumps(sch))
    parts = inh.resolve_inherit(d, "p4", KEY)
    assert list(parts) == ["en"] and parts["en"].secret_hex == OLD_SECRET.hex()


def test_the_server_reloads_a_period_rebuilt_under_the_same_id(tmp_path):
    from humanizer_eval.intake.worker import CurrentPeriod

    d = tmp_path / "periods"
    (d / "p4").mkdir(parents=True)
    (d / "p4" / "manifest.json").write_text('{"v": 1}')
    (d / "CURRENT").write_text("p3\n")
    (d / "NEXT").write_text("p4\n")
    loads = []

    def loader(p):
        loads.append(json.loads((p / "manifest.json").read_text())["v"])
        return loads[-1]

    cp = CurrentPeriod(d, loader)
    assert cp.upcoming() == 1 and cp.upcoming() == 1 and loads == [1]
    (d / "p4").rename(d / ".p4.abandoned-1")
    (d / "p4").mkdir()
    (d / "p4" / "manifest.json").write_text('{"v": 2}')
    assert cp.upcoming() == 2 and loads == [1, 2]


def test_subset_part_draws_by_genre_with_the_seed():
    from collections import Counter

    from humanizer_eval.period.inherit import InheritedPart, subset_part

    items = [{"id": f"i{k}", "lang": "ar", "slot": {"genre": g, "cluster_id": k % 3, "length_bin": "a",
              "register": "formal", "lang": "ar"}, "text": f"t{k}"}
             for k, g in enumerate(["academic"] * 60 + ["essay"] * 30 + ["news"] * 10)]  # fmt: skip
    human = [{"id": f"h{k}", "genre": it["slot"]["genre"], "cluster_id": it["slot"]["cluster_id"],
              "length_bin": "a", "register": "formal", "lang": "ar"} for k, it in enumerate(items)]  # fmt: skip
    part = InheritedPart("ar", "src", {"period_id": "p4"}, items, human, True, False)
    a = subset_part(part, 50, 7)
    b = subset_part(part, 50, 7)
    c = subset_part(part, 50, 8)
    assert [it["id"] for it in a.items] == [it["id"] for it in b.items]  # the seed decides, nothing else
    assert [it["id"] for it in a.items] != [it["id"] for it in c.items]
    assert Counter(it["slot"]["genre"] for it in a.items) == {"academic": 30, "essay": 15, "news": 5}
    assert len(a.human_ref) == 50 and not a.whole and a.taken_from == 100 and a.record()["subset_of"] == 100
    assert Counter(h["genre"] for h in a.human_ref) == {"academic": 30, "essay": 15, "news": 5}
    assert subset_part(part, 200, 7) is part  # asking for more keeps the whole part
