"""Payments in TAO kept as USDC (billing/tao.py), on an in-memory Bittensor EVM + bridge + Base."""

import contextlib
import hashlib

import pytest

from humanizer_eval.billing import Accounts, BillingService
from humanizer_eval.billing.evm import SignedTx
from humanizer_eval.billing.tao import (
    CENT_USDC,
    MAX_REVERTS,
    WEI,
    TaoConfig,
    TaoRail,
    h160_mirror,
    ss58,
    ss58_pubkey,
)
from humanizer_eval.intake.client import SeedSigner

from .test_billing import CARD

COLD = SeedSigner(b"\x11" * 32).ss58_address  # where the miner wants its refund (any address)
HK = SeedSigner(b"\x12" * 32).ss58_address
PRICE = 200.0  # USDC per TAO (small trade)
ETH = 2000.0
BRIDGE_OUT_COST = 5 * 10**15  # 0.005 TAO kept back by a deposit for the bridge
BRIDGE_IN_FEE = 2 * 10**15  # 0.002 ETH for a refund's CCIP message
FINNEY_GAS = 10**15  # 0.001 TAO of Bittensor EVM gas to claim a booked exit and send it on


class FakeRoute:
    """Deposits on Bittensor EVM, a bridge that delivers after ``lag`` looks, Base pools paying ``1 - impact``
    of the small-trade price. Transactions take effect when sent and are mined after ``mine_after`` looks."""

    def __init__(self):
        self.bt = {}  # deposit h160 -> wei
        self.usdc = 0  # treasury on Base
        self.tao = 0
        self.impact = 0.003
        self.txs, self.pending = {}, {}
        self.mine_after = 0
        self.lag = 0
        self.revert_next = False
        self.revert_always = False
        self.send_fails = 0
        self.paused = False
        self.messages = {}  # message id -> [looks left, wei, pubkey or None, delivered]
        self.delivered = []  # (pubkey, wei) delivered on Finney
        self.n = 0
        self.liquid_exit = True  # False: the hub books the TAO for the treasury to claim (as on mainnet)
        self.claimable = 0
        self.bt_treasury = 0  # the treasury's TAO on Bittensor EVM
        self.treasury = "0x" + "54" * 20

    def address_of(self, key):
        return "0x" + hashlib.sha256(key).hexdigest()[:40]

    def deposit_balance(self, a):
        return self.bt.get(a, 0)

    def bridge_ready(self):
        return not self.paused

    def bridge_out_cost(self, amount):
        return BRIDGE_OUT_COST

    def price(self):
        return PRICE

    def eth_usd(self):
        return ETH

    def quote_sell(self, wei):
        return int(wei / WEI * PRICE * (1 - self.impact) * 10**6)

    def quote_buy(self, usdc):
        return int(usdc / 10**6 / PRICE * (1 - self.impact) * WEI)

    def bridge_in_fee(self, wei, pub):
        return BRIDGE_IN_FEE

    def _tx(self, chain, **kw):
        self.n += 1
        h = f"0x{self.n:064x}"
        self.txs[h] = {"chain": chain, **kw}
        return SignedTx(h, "raw" + h)

    def bridge_out_tx(self, key, amount):
        return self._tx("bittensor", kind="out", frm=self.address_of(key), wei=amount)

    def sell_tx(self, wei, min_usdc):
        return self._tx("base", kind="sell", wei=wei, min=min_usdc)

    def buy_tx(self, usdc, min_wei):
        return self._tx("base", kind="buy", usdc=usdc, min=min_wei)

    def bridge_in_tx(self, wei, pub):
        return self._tx("base", kind="in", wei=wei, pub=pub)

    def send(self, chain, tx):
        if self.send_fails:
            self.send_fails -= 1
            raise RuntimeError("RPC 503")
        t = self.txs[tx.hash]
        assert t["chain"] == chain
        if "result" in t:
            return
        ok, out = not (self.revert_next or self.revert_always), {"usdc_in": 0, "tao_in": 0}
        self.revert_next = False
        if ok and t["kind"] == "out":
            ok = self.bt.get(t["frm"], 0) >= t["wei"] + BRIDGE_OUT_COST
            if ok:
                self.bt[t["frm"]] -= t["wei"] + BRIDGE_OUT_COST
                out["message_id"] = f"0xm{self.n}"
                self.messages[out["message_id"]] = [self.lag, t["wei"], None, False]
        elif ok and t["kind"] == "sell":
            got = self.quote_sell(t["wei"])
            ok = got >= t["min"] and self.tao >= t["wei"]
            if ok:
                self.tao -= t["wei"]
                self.usdc += got
                out["usdc_in"] = got
        elif ok and t["kind"] == "buy":
            got = self.quote_buy(t["usdc"])
            ok = got >= t["min"] and self.usdc >= t["usdc"]
            if ok:
                self.usdc -= t["usdc"]
                self.tao += got
                out["tao_in"] = got
        elif ok and t["kind"] == "claim":
            ok = self.claimable >= t["wei"] and self.bt_treasury >= FINNEY_GAS // 2
            if ok:
                self.bt_treasury += self.claimable - FINNEY_GAS // 2
                self.claimable = 0
        elif ok and t["kind"] == "fwd":
            ok = self.bt_treasury >= t["wei"] + FINNEY_GAS // 2
            if ok:
                self.bt_treasury -= t["wei"] + FINNEY_GAS // 2
                self.delivered.append((t["pub"], t["wei"]))
        elif ok and t["kind"] == "in":
            ok = self.tao >= t["wei"]
            if ok:
                self.tao -= t["wei"]
                out["message_id"] = f"0xr{self.n}"
                self.messages[out["message_id"]] = [self.lag, t["wei"], t["pub"], False]
        t["result"] = {"ok": ok, **out}
        self.pending[tx.hash] = self.mine_after

    def _mined(self, h):
        if h not in self.pending:
            return None
        if self.pending[h] > 0:
            self.pending[h] -= 1
            return None
        return self.txs[h]["result"]

    def bridge_out_result(self, h):
        r = self._mined(h)
        return None if r is None else {"ok": r["ok"], "message_id": r.get("message_id"), "from_block": 1}

    def swap_result(self, h):
        return self._mined(h)

    def bridge_in_result(self, h):
        r = self._mined(h)
        return None if r is None else {"ok": r["ok"], "message_id": r.get("message_id"), "from_block": 1}

    def _deliver(self, mid):
        m = self.messages[mid]
        if m[0] > 0:
            m[0] -= 1
            return None
        if not m[3]:
            m[3] = True
            if m[2] is None:
                self.tao += m[1]  # arrived on Base
            elif self.liquid_exit:
                self.delivered.append((m[2], m[1]))  # arrived on Finney
            else:
                self.claimable += m[1]
            m.append("liquid" if self.liquid_exit else "claimable")
        return True

    def arrived_on_base(self, mid, from_block):
        return self._deliver(mid)

    def treasury_usdc(self):
        return self.usdc

    def finney_outcome(self, mid, from_block):
        return None if self._deliver(mid) is None else self.messages[mid][4]

    def claimable_tao(self):
        return self.claimable

    def claim_tx(self, wei):
        return self._tx("bittensor", kind="claim", wei=wei)

    def forward_tx(self, wei, pub):
        return self._tx("bittensor", kind="fwd", wei=wei // 10**9 * 10**9, pub=pub)

    def bt_tx_ok(self, h):
        r = self._mined(h)
        return None if r is None else r["ok"]

    def treasury_bt_balance(self):
        return self.bt_treasury

    def finney_gas_wei(self):
        return FINNEY_GAS


def rail(tmp_path, route=None, **cfg):
    acc = Accounts(tmp_path / "b.sqlite")
    route = route or FakeRoute()
    t = [1_800_000_000.0]
    r = TaoRail(tmp_path / "tao.sqlite", route, b"m" * 32, acc, TaoConfig(**cfg), now=lambda: t[0])
    return r, route, acc, t


def send(r, route, hotkey, tao):
    d = r.deposit(hotkey)
    route.bt[d["evm_address"]] = route.bt.get(d["evm_address"], 0) + int(tao * WEI)


def settle_all(r, hotkey, n=10):
    got = 0
    for _ in range(n):
        with contextlib.suppress(Exception):
            got += r.collect(hotkey)
    return got


def test_one_deposit_address_per_hotkey_mirroring_its_evm_account(tmp_path):
    r, _, _, _ = rail(tmp_path)
    d = r.deposit(HK)
    assert d["address"] == ss58(h160_mirror(d["evm_address"]))
    assert r.deposit(HK) == d  # the same address again
    assert r.deposit(SeedSigner(b"\x13" * 32).ss58_address)["address"] != d["address"]


def test_h160_mirror_is_bittensors_mapping():
    assert h160_mirror("0x" + "00" * 20) == hashlib.blake2b(b"evm:" + bytes(20), digest_size=32).digest()


def test_tao_asked_covers_the_amount_the_buffer_and_the_bridge(tmp_path):
    r, _, _, _ = rail(tmp_path)
    wei = r.tao_for_cents(16_500)  # 165 USDC
    assert wei / WEI == pytest.approx(165 * 1.05 / PRICE + BRIDGE_OUT_COST * 1.05 / WEI, abs=1e-4)


@pytest.mark.parametrize("cents", [1, 100, 150])
def test_a_small_amount_asked_is_still_bridged_and_credited(tmp_path, cents):
    r, route, acc, _ = rail(tmp_path)
    send(r, route, HK, r.tao_for_cents(cents) / WEI)
    assert r.incoming(HK)
    assert settle_all(r, HK) >= cents and acc.balance(HK) >= cents


@pytest.mark.parametrize("cents", [1, 100])
def test_a_small_amount_asked_still_clears_the_minimum_when_the_bridge_cost_grows(tmp_path, cents, monkeypatch):
    r, route, acc, _ = rail(tmp_path)
    wei = r.tao_for_cents(cents)
    monkeypatch.setattr(route, "bridge_out_cost", lambda amount: BRIDGE_OUT_COST * 103 // 100)  # fee/gas up 3%
    send(r, route, HK, wei / WEI)
    assert r.incoming(HK)
    assert settle_all(r, HK) >= cents and acc.balance(HK) >= cents


def test_reverted_bridge_calls_are_counted_since_the_last_bridge_that_went_through(tmp_path):
    r, route, _acc, _ = rail(tmp_path)
    for _ in range(2):  # two reverts, then a bridge that goes through
        send(r, route, HK, 1.0)
        route.revert_next = True
        settle_all(r, HK, n=2)
        assert settle_all(r, HK) > 0
    send(r, route, HK, 1.0)
    route.revert_next = True
    settle_all(r, HK, n=2)
    assert settle_all(r, HK) > 0  # 3 reverts in all, never 3 in a row: not stopped
    reverts = [x for x in r.inbound(HK) if x["stage"] == "failed"]
    assert len(reverts) == 3


def test_each_deposit_is_bridged_whole_swapped_and_credited_in_usdc(tmp_path):
    r, route, acc, _ = rail(tmp_path)
    route.lag = 2
    send(r, route, HK, 1.0)
    assert r.collect(HK) == 0  # bridging
    assert r.pending_cents(HK) > 0
    cents = settle_all(r, HK)
    net = WEI - BRIDGE_OUT_COST
    assert cents == int(net / WEI * PRICE * (1 - route.impact) * 100)
    assert acc.balance(HK) == cents and route.usdc // CENT_USDC == cents and r.pending_cents(HK) == 0
    assert r.inbound(HK)[0]["stage"] == "done" and r.inbound(HK)[0]["usdc"] == f"{cents / 100:.2f}"
    send(r, route, HK, 0.5)  # a second deposit is its own conversion
    assert settle_all(r, HK) > 0 and len(r.inbound(HK)) == 2


def test_dust_and_a_paused_bridge_leave_the_tao_on_the_deposit(tmp_path):
    r, route, _acc, _ = rail(tmp_path)
    send(r, route, HK, 0.012)  # minus the bridge's cost: under 0.01 TAO
    assert settle_all(r, HK) == 0 and route.bt[r.deposit(HK)["evm_address"]] == int(0.012 * WEI)
    send(r, route, HK, 1.0)
    route.paused = True
    with pytest.raises(Exception, match="paused"):
        r.collect(HK)
    route.paused = False
    assert settle_all(r, HK) > 0


def test_a_bad_price_makes_the_swap_wait(tmp_path):
    r, route, acc, _ = rail(tmp_path)
    send(r, route, HK, 1.0)
    route.impact = 0.05
    assert settle_all(r, HK) == 0 and acc.balance(HK) == 0
    assert route.tao > 0  # arrived on Base, waits there
    route.impact = 0.003
    assert settle_all(r, HK) > 0


def test_restart_mid_way_credits_once(tmp_path):
    r, route, acc, t = rail(tmp_path)
    route.mine_after = 1
    send(r, route, HK, 1.0)
    r.collect(HK)
    r2 = TaoRail(tmp_path / "tao.sqlite", route, b"m" * 32, acc, TaoConfig(), now=lambda: t[0])
    got = settle_all(r2, HK)
    assert got > 0 and acc.balance(HK) == got and settle_all(r2, HK) == 0


def test_reverted_swap_is_retried(tmp_path):
    r, route, _acc, _ = rail(tmp_path)
    send(r, route, HK, 1.0)
    r.collect(HK)  # bridged; the arrival is seen on the next step, then the swap
    route.revert_next = True
    assert settle_all(r, HK) > 0


def test_a_swap_that_always_reverts_stops_after_max_reverts(tmp_path):
    """Every revert costs gas: a swap that keeps reverting is not sent on every pass forever."""
    r, route, acc, _ = rail(tmp_path)
    alerts = []
    r._alert = alerts.append
    send(r, route, HK, 1.0)
    r.collect(HK)  # the bridge goes through
    route.revert_always = True
    settle_all(r, HK, n=30)
    swaps = [t for t in route.txs.values() if t["kind"] == "sell"]
    assert len(swaps) == MAX_REVERTS and acc.balance(HK) == 0
    assert r.inbound(HK)[0]["stage"] == "stuck" and any("reverted 3 times" in a for a in alerts)


def test_a_refund_whose_buy_always_reverts_stops_after_max_reverts(tmp_path):
    b, r, route, _acc = _billing(tmp_path)
    send(r, route, HK, 1.0)
    settle_all(r, HK)
    route.revert_always = True
    with contextlib.suppress(Exception):
        b.refund(HK, "k-r", COLD, 5_000)  # drives the refund at once
    for _ in range(10):
        with contextlib.suppress(Exception):
            r.drive_refund("k-r")
    buys = [t for t in route.txs.values() if t["kind"] == "buy"]
    assert len(buys) == MAX_REVERTS and r.refund_state("k-r")["stage"] == "stuck"


def _billing(tmp_path, **cfg):
    r, route, acc, t = rail(tmp_path, **cfg)
    return BillingService(CARD, acc, r, now=lambda: t[0]), r, route, acc


def test_refund_at_the_current_rate_to_the_coldkey_minus_the_way_back(tmp_path):
    b, r, route, acc = _billing(tmp_path)
    send(r, route, HK, 1.0)
    credited = settle_all(r, HK)
    cost = BRIDGE_IN_FEE / WEI * ETH + FINNEY_GAS / WEI * PRICE + 0.05  # CCIP fee, claim gas, Base gas
    assert float(b.refund_quote(HK, COLD, 5_000)["cost_usdc"]) == pytest.approx(cost, abs=0.01)
    b.refund(HK, "k-1", COLD, 5_000)  # 50 USDC
    for _ in range(5):
        r.drive_refund("k-1")
    st = r.refund_state("k-1")
    assert st["stage"] == "delivered" and st["to"] == COLD
    ((pub, wei),) = route.delivered
    assert pub == ss58_pubkey(COLD)
    assert wei / WEI == pytest.approx((50 - cost) / PRICE * (1 - route.impact), rel=1e-4)
    assert st["tao_sent"] == pytest.approx(wei / WEI)
    assert acc.available(HK) == credited - 5_000
    assert b.refund(HK, "k-1", COLD, 5_000)["stage"] == "delivered"  # the same key: nothing new
    assert len(route.delivered) == 1


def test_refund_booked_by_the_bridge_is_claimed_and_sent_on(tmp_path):
    """Mainnet 2026-11-25: the hub booked the refund for the treasury instead of making the liquid exit."""
    b, r, route, _ = _billing(tmp_path)
    alerts = []
    r._alert = alerts.append
    route.liquid_exit = False
    send(r, route, HK, 1.0)
    settle_all(r, HK)
    route.mine_after = 1
    b.refund(HK, "k-c", COLD, 5_000)
    for _ in range(12):
        r.watch()
    # no TAO for gas on Bittensor EVM yet: it waits, says so once
    assert r.refund_state("k-c")["stage"] == "claimable" and len(alerts) == 1 and route.claimable > 0
    route.bt_treasury = 20 * FINNEY_GAS
    for _ in range(12):
        r.watch()
    st = r.refund_state("k-c")
    assert st["stage"] == "delivered" and route.claimable == 0
    ((pub, wei),) = route.delivered
    assert pub == ss58_pubkey(COLD) and wei == int(st["tao_sent"] * WEI) // 10**9 * 10**9
    assert route.bt_treasury >= 18 * FINNEY_GAS  # the gas float minus one claim and one transfer, plus dust
    assert len(alerts) == 1 and r.summary()["refunds"] == 1


def test_a_claim_taken_with_an_earlier_refund_is_sent_on_from_the_account(tmp_path):
    b, r, route, _ = _billing(tmp_path)
    route.liquid_exit, route.bt_treasury = False, 20 * FINNEY_GAS
    send(r, route, HK, 1.0)
    settle_all(r, HK)
    b.refund(HK, "k-a", COLD, 2_000)
    b.refund(HK, "k-b", COLD, 2_000)
    for k in ("k-a", "k-b"):  # both delivered (booked) before either is claimed
        while r.refund_state(k)["stage"] in ("sent", "bridging", "bought", "buying", "new"):
            r.drive_refund(k)
            if r.refund_state(k)["stage"] == "claimable":
                break
    for _ in range(6):
        r.watch()
    assert [r.refund_state(k)["stage"] for k in ("k-a", "k-b")] == ["delivered", "delivered"]
    assert len(route.delivered) == 2 and route.claimable == 0


def test_refund_too_small_for_the_way_back_fails_and_keeps_the_money(tmp_path):
    b, r, route, acc = _billing(tmp_path)
    send(r, route, HK, 0.5)
    credited = settle_all(r, HK)
    st = b.refund(HK, "k-small", COLD, 300)  # 3 USDC < the 4 USDC bridge fee
    assert st["stage"] == "failed" and acc.available(HK) == credited and route.delivered == []


def test_refund_waits_while_a_hold_is_open(tmp_path):
    b, r, route, acc = _billing(tmp_path)
    send(r, route, HK, 1.0)
    settle_all(r, HK)
    acc.open_hold("s1", HK, 1_000)
    with pytest.raises(Exception, match="being evaluated"):
        b.refund(HK, "k-2", COLD)


def test_refund_survives_interruptions(tmp_path):
    b, r, route, acc = _billing(tmp_path)
    send(r, route, HK, 1.0)
    credited = settle_all(r, HK)
    route.mine_after, route.lag = 1, 1
    st = b.refund(HK, "k-3", COLD)  # everything available
    assert st["stage"] in ("buying", "bridging")
    for _ in range(10):
        r.watch()
    assert r.refund_state("k-3")["stage"] == "delivered" and len(route.delivered) == 1
    assert acc.available(HK) == 0 and credited > 0


def test_intake_submission_paid_in_tao(tmp_path):
    from tests.intake.test_intake import URL, World, _sha

    w = World(tmp_path)
    route = FakeRoute()
    w.billing.tao = TaoRail(tmp_path / "tao.sqlite", route, b"m" * 32, w.billing.accounts, TaoConfig(),
                            now=lambda: w.t[0])  # fmt: skip
    assert w.svc.info()["payment_methods"] == ["tao"]
    out = w.svc.submit(HK, bundle_url=URL, bundle_sha256=_sha(HK), bundle_bytes=10)
    assert out["state"] == "awaiting_payment"
    pay = out["payment"]
    assert pay["method"] == "tao" and pay["due_usdc"] == out["quote"]["hold_usdc"]
    route.bt[pay["evm_address"]] = int((float(pay["amount_tao"]) + 0.5) * WEI)  # more than due
    w.svc.paid(HK, out["submission_id"])  # bridge sent
    for _ in range(4):
        w.t[0] += 60
        w.svc.enqueue_ready()  # the background pass: arrival, swap, credit, queue
    assert w.queue.get(out["submission_id"]).state == "queued"
    assert w.worker.run_once()["state"] == "done"
    assert float(w.svc.balance(HK)["available_usdc"]) > 0  # the buffer and what was not charged stay
    with pytest.raises(ValueError, match="ss58"):
        w.svc.refund(HK, "all-of-it", "not-an-address")
    res = w.svc.refund(HK, "all-of-it", COLD)
    for _ in range(4):
        w.svc.enqueue_ready()
    assert w.svc.refund_status(HK, "all-of-it")["stage"] == "delivered"
    assert route.delivered[0][0] == ss58_pubkey(COLD) and res["refund"]["to"] == COLD
    assert w.svc.balance(HK)["available_usdc"] == "0.00"


def test_a_swap_whose_broadcast_was_lost_is_sent_again_and_credited(tmp_path):
    """Signed and recorded, then the RPC failed: nothing would ever send it again (the row only had the
    hash) and the miner's deposit stayed uncredited forever. The raw tx is kept and rebroadcast."""
    r, route, acc, t = rail(tmp_path)
    alerts = []
    r._alert = alerts.append
    send(r, route, HK, 1.0)
    r.collect(HK)  # bridged
    route.send_fails = 1  # the swap's broadcast is lost
    settle_all(r, HK, n=1)
    assert r.inbound(HK)[0]["stage"] == "swapping" and acc.balance(HK) == 0
    t[0] += 3600  # long enough to be reported
    assert settle_all(r, HK) > 0 and acc.balance(HK) > 0


def test_a_refund_that_waited_a_day_before_bridging_is_still_watched_after_it_is_sent(tmp_path):
    """The 24 h give-up counted from the request: a refund that waited for the pools went straight to the
    silent 'sent_unconfirmed' on its first check and a booked exit was never claimed (audit 2, B3)."""
    b, r, route, _acc = _billing(tmp_path)
    send(r, route, HK, 1.0)
    settle_all(r, HK)
    t = r._now
    clock = [t()]
    r._now = lambda: clock[0]
    route.lag = 3  # CCIP takes a few checks to show the delivery
    impact, route.impact = route.impact, 0.5  # the pools are far off: the refund waits in 'new'
    with contextlib.suppress(Exception):
        b.refund(HK, "k-late", COLD, 5_000)
    assert r.refund_state("k-late")["stage"] == "new"
    clock[0] += 2 * 86400  # two days later the pools are back and it is bridged
    route.impact = impact
    st = None
    for _ in range(3):
        with contextlib.suppress(Exception):
            st = r.drive_refund("k-late")
    assert st != "sent_unconfirmed"
    for _ in range(5):
        st = r.drive_refund("k-late")
    assert st == "delivered"


def test_a_refund_waits_while_the_treasury_lacks_the_usdc(tmp_path):
    """The earnings are paid out to the owner: a refund larger than what the treasury holds waits, with a
    'within 24 hours' note for the miner and an alert for the owner, and goes through once topped up."""
    b, r, route, _acc = _billing(tmp_path)
    send(r, route, HK, 1.0)
    settle_all(r, HK)
    alerts = []
    r._alert = alerts.append
    kept, route.usdc = route.usdc, 100  # paid out: 1 USDC left
    with contextlib.suppress(Exception):
        b.refund(HK, "k-w", COLD, 5_000)
    st = r.refund_state("k-w")
    assert st["stage"] == "new" and "24 hours" in (st.get("note") or "") and alerts
    route.usdc = kept
    for _ in range(8):
        with contextlib.suppress(Exception):
            r.drive_refund("k-w")
    assert r.refund_state("k-w")["stage"] == "delivered"


def test_signer_lock_is_held_across_processes(tmp_path):
    """The humanizer's and the detector's intakes sign with one treasury key (nonces from the node's pending
    count) and serialized only per process: both could sign the same nonce, one tx dropped, its row stuck."""
    import fcntl
    import os

    lock = tmp_path / "keys" / "tao_treasury.lock"
    lock.parent.mkdir()
    acc = Accounts(tmp_path / "b.sqlite")
    r = TaoRail(tmp_path / "tao.sqlite", FakeRoute(), b"m" * 32, acc, TaoConfig(), signer_lock=lock)

    def other_process_can_take_it():
        fd = os.open(lock, os.O_RDWR | os.O_CREAT)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
        finally:
            os.close(fd)

    with r._lock, r._lock:  # re-entrant within the process (collect -> _advance_inbound)
        assert not other_process_can_take_it()
    assert other_process_can_take_it()
    r.deposit("hk")
    assert r.collect("hk") == 0  # the paths that sign still run under it
