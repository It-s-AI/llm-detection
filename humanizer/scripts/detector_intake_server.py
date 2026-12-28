"""The detector competition's miner API and queue worker (v5): a separate instance of the humanizer's intake.

    python scripts/detector_intake_server.py --dev-any-hotkey --state-dir var/detector-intake-dev --port 8033

Same API, signing, payments and queue as ``intake_server.py``; what differs:
* the period: ``<var>/detector_periods/CURRENT`` (``detector_eval/context.py``), its own key;
* the price card: ``configs/detector_price_card.json`` (the pod line only, DD-40);
* the evaluation: ``detector_eval/worker.py`` (``harness_detector`` on a Lium pod, the reward, the crown);
* closed source (DD-03): crowned bundles go to the encrypted private archive, ``/v1/kings`` is off, the
  leaderboard (``sn32-detector-leaderboard/1``) carries hotkeys and scores only;
* scores are public at 3 decimals while their period is open, exact once it is closed (owner 2026-12-18,
  ``detector_eval/disclosure.py``: an exact S on the open period is a label oracle);
* crowns count at once (DD-04, presumption of innocence); the owner bans an abuser with
  ``scripts/detector_crown.py ban <hotkey>`` (``--review`` makes crowns wait for the owner's review);
* a banned hotkey's submissions are refused (``<state-dir>/banned.json``);
* in prod a period is served only once its seed commitment and its manifest are both on chain (DD-17,
  ``detector_eval/commitments.py``); ``/v1/detector/periods`` shows the commitments, and
  ``/v1/detector/periods/<id>/<file>`` the reveal of a closed period (``detector_period.py reveal``);
* its own state dir (queue, billing, kings), port and keys. TAO deposit addresses come from their own key
  (``tao_deposits_detector.key``): the humanizer's instance credits its own deposit addresses, and the same
  address watched by both would credit one payment twice.

Spend limit (owner 2026-12-17): separate from the humanizer's. This instance's ledger counts only its own
spend (``<state>/spend.sqlite``) against its own miners' money (``<state>/billing.sqlite``). Lium: its own
registry (``<state>/lium_registry.json``) and pod prefix (``humdet-``), see ``make_lium``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector_eval.context import CurrentDetectorPeriod, FixedDetectorPeriod, load_period
from detector_eval.disclosure import DisclosingIntake, public_score
from detector_eval.evaluate import TIME_LIMIT_S, detector_ledger, lium_runner
from detector_eval.kings import KingOutputs, PrivateArchive
from detector_eval.leaderboard import build_payload, load_or_create_signing_key, sign
from detector_eval.worker import DetectorEnv, DetectorWorker, load_bans
from humanizer_eval.billing import Accounts, BillingService, PriceCard
from humanizer_eval.config import get_settings
from humanizer_eval.evaluation import SubmissionStore
from humanizer_eval.intake import (
    IntakeLimits,
    IntakeService,
    MetagraphSnapshot,
    NonceStore,
    SubmissionQueue,
    Verifier,
)
from humanizer_eval.intake.api import create_app
from humanizer_eval.intake.auth import DETECTOR_DOMAIN
from humanizer_eval.intake.hf import HubClient
from humanizer_eval.intake.service import Forbidden
from humanizer_eval.paths import var_dir
from humanizer_eval.period.crypto import load_or_create_key
from humanizer_eval.runner.lium import LiumClient, Registry
from humanizer_eval.scoring.crown import KingState

GPU_MAX_PRICE = 4.5  # the humanizer's H100 limit (intake_server.py)
POD_PREFIX = "humdet-"  # not the humanizer's "humeval-": neither instance's sweep or guards touch the other's pods
POD_MAX_HOURS = 3  # setup + the 38 min (DD-21) + grace; the rent's hard limit, billed as used
MAX_CONCURRENT = 2  # one evaluation at a time (the king re-run follows it), plus slack for a pod whose delete failed


def make_lium(s: Any, led: Any, state: Path, *, transport: Any = None) -> tuple[LiumClient, Any]:
    """The detector instance's Lium client and runner: its OWN registry (``<state>/lium_registry.json``) and
    pod-name prefix, so the humanizer's pods never fill its slots and the humanizer's sweep at start never
    deletes its running pods (and vice versa), and the runner's rent limits inside the client's guards."""
    client = LiumClient(s.lium_api_key, led, Registry(state / "lium_registry.json"), enabled=s.lium_enabled,
                        auto_topup=s.lium_auto_topup, floor_hours=s.lium_balance_floor_hours,
                        max_price_per_hour=GPU_MAX_PRICE, max_hours=POD_MAX_HOURS, max_concurrent=MAX_CONCURRENT,
                        transport=transport, prefix=POD_PREFIX)  # fmt: skip
    kw: dict[str, Any] = {}
    trusted = load_trusted_executors(state / "trusted_executors.json")
    if trusted:  # every run (and every king re-run) only on these hosts: the pod sees the period's texts
        from humanizer_eval.evaluation.runners import EVAL_MACHINES, rank_executors

        def rank(ex: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [e for e in rank_executors(ex, GPU_MAX_PRICE, exact=EVAL_MACHINES) if str(e.get("id")) in trusted]

        kw["rank"] = rank
    else:
        logging.getLogger("lium").warning(
            "no %s: detector runs go to the cheapest marketplace executor, whose operator can read the "
            "period's texts and the bundles (king re-runs included)", state / "trusted_executors.json")
    runner = lium_runner(client, Path.home() / ".ssh" / "humeval_lium_ed25519", max_price=GPU_MAX_PRICE,
                         max_hours=POD_MAX_HOURS, time_limit_s=TIME_LIMIT_S, **kw)  # fmt: skip
    return client, runner


def load_trusted_executors(path: Path) -> set[str]:
    """``<state>/trusted_executors.json``: a JSON list of Lium executor ids the owner vetted (optional)."""
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return set()
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        raise SystemExit(f"{path}: give a JSON list of executor ids")
    return set(data)


def payments_loop(svc: Any, stop: threading.Event, every_s: float = 30.0) -> None:
    """Deposits converted and credited, refunds moved on, paid submissions queued: on their own thread, also
    while the queue is HALTED or the one worker thread is inside an hours-long pod run (``run_once`` only
    does it between evaluations, and not at all while halted)."""
    while not stop.is_set():
        try:
            svc.enqueue_ready()
        except Exception:
            logging.getLogger("payments").exception("payments pass failed")
        stop.wait(every_s)


def king_score(state: Path, store_for, sid: str, is_open=lambda pid: False) -> float | None:
    """A king's S from its stored record, in whichever period it was crowned: searched on disk (every period's
    submissions), not only among the stores this process happens to have opened since it started. Public: at
    3 decimals while that period is open (``is_open``), exact once it is closed (``detector_eval/disclosure.py``)."""
    root = state / "periods"
    pids = sorted(p.parent.name for p in root.glob("*/submissions") if (p / sid).is_dir()) if root.exists() else []
    for pid in pids:
        rec = store_for(pid).load_record(sid)
        if rec:
            return public_score(rec.get("crown", {}).get("s_challenger"), closed=not is_open(pid))
    return None


def add_period_routes(app, periods: Path, reveal_dir: Path) -> None:
    """``/v1/detector/periods``: every committed period's commitment (public before its build) and the
    current period; ``/v1/detector/periods/<id>/<file>``: the reveal of a closed period (files.json first)."""
    import re

    from fastapi.responses import FileResponse, JSONResponse

    from detector_eval import commitments

    pid_re = re.compile(r"[A-Za-z0-9_-]{1,40}")
    hdr = {"Cache-Control": "public, max-age=30", "Access-Control-Allow-Origin": "*"}

    def listing():
        cur = (periods / "CURRENT").read_text().strip() if (periods / "CURRENT").exists() else None
        out = {}
        for d in sorted(periods.iterdir()) if periods.exists() else ():
            rec = commitments.load(d) if d.is_dir() and pid_re.fullmatch(d.name) else None
            if rec is None:
                continue
            row = commitments.public(rec)
            if (d / "manifest.json").exists():
                m = json.loads((d / "manifest.json").read_text())
                row["manifest"] = {k: m.get(k) for k in ("n_texts", "items_sha256", "gold_sha256")}
            row["revealed"] = (reveal_dir / d.name / "files.json").exists()
            out[d.name] = row
        return JSONResponse({"current": cur, "periods": out}, headers=hdr)

    def period_file(pid: str, rel: str):
        if not pid_re.fullmatch(pid):
            return JSONResponse({"error": "not found"}, status_code=404)
        base = (reveal_dir / pid).resolve()
        f = (base / rel).resolve()
        if not f.is_relative_to(base) or not f.is_file():
            return JSONResponse({"error": "not found (a period is revealed after it closes)"}, status_code=404)
        return FileResponse(f, headers={**hdr, "Cache-Control": "public, max-age=3600"})

    app.add_api_route("/v1/detector/periods", listing, methods=["GET"])
    app.add_api_route("/v1/detector/periods/{pid}/{rel:path}", period_file, methods=["GET"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8033)
    ap.add_argument("--state-dir", type=Path, default=None, help="default <var>/detector-intake")
    ap.add_argument("--period", default=None, help="fixed period (default: detector_periods/CURRENT)")
    ap.add_argument("--card", type=Path, default=Path("configs/detector_price_card.json"))
    ap.add_argument("--metagraph", type=Path, default=None)
    ap.add_argument("--dev-any-hotkey", action="store_true")
    ap.add_argument("--netuid", type=int, default=32)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--delta-min", type=float, default=0.005)
    ap.add_argument("--review", action="store_true", help="crowns wait for the owner's code review (opt-in)")
    ap.add_argument("--no-code-review", action="store_true",
                    help="no Opus code review before the run (DD-18; on by default)")  # fmt: skip
    ap.add_argument("--code-review-rules", type=Path, default=None,
                    help="the reviewer's rules and instructions (default configs/detector_code_review.md)")  # fmt: skip
    ap.add_argument("--closed", action="store_true", help="read-only")
    ap.add_argument("--mode", choices=("prod", "test"), default="test")
    ap.add_argument("--max-evals-per-day", type=int, default=None)
    ap.add_argument("--allow-unnotarized", action="store_true",
                    help="serve a period whose commitment and manifest are not on chain (default in test mode)")
    ap.add_argument("--no-worker", action="store_true")
    ap.add_argument("--tao-buffer", type=float, default=0.05,
                    help="extra TAO asked over what is missing (as intake_server.py)")  # fmt: skip
    ap.add_argument("--tao-max-slippage", type=float, default=0.02,
                    help="a swap paying more than this under the small-trade price waits (as intake_server.py)")  # fmt: skip
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if (args.metagraph is None) == (not args.dev_any_hotkey):
        raise SystemExit("give exactly one of --metagraph, --dev-any-hotkey")

    s = get_settings()
    state = args.state_dir or (var_dir() / "detector-intake")
    state.mkdir(parents=True, exist_ok=True)
    key = load_or_create_key(var_dir() / "keys" / "detector_period.key")
    periods = var_dir() / "detector_periods"
    # prod: only a period whose seed and texts are fixed on chain is served (anyone can check it, DD-17)
    notarized = args.mode == "prod" and not args.allow_unnotarized

    def loader(pdir: Path, k: bytes):
        return load_period(pdir, k, require_notarized=notarized)

    if args.period:
        period = FixedDetectorPeriod(periods, args.period, key, loader=loader)
        period()  # loaded (and checked) at start
    else:
        period = CurrentDetectorPeriod(periods, key, loader=loader)
    stores: dict[str, SubmissionStore] = {}

    def store_for(pid: str) -> SubmissionStore:
        return stores.setdefault(pid, SubmissionStore(state / "periods" / pid / "submissions", key))

    # its own ledger file: the dynamic limit compares this instance's spend (not the humanizer's) with this
    # instance's miners' payments
    led = detector_ledger(s, state)
    accounts = Accounts(state / "billing.sqlite")
    from humanizer_eval.ops.alerts import from_settings as alerter_from_settings

    alerter = alerter_from_settings(state_path=state / "alerts_state.json")
    tao_rail = None
    if args.mode == "prod":
        from intake_server import load_or_create_secret  # scripts/ is on sys.path when run as a script

        from humanizer_eval.billing.evm import ForeverMoneyBaseRoute, RouteConfig
        from humanizer_eval.billing.tao import TaoConfig, TaoRail

        rc = RouteConfig(**{k: v for k, v in (("bittensor_rpc", s.tao_rpc), ("base_rpc", s.base_rpc)) if v})
        route = ForeverMoneyBaseRoute(load_or_create_secret(var_dir() / "keys" / "tao_treasury.key"), rc)
        # the humanizer's treasury key: its signing steps hold the same cross-process lock (no shared nonce)
        tao_rail = TaoRail(state / "tao.sqlite", route,
                           load_or_create_secret(var_dir() / "keys" / "tao_deposits_detector.key"), accounts,
                           TaoConfig(buffer=args.tao_buffer, max_slippage=args.tao_max_slippage),
                           alert=lambda m: alerter.send(f"detector: {m}", dedupe="dtao-" + m[:40]),
                           signer_lock=var_dir() / "keys" / "tao_treasury.lock")  # fmt: skip
    # a quote is settled with its own card: every detector card version is kept in configs/detector_price_cards
    billing = BillingService(PriceCard.load(args.card), accounts, tao_rail,
                             card_archive_root=Path("configs/detector_price_cards"))
    queue = SubmissionQueue(state / "queue.sqlite")
    if args.dev_any_hotkey:

        def registration(hk):
            return 0

        def is_registered(hk, reg):
            return True

        snap = None
    else:
        snap = MetagraphSnapshot(args.metagraph, netuid=args.netuid)
        registration, is_registered = snap.registration, snap.is_registered
    hub = HubClient(read_token=s.hf_read_token or None, read_account=s.hf_read_account or None)
    secret_key = load_or_create_key(var_dir() / "keys" / "detector_intake_secrets.key")
    limits = IntakeLimits(max_evals_per_day=args.max_evals_per_day, submissions_open=not args.closed,
                          closed_message="detector submissions are not open yet")  # fmt: skip
    class DetectorIntake(DisclosingIntake, IntakeService):  # scores coarse while their period is open
        def _registration(self, hotkey: str) -> int:
            if hotkey in load_bans(state / "banned.json"):
                raise Forbidden("this hotkey is banned from the detector competition")
            return super()._registration(hotkey)

    svc = DetectorIntake(queue, billing, period, store_for, registration, limits=limits,
                        commitment=None if snap is None else snap.commitment, hub=hub, secret_key=secret_key,
                        about={"mode": args.mode, "competition": "detector", "netuid": args.netuid,
                               "closed_source": True},
                        uid=None if snap is None else snap.uid)  # fmt: skip
    client, runner = make_lium(s, led, state)
    if not args.no_worker:  # the one process renting into this registry: pods left by a previous run are orphans
        for pid in client.sweep_orphans():
            logging.getLogger("lium").warning("deleted detector pod %s left by a previous run of the server", pid)
    code_review = None
    if not args.no_code_review:  # DD-18: the bundle's code reviewed by Claude Opus before any pod
        from detector_eval.code_review import CodeReviewer
        from humanizer_eval.llm.openrouter import OpenRouter

        if not s.openrouter_api_key:
            raise SystemExit("the code review needs OPENROUTER_API_KEY (or --no-code-review)")
        router = OpenRouter(s.openrouter_api_key, led, log_path=state / "openrouter_calls.jsonl")
        rules = args.code_review_rules.read_text() if args.code_review_rules else None
        code_review = CodeReviewer(router, rules=rules)
    env = DetectorEnv(
        period=period,
        store_for=store_for,
        runner_for=lambda sub: runner,
        king_outputs=KingOutputs(state / "kings", key),
        king_state_path=state / "king_state.json",
        archive=PrivateArchive(state / "archive", key),
        key=key,
        workdir=state / "work",
        crown_kw={"n_boot": args.n_boot, "alpha": 0.05, "delta_min": args.delta_min},
        require_review=args.review,
        is_registered=is_registered,
        hub=hub,
        secret_key=secret_key,
        code_review=code_review,
    )
    worker = DetectorWorker(queue, svc, billing, env, alerter=alerter)
    stop = threading.Event()
    if not args.no_worker:
        threading.Thread(target=worker.serve, args=(stop,), kwargs={"idle_s": 5}, daemon=True).start()
        threading.Thread(target=payments_loop, args=(svc, stop), daemon=True).start()

    lb_key = load_or_create_signing_key(var_dir() / "keys" / "detector_leaderboard_ed25519.key")
    lb_cache: dict[str, Any] = {}

    def period_open(pid: str) -> bool:
        try:
            return pid == period().period_id
        except Exception:  # no current period readable: treated as open (coarse)
            return True

    def score_of(sid: str) -> float | None:
        return king_score(state, store_for, sid, period_open)

    def leaderboard() -> dict[str, Any]:
        now = time.time()
        if lb_cache.get("t", 0) < now - 60:
            sp = env.king_state_path
            st = KingState.from_json(sp.read_text()) if sp.exists() else None
            lb_cache.update(t=now, env=sign(build_payload(st, score_of, netuid=args.netuid, now=now,
                                                          is_registered=is_registered), lb_key))  # fmt: skip
        return lb_cache["env"]

    verifier = Verifier(NonceStore(state / "nonces.sqlite", ttl=600), max_skew=300, domain=DETECTOR_DOMAIN)
    app = create_app(svc, verifier, leaderboard=leaderboard, kings=None)  # closed source: no /v1/kings
    # the URL validators fetch through the public host (nginx: /v1/detector/ -> this instance)
    app.add_api_route("/v1/detector/leaderboard", leaderboard, methods=["GET"])
    add_period_routes(app, periods, var_dir() / "detector_public" / "periods")
    import uvicorn

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        stop.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
