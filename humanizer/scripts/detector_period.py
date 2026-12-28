"""A detector period's seed commitment, manifest remark and reveal (DD-17, ``detector_eval/commitments.py``).

    python scripts/detector_period.py commit --period d2 --notary-wallet humeval-notary --notary-python btenv/bin/python
    python scripts/build_detector_period.py --period d2 --yes      # once the seed block is final
    python scripts/detector_cli.py assemble --period d2             # shuffled with the committed seed
    python scripts/detector_period.py notarize --period d2 --notary-wallet ... --notary-python ...
    echo d2 > var/detector_periods/CURRENT                         # only now: the prod intake serves it
    python scripts/detector_period.py reveal --period d1            # after d1 closed (not CURRENT)
    python scripts/detector_period.py status --period d2

The notary is the humanizer's (``period/notary.py``: a small dedicated wallet posting ``System.remark``);
its address is published in ``docs/detector-miners.md``. Anyone checks a reveal with
``scripts/verify_detector_period.py``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector_eval import commitments
from detector_eval.context import REVEALED, SERVED
from detector_eval.period import builder_rows
from detector_eval.plan import load_config
from humanizer_eval.evaluation import SubmissionStore
from humanizer_eval.paths import var_dir
from humanizer_eval.period.chain import FINNEY_RPC, Chain
from humanizer_eval.period.crypto import decrypt_at_rest, load_or_create_key


def _key() -> bytes:
    return load_or_create_key(var_dir() / "keys" / "detector_period.key")


def _notary(a):
    if not a.notary_wallet:
        return None
    from humanizer_eval.period.notary import SubprocessNotary

    if not a.notary_python:
        raise SystemExit("--notary-wallet needs --notary-python (an interpreter with bittensor)")
    return SubprocessNotary(a.notary_python, a.notary_wallet, a.notary_path or str(var_dir() / "keys" / "wallets"),
                            a.notary_network)  # fmt: skip


def evaluations(state: Path, pid: str, key: bytes) -> list[dict]:
    """Every evaluation of the period: when it saw the texts and its exact verdict (the period is closed)."""
    root = state / "periods" / pid / "submissions"
    store = SubmissionStore(root, key)
    out = []
    for d in sorted(root.iterdir()) if root.exists() else ():
        st = store.status(d.name) or {}
        rec = store.load_record(d.name) or {}
        crown = rec.get("crown") or {}
        out.append({"submission_id": d.name, "hotkey": st.get("hotkey"), "stage": st.get("stage"),
                    "started_at": rec.get("started_at") or st.get("started_at"),
                    "S": crown.get("s_challenger"), "S_king": crown.get("s_king"), "king": crown.get("king"),
                    "crowned": crown.get("crowned"), "decided_at": crown.get("decided_at")})  # fmt: skip
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("commit", "notarize", "reveal", "status"))
    ap.add_argument("--period", required=True)
    ap.add_argument("--netuid", type=int, default=32)
    ap.add_argument("--lead-blocks", type=int, default=commitments.MIN_LEAD_BLOCKS)
    ap.add_argument("--rpc", default=FINNEY_RPC)
    ap.add_argument("--notary-wallet", default=None)
    ap.add_argument("--notary-path", default=None, help="its wallets dir (default var/keys/wallets)")
    ap.add_argument("--notary-python", default=None, help="a Python with bittensor (the validator env)")
    ap.add_argument("--notary-network", default="finney", help="must be the chain of --rpc")
    ap.add_argument("--state-dir", type=Path, default=None, help="the detector intake's state (reveal)")
    ap.add_argument("--force", action="store_true", help="reveal a period that was never the current one")
    a = ap.parse_args()
    periods = var_dir() / "detector_periods"
    d = periods / a.period
    key = _key()
    if a.cmd == "commit":
        notary = _notary(a)
        if notary is None:
            print(
                "no --notary-wallet: a dev commitment (not on chain; the prod intake will not serve the period)"
            )
        rec = commitments.commit(d, key, Chain(a.rpc), notary, load_config(), netuid=a.netuid,
                                 lead_blocks=a.lead_blocks)  # fmt: skip
        print(json.dumps(commitments.public(rec), indent=1))
    elif a.cmd == "notarize":
        notary = _notary(a)
        if notary is None:
            raise SystemExit("notarize needs --notary-wallet and --notary-python")
        rec = commitments.notarize_manifest(d, notary)
        print(json.dumps(rec["notary_manifest"], indent=1))
    elif a.cmd == "reveal":
        cur = (periods / "CURRENT").read_text().strip() if (periods / "CURRENT").exists() else None
        if cur == a.period:
            raise SystemExit(f"{a.period} is the current period: it is revealed after it closes")
        if not (d / SERVED).exists() and not a.force:
            raise SystemExit(f"{a.period} has never been the current period: revealing it would publish the "
                             f"answers of a period still to come (--force to reveal it anyway)")  # fmt: skip
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from rotate_period import open_on_period  # the same rule as the humanizer's reveal

        state = a.state_dir or var_dir() / "detector-intake"
        if n_open := open_on_period(state, a.period):
            raise SystemExit(f"{a.period}: {n_open} evaluations still deciding on its texts (queued, running or "
                             f"waiting for their crown): it is revealed once they are done")  # fmt: skip
        (d / REVEALED).write_text("revealed\n")  # never served from now on (CurrentDetectorPeriod)
        try:
            code = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                  cwd=Path(__file__).resolve().parent).stdout.strip() or None  # fmt: skip
        except OSError:
            code = None
        out = var_dir() / "detector_public" / "periods" / a.period
        info = commitments.write_reveal(d, key, out, rows_text=builder_rows(d, key),
                                        items=decrypt_at_rest(key, (d / "items.enc").read_bytes()),
                                        gold=decrypt_at_rest(key, (d / "gold.enc").read_bytes()),
                                        evaluations=evaluations(state, a.period, key), code_commit=code)  # fmt: skip
        rep = commitments.verify_reveal(out, chain=Chain(a.rpc))
        print(json.dumps(info), f"self-check: {len(rep['checks'])} passed, {len(rep['failures'])} failed")
        for f in rep["failures"]:
            print("FAIL", f)
        return 0 if rep["ok"] else 1
    else:
        rec = commitments.load(d)
        print(json.dumps({"commitment": commitments.public(rec) if rec else None,
                          "notarized": commitments.is_notarized(d)}, indent=1))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
