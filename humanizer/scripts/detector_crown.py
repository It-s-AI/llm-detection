"""The owner's control of the detector crowns (detector-spec DD-04): nobody else reads a king's code.

Crowns count at once (presumption of innocence); the owner reads a king's code now and then and bans an
abuser:

    python scripts/detector_crown.py kings  [--state-dir var/detector-intake]   # the king history
    python scripts/detector_crown.py unpack <submission_id> --to /secure/dir    # decrypt a bundle to read it
    python scripts/detector_crown.py ban <hotkey> --reason "reads the gold from the filesystem" --metagraph <snapshot>
    python scripts/detector_crown.py unban <hotkey>
    python scripts/detector_crown.py resume      # after a HALT (our side failed twice): the queue runs again

``ban`` strikes the hotkey's crowns (the other kings close ranks; the leaderboard follows within a minute)
and refuses its submissions. With the server's ``--review`` (opt-in) crowns wait instead:

    python scripts/detector_crown.py list | approve <submission_id> --metagraph <snapshot> | reject <submission_id> --reason "..."

``approve`` and ``ban`` take the server's metagraph snapshot (``--dev-any-hotkey`` when the server has none),
so the king of now is the server's.

The code review before the run (DD-18): a gray zone waits for the owner (the alert carries the summary):

    python scripts/detector_crown.py code-list                       # waiting reviews: verdict, quotes
    python scripts/detector_crown.py code-show <submission_id>       # the whole review (files listed)
    python scripts/detector_crown.py code-ok <submission_id> [--reason "comment"]       # the run goes on
    python scripts/detector_crown.py code-reject <submission_id> --reason "shown to the miner"

Run it on the evaluator's host with the server's state dir.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector_eval.context import CurrentDetectorPeriod
from detector_eval.kings import KingOutputs, PrivateArchive
from detector_eval.worker import DetectorEnv, DetectorWorker
from humanizer_eval.evaluation import SubmissionStore
from humanizer_eval.intake import MetagraphSnapshot, SubmissionQueue
from humanizer_eval.paths import var_dir
from humanizer_eval.period.crypto import load_or_create_key


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("kings", "list", "unpack", "approve", "reject", "ban", "unban", "resume",
                                    "status", "code-list", "code-show", "code-ok", "code-reject"))
    ap.add_argument("sid", nargs="?")
    ap.add_argument("--state-dir", type=Path, default=None)
    ap.add_argument("--to", type=Path, default=None)
    ap.add_argument("--reason", default="")
    ap.add_argument("--metagraph", type=Path, default=None,
                    help="the server's metagraph snapshot: the king of now counts registrations as the server does")  # fmt: skip
    ap.add_argument("--dev-any-hotkey", action="store_true",
                    help="the server runs with --dev-any-hotkey (no metagraph): approve/ban without --metagraph")
    ap.add_argument("--netuid", type=int, default=32)
    a = ap.parse_args()
    if a.cmd in ("approve", "ban") and a.metagraph is None and not a.dev_any_hotkey:
        # the king of now must be the server's (a deregistered king is passed over there)
        raise SystemExit(f"{a.cmd}: give --metagraph (the server's snapshot), or --dev-any-hotkey")
    state = a.state_dir or (var_dir() / "detector-intake")
    key = load_or_create_key(var_dir() / "keys" / "detector_period.key")
    archive = PrivateArchive(state / "archive", key)
    reviews = state / "reviews"
    if a.cmd == "list":
        for p in sorted(reviews.glob("*.json")):
            print(json.dumps(json.loads(p.read_text())))
        return 0
    if a.cmd == "code-list":
        for p in sorted((state / "code_reviews").glob("*.json")):
            d = json.loads(p.read_text())
            print(json.dumps({k: d.get(k) for k in ("submission_id", "hotkey", "name", "verdict", "summary",
                                                     "findings", "notes")}, indent=1))  # fmt: skip
        return 0
    if a.cmd == "code-show":
        if not a.sid:
            raise SystemExit("give a submission id")
        hits = sorted((state / "code_reviews").glob(f"{a.sid}.*"))
        if not hits:
            raise SystemExit(f"no code review file for {a.sid}")
        print(hits[0].read_text())
        return 0
    if a.cmd == "kings":
        sp = state / "king_state.json"
        print(sp.read_text() if sp.exists() else "no crown yet: the owner's baseline reigns")
        return 0
    if a.cmd == "status":
        h = state / "HALTED"
        print(h.read_text() if h.exists() else "running (not halted)")
        return 0
    if not a.sid and a.cmd != "resume":
        raise SystemExit("give a submission id (or a hotkey for ban/unban)")
    if a.cmd == "unpack":
        if a.to is None:
            raise SystemExit("--to: a private directory to decrypt the bundle into")
        a.to.mkdir(parents=True, exist_ok=True, mode=0o700)
        print(archive.open_to(a.sid, a.to / f"{a.sid}.tar"))
        return 0
    env = DetectorEnv(
        period=CurrentDetectorPeriod(var_dir() / "detector_periods", key),
        store_for=lambda pid: SubmissionStore(state / "periods" / pid / "submissions", key),
        runner_for=lambda sub: (_ for _ in ()).throw(RuntimeError("no pod runs from the review tool")),
        king_outputs=KingOutputs(state / "kings", key),
        king_state_path=state / "king_state.json",
        archive=archive,
        key=key,
        workdir=state / "review-work",  # never the server's workdir (its king re-run dir is wiped per run)
        is_registered=None if a.metagraph is None else MetagraphSnapshot(a.metagraph, netuid=a.netuid).is_registered,
    )
    w = DetectorWorker(SubmissionQueue(state / "queue.sqlite"), SimpleNamespace(enqueue_ready=lambda: None), None, env)
    if a.cmd == "resume":
        print(json.dumps(w.resume()))
    elif a.cmd in ("code-ok", "code-reject"):
        if a.cmd == "code-reject" and not a.reason:
            raise SystemExit("--reason: shown to the miner with the review's verdict")
        print(json.dumps(w.code_review_decide(a.sid, a.cmd == "code-ok", a.reason)))
    elif a.cmd == "approve":
        print(json.dumps(w.approve(a.sid)))
    elif a.cmd == "ban":
        if not a.reason:
            raise SystemExit("--reason: why (kept in banned.json)")
        print(json.dumps(w.ban(a.sid, a.reason)))
    elif a.cmd == "unban":
        print(json.dumps(w.unban(a.sid)))
    else:
        if not a.reason:
            raise SystemExit("--reason: what the code does wrong (kept in the private record)")
        print(json.dumps(w.reject(a.sid, a.reason)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
