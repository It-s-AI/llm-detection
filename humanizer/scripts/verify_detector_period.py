"""Check a revealed detector period yourself (DD-17): the seed commitment, the seed, the plan, the texts and
the answers, and the two notary remarks on chain.

    python scripts/verify_detector_period.py --url https://<evaluator>/v1/detector/periods/d1
    python scripts/verify_detector_period.py --dir d1/ [--no-chain] [--notary <SS58 address>]

Needs only this repository. It checks that H(secret) is the commitment, that the seed is
H(secret || blockhash(B)) with B's hash from a public finney archive node, that the plan (models, counts,
modes, Pile shards) follows from the committed config and the seed, that ``assemble`` of the builder's rows
with the seed gives the published texts and answers bit for bit (the sha256 the manifest remark fixed), and
that the commitment was on chain before B and the manifest before the first evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector_eval.commitments import verify_reveal
from humanizer_eval.period.chain import FINNEY_ARCHIVE_RPC, Chain


def download(url: str, out: Path) -> Path:
    url = url.rstrip("/")
    with httpx.Client(timeout=120, follow_redirects=True) as http:
        files = http.get(f"{url}/files.json")
        files.raise_for_status()
        (out / "files.json").write_bytes(files.content)
        for rel in json.loads(files.content):
            p = (out / rel).resolve()
            if not p.is_relative_to(out.resolve()):
                raise SystemExit(f"refusing a path outside the folder: {rel}")
            r = http.get(f"{url}/{rel}")
            r.raise_for_status()
            p.write_bytes(r.content)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="https://<evaluator>/v1/detector/periods/<id>")
    src.add_argument("--dir", type=Path, help="a downloaded reveal folder")
    ap.add_argument("--rpc", default=FINNEY_ARCHIVE_RPC, help="a node that keeps old block bodies")
    ap.add_argument("--notary", default=None, help="the notary's published SS58 address")
    ap.add_argument("--no-chain", action="store_true", help="skip the on-chain checks (offline)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = a.dir or download(a.url, Path(tmp))
        rep = verify_reveal(root, chain=None if a.no_chain else Chain(a.rpc), notary_address=a.notary)
    for c in rep["checks"] if a.verbose else ():
        print("ok  ", c)
    for f in rep["failures"]:
        print("FAIL", f)
    print(f"period {rep['period_id']}: {len(rep['checks'])} checks passed, {len(rep['failures'])} failed")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
