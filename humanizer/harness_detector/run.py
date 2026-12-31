"""In-container runner of the detector competition: load the miner's detector and score every text.

Runs as an unprivileged user with no network (the same hardened container as the humanizer's harness).
Paths can be overridden for tests: HUMEVAL_SUB (bundle, read-only), HUMEVAL_IN (items.jsonl), HUMEVAL_OUT.

Contract (detector-spec DD-20): the entrypoint (``submission.json`` -> ``entrypoint``, default
``detect:detect``) receives batches of texts (``list[str]``) and returns, per text in order, either a list
of probabilities that each word is AI-written (one per ``text.split()`` word, the validator's labels) or one
probability for the whole text (it then applies to every word). Probabilities are in [0, 1].

``outputs.jsonl`` carries, per item, ``{"id", "text"}`` with ``text`` the JSON list of per-word
probabilities rounded to 4 decimals (the runner's transport is a string per item); an item whose answer
is invalid gets ``""`` and is scored as missing.
"""

import importlib
import json
import math
import os
import platform
import random
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback

SUB = os.environ.get("HUMEVAL_SUB", "/sub")
IN = os.environ.get("HUMEVAL_IN", "/in")
OUT = os.environ.get("HUMEVAL_OUT", "/out")
SEED = int(os.environ.get("HUMEVAL_SEED", "0"))
TIME_LIMIT = int(os.environ.get("HUMEVAL_TIME_LIMIT", "2280"))  # DD-21: 38 min


def network_reachable() -> bool:
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=2).close()
        return True
    except OSError:
        return False


_NAME = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_REQ = re.compile(
    rf"{_NAME}(?:\[\s*{_NAME}(?:\s*,\s*{_NAME})*\s*\])?"  # name[extras]
    r"(?:\s*(?:===?|~=|!=|<=|>=|<|>)\s*[A-Za-z0-9.*+!_]+(?:\s*,\s*(?:===?|~=|!=|<=|>=|<|>)\s*[A-Za-z0-9.*+!_]+)*)?"
    r"(?:\s*;[A-Za-z0-9_.<>=!~\"' ()]*)?"  # an environment marker
)


def requirement_lines(path):
    """The requirements as plain names with versions (and markers); anything else (an option, a path, a URL,
    a nested file) is refused: only the wheels in wheels/ are installed."""
    out = []
    with open(path) as f:
        for raw in f:
            line = re.sub(r"(^|\s)#.*$", "", raw).strip()
            if not line:
                continue
            if not _REQ.fullmatch(line):
                raise ValueError(f"requirements.txt: only plain requirements (name, versions) are allowed: "
                                 f"{line[:200]!r}")
            out.append(line)
    return out


def install_wheels(meta):
    req = os.path.join(SUB, "requirements.txt")
    wheels = os.path.join(SUB, "wheels")
    if not os.path.isdir(wheels):
        return
    target = os.environ.get("HUMEVAL_SITE", "/tmp/site")
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-index",
        "--find-links",
        wheels,
        "--only-binary",
        ":all:",
        "--target",
        target,
        "-q",
    ]
    whls = sorted(w for w in os.listdir(wheels) if w.endswith(".whl"))  # only wheels are installed
    reqs = requirement_lines(req) if os.path.isfile(req) else []
    if not whls and not reqs:
        return
    cmd += ["--", *reqs] if reqs else [os.path.join(wheels, w) for w in whls]
    t0 = time.time()
    # from an empty directory: a bare name never resolves to a local path or directory
    subprocess.run(cmd, check=True, timeout=1800, cwd=tempfile.mkdtemp(prefix="pip-cwd-"))
    meta["install_seconds"] = round(time.time() - t0, 1)
    sys.path.insert(0, target)


def seed_everything(seed):
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % 2**32)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass


def _prob(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and 0.0 <= v <= 1.0 else None


def per_word(answer, n_words):
    """The answer for one text as ``n_words`` probabilities, or None when it is not valid."""
    if isinstance(answer, (list, tuple)):
        if len(answer) != n_words:
            return None
        ps = [_prob(x) for x in answer]
        return None if any(p is None for p in ps) else ps
    p = _prob(answer)
    return None if p is None else [p] * n_words


def main():
    meta = {"python": platform.python_version(), "network_reachable": network_reachable(), "errors": []}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(IN, "items.jsonl")) as f:
        items = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(SUB, "submission.json")) as f:
        manifest = json.load(f)
    outputs, invalid = {}, 0

    def on_timeout(signum, frame):
        raise TimeoutError(f"time limit {TIME_LIMIT}s exceeded")

    signal.signal(signal.SIGALRM, on_timeout)
    signal.alarm(TIME_LIMIT)
    t0 = time.time()
    try:
        install_wheels(meta)
        sys.path.insert(0, os.path.join(SUB, "src"))
        mod_name, _, fn_name = manifest.get("entrypoint", "detect:detect").partition(":")
        fn = getattr(importlib.import_module(mod_name), fn_name)
        seed_everything(SEED)
        bs = int(manifest.get("batch_size", 32))
        for start in range(0, len(items), bs):
            batch = items[start : start + bs]
            res = fn([it["text"] for it in batch])
            if not isinstance(res, (list, tuple)) or len(res) != len(batch):
                raise ValueError("entrypoint must return one answer per text")
            for it, ans in zip(batch, res, strict=True):
                ps = per_word(ans, len(it["text"].split()))
                if ps is None:
                    invalid += 1
                    continue
                outputs[it["id"]] = json.dumps([round(p, 4) for p in ps], separators=(",", ":"))
    except BaseException as e:  # record and still write whatever was produced
        meta["errors"].append(f"{type(e).__name__}: {e}")
        meta["traceback"] = traceback.format_exc()[-4000:]
    finally:
        signal.alarm(0)
    meta["seconds"] = round(time.time() - t0, 2)
    meta["n_items"] = len(items)
    meta["n_outputs"] = len(outputs)
    meta["n_invalid"] = invalid
    with open(os.path.join(OUT, "outputs.jsonl"), "w") as f:
        for it in items:
            f.write(json.dumps({"id": it["id"], "text": outputs.get(it["id"], "")}) + "\n")
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f)


if __name__ == "__main__":
    main()
