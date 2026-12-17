"""Reference bundles of the detector competition (v5): what the pipeline is tested with, and a floor.

    python scripts/make_detector_baselines.py --out var-v5/bundles

* ``random.tar.gz`` — the owner's baseline king (owner 2026-12-17): a uniform random probability per word,
  seeded by the text (the same answers whatever the batching), so the competition starts from about the
  floor of the reward; no model, it runs in seconds;
* ``const.tar.gz`` — calls every word AI with p = 1 (no model: tests the whole pipeline cheaply);
* ``roberta-openai.tar.gz`` — ``openai-community/roberta-base-openai-detector`` (public), one probability per
  text broadcast to its words; ships ``transformers`` and its dependencies as wheels for the harness's
  Python (3.11, linux x86_64), since the run has no network.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

CONST_SRC = """def detect(texts):
    return [1.0 for _ in texts]
"""

RANDOM_SRC = '''"""Baseline king: a uniform random probability per word, seeded by the text."""
import hashlib
import random


def detect(texts):
    out = []
    for t in texts:
        rng = random.Random(hashlib.sha256(t.encode("utf-8")).digest())
        out.append([rng.random() for _ in t.split()])
    return out
'''

ROBERTA_SRC = '''"""Baseline: OpenAI's RoBERTa GPT-2 output detector, one probability per text."""
import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

_W = os.path.join(os.environ.get("HUMEVAL_SUB", "/sub"), "weights")
_dev = "cuda" if torch.cuda.is_available() else "cpu"
_tok = AutoTokenizer.from_pretrained(_W)
_model = AutoModelForSequenceClassification.from_pretrained(_W).to(_dev).eval()
_ai = [i for i, l in _model.config.id2label.items() if l.lower() in ("fake", "ai", "label_0")][0]


@torch.no_grad()
def detect(texts):
    enc = _tok(texts, truncation=True, max_length=512, padding=True, return_tensors="pt").to(_dev)
    probs = _model(**enc).logits.float().softmax(-1)[:, int(_ai)]
    return [float(p) for p in probs.cpu()]
'''


def tar_dir(src: Path, dst: Path) -> None:
    with tarfile.open(dst, "w:gz") as t:
        for p in sorted(src.rglob("*")):
            t.add(p, arcname=str(p.relative_to(src)), recursive=False)


def make(out: Path, name: str, src: str, *, weights: str | None = None, wheels: list[str] | None = None,
         batch_size: int = 32) -> Path:  # fmt: skip
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "src").mkdir()
        (d / "src" / "detect.py").write_text(src)
        (d / "submission.json").write_text(json.dumps({"name": name, "entrypoint": "detect:detect",
                                                       "license": "MIT", "batch_size": batch_size}))  # fmt: skip
        if wheels:
            (d / "wheels").mkdir()
            subprocess.run(["uvx", "pip", "download", "-q", "-d", str(d / "wheels"), "--only-binary=:all:",
                            "--python-version", "3.11", "--platform", "manylinux2014_x86_64", "--platform",
                            "manylinux_2_17_x86_64", "--platform", "manylinux_2_28_x86_64", *wheels], check=True)  # fmt: skip
            for w in list((d / "wheels").glob("*.whl")):
                if w.name.startswith(("torch-", "nvidia_", "triton-")):  # the base image has them (pip --target still wants numpy)
                    w.unlink()
            (d / "requirements.txt").write_text("\n".join(wheels) + "\n")
        if weights:
            from huggingface_hub import snapshot_download

            snapshot_download(weights, local_dir=d / "weights",
                              allow_patterns=["*.json", "*.txt", "*.safetensors", "merges.txt", "vocab.json"])  # fmt: skip
            for junk in (d / "weights").glob(".cache"):
                subprocess.run(["rm", "-rf", str(junk)], check=True)
        out.mkdir(parents=True, exist_ok=True)
        dst = out / f"{name}.tar.gz"
        tar_dir(d, dst)
        return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="var-v5/bundles")
    ap.add_argument("--only", default="random,const,roberta-openai")
    a = ap.parse_args()
    out = Path(a.out)
    only = set(a.only.split(","))
    if "random" in only:
        print(make(out, "random", RANDOM_SRC))
    if "const" in only:
        print(make(out, "const", CONST_SRC))
    if "roberta-openai" in only:
        print(make(out, "roberta-openai", ROBERTA_SRC, weights="openai-community/roberta-base-openai-detector",
                   wheels=["transformers==4.46.3"], batch_size=32))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
