"""Generate the texts of one detector-competition period, with the validator's own data pipeline.

Runs on a rented GPU pod set up like a validator (requirements, Ollama, cc_net). The texts are made
exactly as ``DataGenerator`` makes them for the validator: human texts from the Pile / CommonCrawl, AI
texts by continuing a human prompt (``merge_prompt_text``: human-then-AI or AI only) or by regenerating
the middle of a human text (``regenerated_in_the_middle``), then ``subsample_words`` and the
augmentations (``DataAugmentator``). The only additions: models of the ``remote`` backend
(``RemoteModel``, proprietary models behind the evaluator's proxy), a per-model sample count from a plan,
and a crash-safe output (every row is appended as it is made; a re-run resumes).

    python -m detection.validator.period_generator --plan plan.json --out rows.jsonl

plan.json::

    {"seed": 123, "n_human": 2500, "in_the_middle_frac": 0.1333, "proxy": "http://127.0.0.1:8765",
     "models": [{"name": "llama3:70b", "backend": "ollama", "n": 120, "in_the_middle": true},
                {"name": "openai/gpt-6.2-sol", "backend": "remote", "n": 80, "in_the_middle": true,
                 "extra": {"reasoning": {"enabled": false}}}]}

A model that fails too often (``max_failures``) is skipped and reported in ``<out>.report.json``; the
builder then knows how many rows each model really gave.
"""

import argparse
import json
import logging
import os
import random
import subprocess
import time
import traceback

import nltk
import numpy as np

from detection.attacks.data_augmentation import DataAugmentator
from detection.validator.data_generator import generation_prompts, regenerated_in_the_middle, summary_prompts
from detection.validator.my_datasets import HumanDataset, PromptDataset
from detection.validator.remote_model import RemoteModel, RemoteModelError
from detection.validator.segmentation_processer import SegmentationProcesser

log = logging.getLogger("period_generator")
MIN_TEXT_LENGTH = 250  # characters, as DataGenerator


def _finish(text, labels, segm, aug):
    """subsample_words + augmentations, as DataGenerator: up to 10 tries for a long enough text."""
    for _ in range(10):
        t, lab = segm.subsample_words(text, labels)
        if len(lab) == 0:
            continue
        try:
            t_aug, augs, lab_aug = aug(t, lab)
            assert len(t_aug.split()) == len(lab_aug)
        except Exception:
            continue
        if MIN_TEXT_LENGTH <= len(t_aug):
            return {"text": t, "segmentation_labels": lab, "text_auged": t_aug, "augmentations": augs,
                    "auged_segmentation_labels": lab_aug}
    return None


def human_row(human_ds, segm, aug):
    while True:
        el = next(human_ds)
        words = el["text"].split()
        done = _finish(el["text"], [0] * len(words), segm, aug)
        if done:
            return {**done, "label": False, "data_source": el.get("data_source"), "model_name": None,
                    "model_params": None, "mode": "human"}


def ai_row(model, mode, prompt_ds, segm, aug, min_len=MIN_TEXT_LENGTH):
    """One AI row of ``model``: ``mode`` is ``continuation`` or ``in_the_middle``. Raises on a model error."""
    for _ in range(20):  # prompts that cannot give a long enough text are skipped, as DataGenerator
        el = next(prompt_ds)
        if mode == "in_the_middle":
            if len(nltk.sent_tokenize(el["prompt"])) < 3 or len(el["prompt"].split()) < min_len * 0.75:
                continue
            text, labels = regenerated_in_the_middle(
                model, el["prompt"], summary_prompts[np.random.randint(len(summary_prompts))],
                generation_prompts[np.random.randint(len(generation_prompts))])
            sub_mode = "in_the_middle"
        else:
            completion = model(el["prompt"], text_completion_mode=True)
            text, cnt_first_human = segm.merge_prompt_text(el["prompt"], completion)
            labels = [0] * cnt_first_human + [1] * (len(text.split()) - cnt_first_human)
            sub_mode = "human_then_ai" if cnt_first_human else "ai"
        done = _finish(text, labels, segm, aug)
        if done:
            return {**done, "label": True, "data_source": el.get("data_source"), "prompt": el["prompt"],
                    "model_name": model.model_name, "model_params": model.params, "mode": sub_mode}
    raise RuntimeError("no usable prompt in 20 tries")


def _counts(path):
    n = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                n[r.get("model_name") or "human"] = n.get(r.get("model_name") or "human", 0) + 1
    return n


def _make_model(spec, proxy):
    if spec["backend"] == "remote":
        return RemoteModel(spec["name"], base_url=proxy, in_the_middle_generation=spec.get("in_the_middle", False),
                           extra=spec.get("extra"), num_predict=spec.get("max_tokens", 900))
    from detection.validator.text_completion import OllamaModel  # needs langchain_ollama and a server

    return OllamaModel(model_name=spec["name"], in_the_middle_generation=spec.get("in_the_middle", False))


def run(plan, out, max_failures=None, drop_ollama_models=True):
    random.seed(plan["seed"])
    np.random.seed(plan["seed"] % 2**32)
    segm, aug = SegmentationProcesser(), DataAugmentator(0)
    human_ds, prompt_ds = HumanDataset(), PromptDataset()
    report = {"models": {}, "started": time.time()}
    have = _counts(out)
    with open(out, "a") as f:
        for _ in range(max(0, plan["n_human"] - have.get("human", 0))):
            f.write(json.dumps(human_row(human_ds, segm, aug)) + "\n")
            f.flush()
        report["models"]["human"] = {"done": plan["n_human"]}
        for spec in plan["models"]:
            name, need = spec["name"], spec["n"] - have.get(spec["name"], 0)
            rep = report["models"][name] = {"planned": spec["n"], "done": have.get(name, 0), "failures": 0}
            if need <= 0:
                continue
            limit = max_failures if max_failures is not None else max(5, spec["n"] // 3)
            try:
                model = _make_model(spec, plan.get("proxy", "http://127.0.0.1:8765"))
            except Exception as e:
                rep["error"] = f"init: {type(e).__name__}: {e}"
                continue
            t0 = time.time()
            for _ in range(need):
                model.init_model()  # fresh sampling parameters per text (DataGenerator: per model and batch)
                mode = ("in_the_middle" if model.in_the_middle_generation
                        and random.random() < plan.get("in_the_middle_frac", 10 / 75) else "continuation")
                try:
                    row = ai_row(model, mode, prompt_ds, segm, aug)
                except RemoteModelError as e:
                    rep["failures"] += 1
                    rep["last_error"] = str(e)[:300]
                    if "proxy refused" in str(e) or rep["failures"] > limit:
                        rep["error"] = "stopped: " + rep["last_error"]
                        break
                    continue
                except Exception as e:
                    rep["failures"] += 1
                    rep["last_error"] = f"{type(e).__name__}: {e}"[:300]
                    log.warning("%s: %s", name, traceback.format_exc()[-1500:])
                    if rep["failures"] > limit:
                        rep["error"] = "stopped: " + rep["last_error"]
                        break
                    continue
                f.write(json.dumps(row) + "\n")
                f.flush()
                rep["done"] += 1
            rep["seconds"] = round(time.time() - t0, 1)
            if spec["backend"] == "ollama" and drop_ollama_models:
                subprocess.run(["ollama", "rm", name], capture_output=True)  # the pod's disk holds a few at a time
            with open(out + ".report.json", "w") as rf:
                json.dump(report, rf, indent=1)
    report["finished"] = time.time()
    with open(out + ".report.json", "w") as rf:
        json.dump(report, rf, indent=1)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-failures", type=int, default=None)
    ap.add_argument("--keep-ollama-models", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    with open(a.plan) as f:
        plan = json.load(f)
    run(plan, a.out, a.max_failures, drop_ollama_models=not a.keep_ollama_models)


if __name__ == "__main__":
    main()
