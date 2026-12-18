"""Generate the texts of one detector-competition period, with the validator's own data pipeline.

Runs on a rented GPU pod set up like a validator (requirements, Ollama, cc_net). The texts are made
exactly as ``DataGenerator`` makes them for the validator: human texts from the Pile / CommonCrawl, AI
texts by continuing a human prompt (``merge_prompt_text``: human-then-AI or AI only) or by regenerating
the middle of a human text (``regenerated_in_the_middle``), then ``subsample_words`` and the
augmentations (``DataAugmentator``). The only additions: models of the ``remote`` backend
(``RemoteModel``, proprietary models behind the evaluator's proxy), a per-model sample count from a plan,
a crash-safe output (every row is appended as it is made; a re-run resumes), and the Pile documents: drawn
uniformly from whole shards chosen by the plan's seed (``pile_pool``), not from a shard's head as the
validator's online stream does (a head can be indexed and a text looked up).

    python -m detection.validator.period_generator --plan plan.json --out rows.jsonl

plan.json::

    {"seed": 123, "n_human": 2500, "in_the_middle_frac": 0.1333, "proxy": "http://127.0.0.1:8765", "pile_shards": 2,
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
from detection.validator import pile_shards
from detection.validator.my_datasets import PILE_PROB, HumanDataset, PromptDataset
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


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def ai_row(model, mode, prompt_ds, segm, aug, min_len=MIN_TEXT_LENGTH, lock=None):
    """One AI row of ``model``. ``mode``: ``in_the_middle``; ``ai`` / ``human_then_ai`` (a continuation, the
    prompt dropped or kept: the plan pins the mode); ``continuation`` (the validator's random choice between
    the two, ``merge_prompt_text``). Raises on a model error. ``lock`` guards what threads share (the prompt
    stream, the augmenter); the model call runs outside it."""
    lock = lock or _NoLock()
    for _ in range(20):  # prompts that cannot give a long enough text are skipped, as DataGenerator
        with lock:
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
            if mode == "ai":  # merge_prompt_text's two branches, the plan choosing which
                text, cnt_first_human = completion, 0
            elif mode == "human_then_ai":
                text, cnt_first_human = el["prompt"] + completion, len(el["prompt"].split())
            else:
                text, cnt_first_human = segm.merge_prompt_text(el["prompt"], completion)
            labels = [0] * cnt_first_human + [1] * (len(text.split()) - cnt_first_human)
            sub_mode = "human_then_ai" if cnt_first_human else "ai"
        with lock:
            done = _finish(text, labels, segm, aug)
        if done:
            return {**done, "label": True, "data_source": el.get("data_source"), "prompt": el["prompt"],
                    "model_name": model.model_name, "model_params": model.params, "mode": sub_mode}
    raise RuntimeError("no usable prompt in 20 tries")


def _drop_partial_tail(path):
    """A generator killed mid-row (the builder's pkill, an OOM kill) leaves a last line without its newline:
    cut it off, or the next row is appended onto it and both are lost in one unparsable line."""
    if not os.path.exists(path):
        return
    with open(path, "rb+") as f:
        size = f.seek(0, os.SEEK_END)
        if size == 0:
            return
        f.seek(size - 1)
        if f.read(1) == b"\n":
            return
        pos = size
        while pos > 0:  # back to the last newline, a block at a time
            step = min(65536, pos)
            f.seek(pos - step)
            k = f.read(step).rfind(b"\n")
            if k >= 0:
                f.truncate(pos - step + k + 1)
                return
            pos -= step
        f.truncate(0)


def _counts(path, by_mode=False):
    """Rows already made: per model (``human`` for the human rows), or per (model, mode)."""
    n = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                k = r.get("model_name") or "human"
                if by_mode:
                    k = (k, r.get("mode"))
                n[k] = n.get(k, 0) + 1
    return n


def _todo_modes(spec, have_modes):
    """The modes of the texts still to make, shuffled (seeded): the plan's per-mode counts minus the rows
    already made in each mode. None for a plan without modes (the validator's random choice per text)."""
    modes = spec.get("modes")
    if not modes:
        return None
    todo = []
    for m in ("ai", "human_then_ai", "in_the_middle"):
        todo += [m] * max(0, int(modes.get(m, 0)) - have_modes.get((spec["name"], m), 0))
    random.shuffle(todo)
    return todo


def _make_model(spec, proxy):
    if spec["backend"] == "remote":
        return RemoteModel(spec["name"], base_url=proxy, in_the_middle_generation=spec.get("in_the_middle", False),
                           extra=spec.get("extra"), num_predict=spec.get("max_tokens", 3000),
                           sampling=spec.get("sampling"))
    from detection.validator.text_completion import OllamaModel  # needs langchain_ollama and a server

    class BoundedOllama(OllamaModel):
        """The validator's OllamaModel retries a failing call forever (a model Ollama cannot run answers 500
        for good: llama3.1:70b-text-q4_0 on 2026-12-16); here a call fails after a few tries, so the model
        is skipped after ``max_failures`` texts instead of hanging the period."""

        def _bounded(self, fn):
            last = None
            for k in range(4):
                try:
                    return fn()
                except Exception as e:
                    last = e
                    time.sleep(2 * (k + 1))
            raise RemoteModelError(f"{self.model_name}: ollama: {type(last).__name__}: {str(last)[:200]}")

        def __call__(self, prompt, text_completion_mode=False):
            if text_completion_mode and "text" not in self.model_name:
                msgs = [{"role": "system", "content": "You're a text completion model, just complete text that "
                         "user sended you"}, {"role": "user", "content": prompt}]  # fmt: skip
                return self.text_cleaner.clean_text(self._bounded(lambda: self.model.invoke(msgs)))
            return self.text_cleaner.clean_text(self._bounded(lambda: self.model.invoke(prompt)))

        def classic_invoke(self, messages):
            return self._bounded(lambda: self.model.invoke(messages))

    return BoundedOllama(model_name=spec["name"], in_the_middle_generation=spec.get("in_the_middle", False))


def _have_ollama_model(name):
    out = subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout.split()
    return name in out or name + ":latest" in out


def pull_ollama_model(name, attempts=6):
    """``ollama pull`` with retries; True once ``ollama list`` shows the model. The validator's ``OllamaModel``
    pulls through the API and never checks the result: on 2026-12-16 the builder pod lost DNS for a while,
    the pulls failed silently and 15 models were skipped with "model not found" (404)."""
    for k in range(attempts):
        if _have_ollama_model(name):
            return True
        subprocess.run(["ollama", "pull", name], capture_output=True, timeout=4 * 3600)
        if _have_ollama_model(name):
            return True
        time.sleep(min(300, 30 * (k + 1)))
    return False


class Prefetcher:
    """Pulls the open-source models in plan order, at most ``ahead`` models before the one being used (each
    pull overlaps the generation of the previous model; the pod's disk holds a few 70B-class models)."""

    def __init__(self, names, ahead=2):
        import threading

        self.names, self.ahead = list(names), ahead
        self.ready = {n: threading.Event() for n in self.names}
        self.ok = {}
        self.slots = threading.Semaphore(ahead)
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _loop(self):
        for n in self.names:
            self.slots.acquire()
            try:
                self.ok[n] = pull_ollama_model(n)
            except Exception as e:
                log.warning("pull %s: %s", n, e)
                self.ok[n] = False
            self.ready[n].set()

    def wait(self, name):
        self.ready[name].wait()
        return self.ok.get(name, False)

    def release(self):
        self.slots.release()


def _run_model(spec, plan, prompt_ds, segm, aug, lock, write, rep, max_failures, concurrency, drop_ollama_models,
               prefetch=None, have_modes=None):
    """All texts of one model, ``concurrency`` requests at a time (each with its own sampling parameters)."""
    import copy
    from concurrent.futures import ThreadPoolExecutor, as_completed

    name = spec["name"]
    with lock:
        todo = _todo_modes(spec, have_modes or {})
    need = len(todo) if todo is not None else spec["n"] - rep["done"]
    if need <= 0:
        return
    if prefetch is not None and not prefetch.wait(name):
        rep["error"] = "stopped: ollama pull failed"
        return
    limit = max_failures if max_failures is not None else max(5, spec["n"] // 3)
    try:
        model = _make_model(spec, plan.get("proxy", "http://127.0.0.1:8765"))
    except Exception as e:
        rep["error"] = f"init: {type(e).__name__}: {e}"
        return
    t0 = time.time()
    stop = []
    streak = [0]  # failures in a row: a model that fails 5 times running is skipped at once

    def one(k):
        if stop:
            return None
        m = copy.copy(model)
        with lock:
            m.init_model()  # fresh sampling parameters per text (DataGenerator: per model and batch)
            if todo is not None:
                mode = todo[k]
            else:
                mode = ("in_the_middle" if m.in_the_middle_generation
                        and random.random() < plan.get("in_the_middle_frac", 10 / 75) else "continuation")
        return ai_row(m, mode, prompt_ds, segm, aug, lock=lock)

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = [ex.submit(one, k) for k in range(need)]
        for fut in as_completed(futs):
            try:
                row = fut.result()
            except RemoteModelError as e:
                rep["failures"] += 1
                streak[0] += 1
                rep["last_error"] = str(e)[:300]
                if "proxy refused" in str(e) or rep["failures"] > limit or streak[0] >= 5:
                    rep["error"] = "stopped: " + rep["last_error"]
                    stop.append(1)
                continue
            except Exception as e:
                rep["failures"] += 1
                rep["last_error"] = f"{type(e).__name__}: {e}"[:300]
                log.warning("%s: %s", name, traceback.format_exc()[-1500:])
                if rep["failures"] > limit:
                    rep["error"] = "stopped: " + rep["last_error"]
                    stop.append(1)
                continue
            if row is None:
                continue
            streak[0] = 0
            write(row)
            rep["done"] += 1
    rep["seconds"] = round(time.time() - t0, 1)
    if spec["backend"] == "ollama":
        # unload it before the next one loads: Ollama keeps a model 5 min after its last call, and two 70B-class
        # models in RAM at once passed the pod's 90 GB limit (the generator was killed, 2026-12-16)
        subprocess.run(["ollama", "stop", name], capture_output=True)
        if drop_ollama_models and prefetch is not None:
            subprocess.run(["ollama", "rm", name], capture_output=True)  # the pod's disk holds a few at a time


def pile_pool(plan, out, have, download=None):
    """The period's Pile documents (``pile_shards.PileShardPool``): whole shards chosen by the plan's seed,
    documents drawn uniformly from all of them, never from a shard's head. Shared by the human and the
    prompt dataset, so no document is used twice. ``plan["pile_shards"]`` (default 2, ~11 GB each) shards
    into ``plan["pile_dir"]`` (default ``pile/`` next to ``out``); 0 is the validator's online stream (dev
    only). A resumed build draws other documents from the same shards (salted by the rows it has)."""
    n_shards = int(plan.get("pile_shards", pile_shards.DEFAULT_SHARDS))
    need = max(0, plan["n_human"] - have.get("human", 0)) + sum(
        max(0, s["n"] - have.get(s["name"], 0)) for s in plan["models"])
    if n_shards <= 0 or need == 0:
        return None
    n_docs = int(need * PILE_PROB * 2) + 1000  # failures and short texts take more prompts than texts
    cache = plan.get("pile_dir") or os.path.join(os.path.dirname(os.path.abspath(out)), "pile")
    kw = {"download": download} if download else {}
    return pile_shards.PileShardPool(plan["seed"], n_docs, cache, n_shards=n_shards, salt=sum(have.values()), **kw)


def run(plan, out, max_failures=None, drop_ollama_models=True, remote_concurrency=8, ollama_concurrency=4):
    """Human texts first; then the open-source models (one at a time on the GPU) and the remote ones (one at a
    time through the proxy) as two streams side by side, each model with several requests in flight."""
    import threading

    random.seed(plan["seed"])
    np.random.seed(plan["seed"] % 2**32)
    segm, aug = SegmentationProcesser(), DataAugmentator(0)
    _drop_partial_tail(out)
    have = _counts(out)
    have_modes = _counts(out, by_mode=True)
    pool = pile_pool(plan, out, have)
    # (the online stream keeps a 100k-document shuffle buffer per dataset: a resumed build that has its human
    # texts does not open the human one; memory: the pod's container was killed at ~15 GB on 2026-12-16)
    human_ds = HumanDataset(pile_pool=pool) if plan["n_human"] > have.get("human", 0) else None
    prompt_ds = PromptDataset(pile_pool=pool)
    report = {"models": {}, "started": time.time()}
    lock, flock = threading.RLock(), threading.Lock()
    f = open(out, "a")

    def write(row):
        with flock:
            f.write(json.dumps(row) + "\n")
            f.flush()

    def save():
        with flock, open(out + ".report.json", "w") as rf:
            json.dump(report, rf, indent=1, default=str)

    try:
        for _ in range(max(0, plan["n_human"] - have.get("human", 0))):
            write(human_row(human_ds, segm, aug))
        report["models"]["human"] = {"done": plan["n_human"]}
        for spec in plan["models"]:
            report["models"][spec["name"]] = {"planned": spec["n"], "done": have.get(spec["name"], 0), "failures": 0,
                                              "backend": spec["backend"]}
        save()

        todo = [s["name"] for s in plan["models"] if s["backend"] == "ollama" and s["n"] > have.get(s["name"], 0)]
        prefetch = Prefetcher(todo).start() if todo else None

        def stream(backend, conc):
            for spec in plan["models"]:
                if spec["backend"] != backend:
                    continue
                pf = prefetch if backend == "ollama" and spec["name"] in (prefetch.ready if prefetch else {}) else None
                try:
                    _run_model(spec, plan, prompt_ds, segm, aug, lock, write, report["models"][spec["name"]],
                               max_failures, conc, drop_ollama_models, pf, have_modes)
                finally:
                    if pf is not None:
                        pf.release()  # its disk slot: the next model may be pulled
                save()

        ts = [threading.Thread(target=stream, args=("ollama", ollama_concurrency)),
              threading.Thread(target=stream, args=("remote", remote_concurrency))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    finally:
        report["finished"] = time.time()
        save()
        f.close()
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-failures", type=int, default=None)
    ap.add_argument("--keep-ollama-models", action="store_true")
    ap.add_argument("--remote-concurrency", type=int, default=8)
    ap.add_argument("--ollama-concurrency", type=int, default=4)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    with open(a.plan) as f:
        plan = json.load(f)
    run(plan, a.out, a.max_failures, drop_ollama_models=not a.keep_ollama_models,
        remote_concurrency=a.remote_concurrency, ollama_concurrency=a.ollama_concurrency)


if __name__ == "__main__":
    main()
