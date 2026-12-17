"""Runs ON the pod (copied by bench_detector_70b.py): per-token log-probs of a 70B-class model over text of
the size of a detector period, timed. Public text only (wikitext-103), cut into texts of the period's mean
length; never the period's own texts.

    python bench_detector_70b_pod.py <model_dir> <n_texts> <words_per_text> <max_scoring_seconds>
"""

import json
import sys
import time

model_dir, n_texts, wpt, max_s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
out = {"model_dir": model_dir}

t = time.time()
from datasets import load_dataset  # noqa: E402

ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
words = []
for row in ds:
    w = row["text"].split()
    if len(w) > 20:
        words.extend(w)
    if len(words) >= n_texts * wpt:
        break
texts = [" ".join(words[i * wpt:(i + 1) * wpt]) for i in range(n_texts)]
out["text_prep_s"] = round(time.time() - t, 1)
out["n_texts_avail"] = len(texts)

from vllm import LLM, SamplingParams  # noqa: E402

t = time.time()
llm = LLM(model=model_dir, max_model_len=2048, gpu_memory_utilization=0.92, enforce_eager=False,
          enable_prefix_caching=False)
out["load_s"] = round(time.time() - t, 1)
sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0)
tok = llm.get_tokenizer()

done_texts = done_tokens = 0
t = time.time()
batch = 256
for i in range(0, len(texts), batch):
    chunk = texts[i:i + batch]
    res = llm.generate(chunk, sp, use_tqdm=False)
    for r in res:
        lp = r.prompt_logprobs  # one dict per prompt token (None for the first): the token's own log-prob
        done_tokens += len(r.prompt_token_ids)
        if lp is None or len(lp) != len(r.prompt_token_ids):
            out["lp_mismatch"] = out.get("lp_mismatch", 0) + 1
    done_texts += len(chunk)
    el = time.time() - t
    out.update({"scored_texts": done_texts, "scored_words": done_texts * wpt, "scored_tokens": done_tokens,
                "scoring_s": round(el, 1), "tokens_per_s": round(done_tokens / el, 1)})
    print("PARTIAL " + json.dumps(out), flush=True)
    if el > max_s:
        break
el = time.time() - t
out.update({"scored_texts": done_texts, "scored_words": done_texts * wpt, "scored_tokens": done_tokens,
            "scoring_s": round(el, 1), "tokens_per_s": round(done_tokens / el, 1),
            "tokens_per_word": round(done_tokens / (done_texts * wpt), 3)})
_ = tok
print("RESULT " + json.dumps(out), flush=True)
