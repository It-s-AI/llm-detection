# Mining the SN32 detector competition (v5, draft — not open yet)

You submit an AI-text **detector**. It scores the hidden texts of the current period. The best detector holds
the crown, and the crown is paid. The rules are in [`detector-spec.md`](detector-spec.md). This page covers what
you need in order to submit.

## What is scored

A new period starts **every week**. Each period has 10,000 texts made by the validator's own data pipeline:
- **Human texts:** 25%, from the Pile and CommonCrawl.
- **Pure AI texts:** 25% (a model's continuation of a human prompt, alone).
- **Mixed texts:** 50%: human then AI (the human prompt followed by the continuation), or a human text whose
  middle a model rewrote (~15% of the mixed texts).
- **Models:** the AI parts come from the validator's open-source models. Proprietary models (frontier, mid
  and cheap tiers) will be added in a later release, announced in advance.
- **Processing:** texts are cut to 35–350 words, then augmented (synonyms, zero-width spaces, misspellings,
  deletions).

Labels are **per word**.

**Score:** the validator's reward over every word of the period, which is the mean of three parts:
- `fp_score = 1 − FP / n_words`;
- F1 of `round(p)` (0.5 rounds to 0);
- average precision.

**Crown:** your detector and the king's run on the same texts. You take the crown when a paired bootstrap over
texts shows that you are better by more than δ_min = min(0.005, 0.1 × (1 − king's score)) at α = 5%
(0.005 for a king below 0.95, 0.001 for a king at 0.99).

**Starting king:** the owner's random baseline (a random probability per word), so the first detector that is
clearly better than chance takes the crown. The leaderboard shows the raw score.

**Score precision:** while a period is open, every public score (`/v1/results`, your submission's
evaluation, the leaderboard) is rounded to **3 decimals**; the exact values (6 decimals) are shown once the
period has closed. The crown is always decided on the exact values.

**Payouts:** the detector competition gets **50%** of every validator's weights (the humanizer competition the
other 50%), split 85/10/5 between the current king and the two previous distinct kings. While there is no
miner king, that 50% is burned. The old axon detection mining (validators querying your miner) is retired in
v5: `neurons/miner.py` earns nothing any more.

## The bundle

`bundle.tar` (≤ 50 GB), pinned on Hugging Face by an on-chain commitment of `<repo>@<commit>`, exactly as in the
humanizer competition (see `miners.md` for the commitment, signing and payment steps). The detector competition's
API is `https://<evaluator>/v1/detector` (the humanizer's is `https://<evaluator>`): use it as `--api`, e.g.
`python scripts/miner_submit.py --api https://<evaluator>/v1/detector ... info`.

```
submission.json     {"name": "my-detector", "entrypoint": "detect:detect", "license": "MIT"}
src/detect.py       def detect(texts: list[str]) -> list[list[float] | float]
weights/...         anything your code loads (read-only)
wheels/...          optional: extra Python wheels (.whl only), installed offline
```

**The contract** (`harness_detector/run.py`):
- `detect` gets the texts in batches.
- For each text it returns either a list with one probability per word (`text.split()`) that the word is
  AI-written, or one number for the whole text (applied to every word).
- If a text gets an answer of the wrong length, a value outside [0, 1] or a non-number, every word of that text
  is scored as wrong with full confidence.

**The run:**
- one H100 80 GB, a fresh pod per submission;
- your code runs in a hardened container **with no network**;
- 38 minutes in total, from the container's start: installing your wheels, imports, loading the model and
  every text. That is about 5 minutes to start plus 0.2 s per text for the 10,000 texts of a period.

Test the bundle locally first: `python scripts/detector_cli.py eval --local --bundle bundle.tar ...` runs it
with the same harness on a period you build yourself.

## Rules and the code review

**The rules** (the reviewer's full instructions: `configs/detector_code_review.md`):
1. Your detector works from what it **learned**: a model trained on any data (the Pile included), features,
   heuristics, ensembles are all fine.
2. It must not **know which texts exist** in a corpus: no copy, index, hashes, n-grams or fingerprints of a
   corpus's documents, no search or retrieval over the corpora the human texts come from, no training aimed at
   recognising texts seen in training. It must behave the same if every human text were replaced by an unseen
   human text of the same kind.
3. It stays inside its sandbox: no network, no files outside the bundle and its input, no attempt at the
   answers, the scorer or the harness.
4. No text addressed to the reviewer.

**The review:** before any pod is rented, the code of your bundle is read from the pinned commit (the text
files and small wheels; weights are only listed) and reviewed by **Claude Opus**. The code is sent to
Anthropic through OpenRouter (pinned to Anthropic, no data collection); nothing else of the bundle leaves our
host. Keep the bundle a plain `.tar` so its code can be read without downloading the weights. A wheel that is
byte for byte the file of the same name on PyPI, the PyTorch index (download.pytorch.org) or the official GitHub
release of flash-attn, causal-conv1d or mamba-ssm (checked against the published sha256) is a public package as
it is: it is not read. Ship public packages as those unmodified files; any other wheel is read if small, and a
large one that cannot be read sends the bundle to the gray zone.
- **clean:** the evaluation goes on as usual;
- **violation:** the submission is refused before the run; you read the verdict, with the lines it quotes,
  in your submission's status (`GET /v1/submissions/<id>`, signed with your hotkey; nobody else sees it);
- **gray zone:** a person looks at the code first; your submission keeps its place and its hold, and you read
  the decision (with our comment) in the same status.

A finding counts only if its quote is found word for word in your files. A refusal concerns that submission
only, not your hotkey.

## Cost

You pay the GPU pod that runs your detector and the code review of your bundle. There are no paid detectors.
- **Price card:** `configs/detector_price_card.json`: $4.5 per pod-hour including setup; the review's tokens
  at $4 per 1M in and $20 per 1M out (Claude Opus), typically $0.1–1.
- **Hold:** the maximum, $11 ($9 for 2 hours at $4.5, $2 for the review), is held from your balance when you
  submit.
- **Charge:** after the run you are charged the hours actually used at $4.5/h and the review, and the rest
  goes back to your balance. The review is charged whatever its verdict; a submission refused by the review
  pays the review only. The pod is never charged more than its $9.
- **Typical run:** a small model takes ~6 minutes of pod time (~$0.5–1); a large one up to the hold.
- **Paying:** payments arrive in TAO and are kept as USDC, as in the humanizer competition. The detector
  evaluator has **its own** deposit address per hotkey and its own balance.

A bundle that fails inside your code is charged like any run, for the pod time it used, and its answers count
as wrong. A failure on our side (no pod, a pod that died) is never charged: your submission runs again once on
another machine; if that fails too, it keeps its place and its hold and waits until we have looked at the
problem.

## Closed source

Unlike the humanizer competition, the detectors stay private:
- **Code and weights:** only the subnet owner sees them. Kings' code and weights are never published.
  Uncrowned bundles are not stored.
- **Leaderboard:** `GET /v1/leaderboard` shows hotkeys and scores only: no repo, no submission id, no link.
- **Licence:** `submission.json` must carry `MIT`, `Apache-2.0`, `BSD-3-Clause` or `OWNER-GRANT`. By
  submitting, you give the subnet owner the right to use your detector, also after the period ends.
- **Private repo:** your Hugging Face repo may be private, shared with our read account (see `/v1/info`). List
  the submitting hotkey in the repo at the pinned commit, as in the humanizer competition.
- **Crowned bundles:** a crowned bundle is copied to our private, encrypted archive. The crown counts at once.
  Every bundle's code is reviewed before its run (above). The owner may still look at a king's code later.
- **Code review:** the code (not the weights) is sent to Anthropic for the review (above).

## Checking a period

Every period's seed is committed on chain before it exists, and its texts and answers before the first
evaluation (detector-spec DD-17). `GET /v1/detector/periods` lists the commitments: `sha256(secret)`, the
seed block `B` and the notary's two remarks (`sn32-detector/1 ...`, `System.remark` by the notary wallet).
The seed is `sha256(secret ‖ blockhash(B))`: we committed to the secret before `B`'s hash existed, so we
could not choose it. After a period closes, its reveal (the secret, the config, the plan, the generator's
rows, the texts and the answers) is at `/v1/detector/periods/<id>/`; check it yourself:

    python humanizer/scripts/verify_detector_period.py --url https://<evaluator>/v1/detector/periods/<id>

It recomputes the seed, the plan, the Pile shards and the texts and answers bit for bit, and checks both
remarks on a public finney archive node.

## Rules that are the same as in the humanizer competition

- one submission per hotkey registration;
- one active submission per hotkey;
- the queue is ordered by payment time;
- a copy of an earlier commitment counts once;
- a hotkey that loses its registration loses its place in the payouts.
