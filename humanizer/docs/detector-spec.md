# Specification: SN32 detector competition (v5, draft)

The humanizer competition's machinery ([`spec.md`](spec.md)) applied to detectors: miners submit a
detector, it scores the hidden texts of a period, the best detector holds the crown. Decisions are numbered
`DD-xx`; where a decision is the humanizer's unchanged it points at the `D-xx` there.

Statuses: **✅ accepted**, **🟡 default (can be changed)**, **⏳ decided by the pilot**.

## Format

- **DD-01 ✅** The same format as the humanizer: one king, challengers compared with the king on the same
  texts (D-11), payouts 85/10/5 to the current king and the two previous distinct hotkeys (D-12), the same
  signed leaderboard (D-92, with its own schema and key), the same intake: on-chain commit of
  `<repo>@<commit>`, signed requests, payment, one queue (D-60, D-66, D-80, D-82).
- **DD-02 🟡** The share of the validator's weights: not decided (the validator code carries a placeholder).
- **DD-03 ✅ Closed source.** Only the owner sees the miners' detectors: the kings' code and weights are never
  published (unlike D-70), uncrowned bundles are not stored, the leaderboard shows hotkeys and scores
  only. A bundle must carry `MIT`, `Apache-2.0`, `BSD-3-Clause` or `OWNER-GRANT` (the right of the owner to
  use the detector, also after the period). A private repository is shared with our read account
  (D-60); the crowned bundle goes to our **private** archive.
- **DD-04 ✅** Since nobody else reads the kings' code, the owner reviews a candidate king's code for sandbox
  abuse before the crown pays (D-63's public review does not exist here).

## Data (a period)

- **DD-10 ✅** The texts are made by the validator's own data pipeline (`detection/validator/`): human texts
  from the Pile and CommonCrawl; AI texts by continuing a human prompt (human-then-AI 40/65, AI only 25/65)
  or by regenerating the middle of a human text (10/75 of the AI texts, models that allow it); then
  `subsample_words` (35–350 words) and the augmentations (synonyms, zero-width spaces, misspellings,
  deletions). Labels are per word, as the validator's.
- **DD-11 🟡** **10,000 texts** per period: 25% human, 75% AI (the validator's 25/75). There are no paid
  detectors, so the size is set by the time a 70B-class detector needs on one H100 (DD-21), not by cost.
- **DD-12 🟡** AI texts: **half from open-source models** (the validator's 27 Ollama models, its weights), run
  on a rented GPU pod exactly as on a validator; **half from proprietary models** through OpenRouter, in
  three tiers by share of the proprietary half: frontier 35% (GPT-6.3 Astra, Claude Fable 5.2, Claude Opus
  5.5, Gemini 4 Carbon, Grok 4.7), mid 40% (GPT-6.2 Sol, Claude Sonnet 5.5, Gemini 4 Hydrogen, Qwen4 Max,
  DeepSeek V4 Pro, Kimi K3.1 Pro, GLM-5.4, Mistral Large 4), cheap 25% (GPT-6 Luna, Claude Haiku 5.5,
  Gemini 3.8 Flash, DeepSeek V4.1 Flash) (`configs/detector_period.json`). Reasoning is off where the model
  allows it, low where it does not. Sampling: temperature ~ N(1, 0.3) clipped to [0, 2], greedy 10%, top_p
  ~ U(0.5, 1), drawn per text (the validator's).
- **DD-13 ✅** The builder pod never holds a key: proprietary models are reached through the evaluator's proxy
  over an ssh reverse tunnel; the proxy allows only the plan's models, caps `max_tokens`, books every call
  in the spend ledger (D-91) and routes under the hidden-data policy (D-90).
- **DD-14 ✅** A period's texts and gold are encrypted at rest; `manifest.json` (counts, sha256 of the texts
  and of the gold) is published at the start, the texts and gold at the reveal (D-01).
- **DD-15 🟡** Generation methods beyond the validator's (paraphrase attacks, humanizer outputs, other
  prompts) are left for later versions.

## Submission and run

- **DD-20 ✅** Contract: `detect(texts: list[str]) -> list[list[float] | float]` — per text, the probability
  that each word (`text.split()`) is AI-written, or one probability for the whole text (applied to every
  word). Entrypoint `detect:detect` by default (`submission.json`). The harness is `harness_detector/run.py`.
- **DD-21 ✅** Run as the humanizer's (D-61, D-62): one H100 80 GB, a fresh pod per submission, the hardened
  inner container with `--network none`, 60 min, bundle ≤ 50 GB.
- **DD-22 ✅** A text without a valid answer (wrong length, a value outside [0, 1], not a number) scores as
  if every word were called wrong with full confidence.

## Score and crown

- **DD-30 ✅** The score is the validator's reward (`detection/validator/reward.py`) over every word of the
  period: the mean of `fp_score = 1 − FP / n_words`, `F1` of `round(p)` (0.5 rounds to 0) and average
  precision. `detector_eval/metric.py` equals it to 1e-9 (`tests/detector/test_metric.py`).
- **DD-31 ✅** The result also carries the score per tier (frontier/mid/cheap/open-source), per generation
  mode and per model (each AI group against all human texts): private, for the owner.
- **DD-33 🟡** Crown: paired bootstrap over texts (one weight vector for both), one-sided α = 5%, the crown if
  `q_0.05(ΔS) > δ_min`, δ_min = 0.005 ⏳ (to be set from A/A runs on the first real period, as D-25).
- **DD-34 🟡** The starting king is the owner's baseline (a public detector, `roberta-openai`, or the
  validator's reference miner), paid nothing.

## Payment

- **DD-40 🟡** The miner pays the pod (~$3–5 per run on an H100); a reserve of ~$10 per submission is held
  and settled at the actual cost (D-80, D-82). A period's data (~$40 of OpenRouter, ~$15 of GPU pod) is a
  shared cost, paid by the owner (as the humanizer's period costs).

## Changelog

| Date | Change |
|---|---|
| 2026-12-16 | Draft: the format, the data, the contract, the score and the closed-source rules (owner's request). |
| 2026-12-17 | Intake and worker (`detector_eval/worker.py`, `scripts/detector_intake_server.py`), pod-only price card (`configs/detector_price_card.json`, $4.5/h, $9 hold), encrypted private king archive, owner's review before a crown counts (`scripts/detector_crown.py`), signed leaderboard `sn32-detector-leaderboard/1` (hotkeys and scores), weights placeholder (`detector_eval/weights.py`, DD-02 open), miner docs (`detector-miners.md`). Not deployed. |
