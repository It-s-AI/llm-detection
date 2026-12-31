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
- **DD-02 ✅** (owner 2026-12-17) The detector competition and the humanizer competition get **50% each** of
  every validator's weights; the v1–v4 axon detection mechanism (validators querying the miners) is
  **retired**: validators set weights from the two signed leaderboards only and need no GPU or Ollama
  (`detection/validator/humanizer_mechanism.py`: `HUMANIZER_SHARE`, `DETECTOR_SHARE`, `combine`). A
  competition with no king to pay has its half **burned** (weight to the UID of the subnet owner's hotkey,
  the standard Bittensor burn); with no king in either, all of it is burned. The validator's default URL is
  `/v1/detector/leaderboard`; the public key is pinned (`DETECTOR_PUBLIC_KEY`, 2026-12-31): while the
  owner's baseline reigns or no leaderboard is served, the detector half is burned.
- **DD-03 ✅ Closed source.** Only the owner sees the miners' detectors: the kings' code and weights are never
  published (unlike D-70), uncrowned bundles are not stored, the leaderboard shows hotkeys and scores
  only. A bundle must carry `MIT`, `Apache-2.0`, `BSD-3-Clause` or `OWNER-GRANT` (the right of the owner to
  use the detector, also after the period). A private repository is shared with our read account
  (D-60); the crowned bundle goes to our **private** archive.
- **DD-04 ✅** (owner 2026-12-17) **Presumption of innocence**: a crown counts at once. The owner reads the
  kings' code now and then and bans an abuser (`scripts/detector_crown.py ban <hotkey> --reason ...`): its
  crowns are struck (the other kings close ranks, the leaderboard follows the king history), its new
  submissions are refused, queued ones given up unpaid. A review before the crown remains available as an
  option (the server's `--review`; `detector_crown.py approve|reject`).
- **DD-18 ✅** (owner 2026-12-23, 2026-12-28) **Code review before the run** (`detector_eval/code_review.py`,
  `configs/detector_code_review.md`): the bundle's code is read from the pinned commit (range reads of the plain
  tar: text files and small wheels, weights listed; a wheel identical to its PyPI or PyTorch-index file by
  sha256 is not read, a large data text file outside the code is shown by its head) and reviewed by Claude Opus
  (OpenRouter pinned to Anthropic).
  clean → the run; violation → refused before the run, the verdict with its quotes in the miner's signed status,
  the owner told; gray → waits for the owner without a time limit (`detector_crown.py code-ok|code-reject`), the
  decision and comment shown to the miner. Quotes are checked verbatim (a violation without one is gray; code not
  read in full is never clean). The miner pays the review (price card line), whatever the verdict; no hotkey ban
  for a refusal. Our side failing (the host, the model) pauses with a backoff, never charged.

## Data (a period)

- **DD-10 ✅** The texts are made by the validator's own data pipeline (`detection/validator/`): human texts
  from the Pile and CommonCrawl; AI texts by continuing a human prompt (human-then-AI 40/65, AI only 25/65)
  or by regenerating the middle of a human text (10/75 of the AI texts, models that allow it); then
  `subsample_words` (35–350 words) and the augmentations (synonyms, zero-width spaces, misspellings,
  deletions). Labels are per word, as the validator's.
- **DD-11 ✅** **10,000 texts** per period, **one period per week** (owner 2026-12-17, `period_days` 7; a period
  is built in ~10–12 h on one pod, ahead of its start). The mix is **pinned** (owner 2026-12-17): **25% human,
  25% pure AI** (the continuation alone), **50% mixed** (`human_then_ai`: the human prompt then the
  continuation; `in_the_middle`: a human text whose middle a model rewrote, at 0.24 of the mixed texts of the
  models that can (0.184 with the proprietary half); ~15% of the mixed half). The plan gives each model its count per mode (`mode_mix`,
  `detector_eval/plan.py`), the generator makes exactly those (the validator draws them at random per text).
  The first full period (full1, built before the pin) came out 25.1 / 24.7 / 50.2. There are no paid
  detectors, so the size is set by the time a 70B-class detector needs on one H100 (DD-21), not by cost.
- **DD-12 🟡** (owner 2026-12-22) **The first v5 release: all AI texts from open-source models** (the
  validator's 27 Ollama models, its weights), run on a rented GPU pod exactly as on a validator
  (`ai_split` 1.0/0.0 in `configs/detector_period.json`). Proprietary models come in a later release, which
  sets `ai_split` back to the planned half and half: **half from proprietary models** through OpenRouter, in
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
  and of the gold) is published at the start (notarized on chain, DD-17), the texts and gold at the reveal (D-01).
- **DD-16 ✅** (owner 2026-12-18) **Pile documents are drawn uniformly, never from a shard's head.** The
  validator's online stream reads the head of a shard (a 100k-document shuffle buffer), so an n-gram index of
  shard heads would label a period's human texts (and the human prefix of `human_then_ai` texts). The builder
  pod instead downloads `pile_shards` = **2 whole shards** of `monology/pile-uncopyrighted` (30 shards of
  ~11.15 GB: **~22.3 GB per period**, ~12M documents), chosen by the period's build seed, and draws every Pile
  document (human texts and prompts, one shared pool, none used twice) by reservoir sampling over all their
  lines (`detection/validator/pile_shards.py`, `period_generator.pile_pool`). The seed makes the period
  reproducible, so it is **secret until the reveal**: it comes from the period's on-chain commitment (DD-17)
  and is kept in the period's private `plan.json`. A resumed build keeps the seed (same shards) and
  draws other documents (salted by the rows it has). The validator's own online path is unchanged. Residual:
  someone who indexes all 30 shards (~335 GB compressed) can still look texts up; CommonCrawl texts come from
  random whole WET segments, as before.
- **DD-17 ✅** (owner 2026-12-23) **The seed is committed on chain and anyone can check it**, as the humanizer's
  (D-57, `detector_eval/commitments.py`). Before the build `detector_period.py commit` draws a 32-byte secret
  and posts, with the notary wallet, `sn32-detector/1 {"kind":"commitment", "commitment": sha256(secret),
  "seed_block": B, "config_sha256": ...}` before block B (B at least 50 blocks ahead). Once B is final the
  build seed is `subseed(sha256(secret ‖ blockhash(B)), "detector-build")`: it decides the plan, the Pile
  shards and documents, the generator's draws and the order of `assemble`; the build refuses any other
  config than the committed one. After `assemble`, `detector_period.py notarize` posts `{"kind":"manifest",
  "items_sha256", "gold_sha256", "n_texts", "block_hash"}`; the prod intake serves no period without both
  remarks. `/v1/detector/periods` shows every commitment; after the period closes `detector_period.py
  reveal` publishes the secret, the config, the plan, the builder's rows, the texts, the answers and every
  evaluation's start time at `/v1/detector/periods/<id>/`, and `scripts/verify_detector_period.py --url ...`
  checks: H(secret) = commitment, B's hash from a public archive node, the seed, the plan from the config
  and the seed, `assemble(rows, seed)` = the published texts and answers bit for bit = the manifest remark,
  the commitment before B, the manifest before the first evaluation. The LLM texts themselves are not
  reproducible bit for bit (GPU sampling): the seed proves the choices were not picked by hand, the
  manifest remark that the texts were fixed before any detector saw them. `--seed` builds are test-only
  (not verifiable, not served in prod).
- **DD-15 🟡** Generation methods beyond the validator's (paraphrase attacks, humanizer outputs, other
  prompts) are left for later versions.

## Submission and run

- **DD-20 ✅** Contract: `detect(texts: list[str]) -> list[list[float] | float]` — per text, the probability
  that each word (`text.split()`) is AI-written, or one probability for the whole text (applied to every
  word). Entrypoint `detect:detect` by default (`submission.json`). The harness is `harness_detector/run.py`.
- **DD-21 ✅** Run as the humanizer's (D-61, D-62): one H100 80 GB, a fresh pod per submission, the hardened
  inner container with `--network none`, 38 min (about 5 min to start + 0.2 s per text × 10,000), bundle ≤ 50 GB.
- **DD-22 ✅** A text without a valid answer (wrong length, a value outside [0, 1], not a number) scores as
  if every word were called wrong with full confidence.

## Score and crown

- **DD-30 ✅** The score is the validator's reward (`detection/validator/reward.py`) over every word of the
  period: the mean of `fp_score = 1 − FP / n_words`, `F1` of `round(p)` (0.5 rounds to 0) and average
  precision. `detector_eval/metric.py` equals it to 1e-9 (`tests/detector/test_metric.py`).
- **DD-31 ✅** The result also carries the score per tier (frontier/mid/cheap/open-source), per generation
  mode and per model (each AI group against all human texts): private, for the owner.
- **DD-33 🟡** Crown: paired bootstrap over texts (one weight vector for both), one-sided α = 5%, the crown if
  `q_0.05(ΔS) > δ_min`, δ_min = min(0.005, 0.1 × (1 − S_king)) (owner 2026-12-21: relative near the top, so
  a king at 0.99 is beaten by > 0.001, not by half of his remaining error) ⏳ (checked on A/A runs of the first real period).
- **DD-34 ✅** (owner 2026-12-17) The starting king is the owner's **random** baseline: a uniform random
  probability per word, seeded by the text (`scripts/make_detector_baselines.py`, `detector_cli.py
  king-baseline`, default `--run random`), paid nothing. On full1: random 0.624, `const` p=1 0.615, `const`
  p=0 0.521 (the floor of the reward on this mix: fp_score 1 and AP = the AI share), roberta-openai 0.615.
- **DD-35 ✅** (owner 2026-12-17) The leaderboard shows the **raw reward** (`S` at the crown).
- **DD-36 ✅** (owner 2026-12-18) **3 decimals while a period is open.** An exact public score is a label
  oracle (change the answer on one text, read the 6th decimal of `S`). Every public path (`/v1/results`,
  `/v1/submissions/<id>`'s evaluation, the signed leaderboard's `S`, and so the W&B mirror, which reads only
  those) carries `S`, `S_king`, `delta` and `lower_bound` at 3 decimals while the score's period is open and
  the exact values (6 decimals, from the private record) once it is closed, i.e. no longer `CURRENT`
  (`detector_eval/disclosure.py`; `/v1/results` says which in `exact_scores`). The crown is decided on the
  exact verdict, kept in the private record; the per-tier/mode/model breakdown (`score_outputs`) stays
  private. Statements carry no score.

## Payment

- **DD-40 ✅** (owner 2026-12-17) The miner pays the pod only. The hold is the maximum: **2 h at the card's pod
  price** ($4.5/h, the evaluator's GPU price cap: $9); the statement charges the hours used at that rate,
  the rest of the hold returns to the balance; a run longer than the hold is charged the hold at most
  (D-80, D-82). A period's data (~$40–50 of OpenRouter, ~$15–18 of GPU pod) is a shared cost, paid by the
  owner.
- **DD-42 ✅** (owner 2026-12-18) **A build is paid by the owner, never from the miners' money.** The
  builder's OpenRouter calls (through the proxy) and its pod book to their own lines of the detector ledger,
  `detector_build_openrouter` and `detector_build_lium` (`detector_eval.evaluate.BUILD_SERVICES`), which are
  not in the dynamic pool (`PoolLimit.services`): a build neither uses the room the miners' payments give nor
  is stopped by a full pool. They are reported apart: `build_spend.json` per build, `detector_cli.py spend`
  for the lines' totals next to the pool. Caps: `BUDGET_DETECTOR_BUILD_OPENROUTER_USD` and
  `BUDGET_DETECTOR_BUILD_LIUM_USD` are `inf` on prod (no fixed cap; unset they are 0 and every build is
  refused); each build stays bounded by its own `--max-usd` (the proxy) and `--max-hours` × `--max-price`
  (the rent's reservation); dev sets finite caps in `.env.v5`. The pool's weekly allowance
  (`SOFT_LIMIT_WEEKLY_USD`) no longer needs to cover the detector's builds.
- **DD-41 ✅** (owner 2026-12-17) **Failures**: a failure of the miner's code is the miner's (charged, every
  word scored wrong, DD-22). A failure on our side is never charged and **never retried on a timer**: the
  submission runs again once, at once, on another executor (the failed ones left out); a second failure
  parks it (hold kept, `paused_infra` in its record), **halts** the detector queue (`<state>/HALTED`, no
  new evaluation starts) and alerts the owner, who resumes it after a look (`detector_crown.py resume`).
  A king re-run that fails twice on a period halts the queue too.

## Changelog

| Date | Change |
|---|---|
| 2026-12-16 | Draft: the format, the data, the contract, the score and the closed-source rules (owner's request). |
| 2026-12-17 | Owner's decisions: DD-02 50/50 with the humanizer, axon detection retired, a competition without king burned; DD-04 automatic crown + bans; DD-11 one week, mix pinned 25/25/50; DD-34 random baseline; DD-35 raw score; DD-40 2-hour hold; DD-41 one retry elsewhere, then halt. |
| 2026-12-17 | Intake and worker (`detector_eval/worker.py`, `scripts/detector_intake_server.py`), pod-only price card (`configs/detector_price_card.json`, $4.5/h, $9 hold), encrypted private king archive, owner's review before a crown counts (`scripts/detector_crown.py`), signed leaderboard `sn32-detector-leaderboard/1` (hotkeys and scores), weights placeholder (`detector_eval/weights.py`, DD-02 open), miner docs (`detector-miners.md`). Not deployed. |
| 2026-12-18 | DD-16: the builder's Pile documents are drawn uniformly from 2 whole shards chosen by the secret build seed (~22.3 GB per period), not from a shard's head. |
| 2026-12-18 | DD-36: public scores at 3 decimals while their period is open, exact after it closes. |
| 2026-12-18 | DD-42: period builds book to the owner's own lines (`detector_build_*`), outside the miners' dynamic pool. |
| 2026-12-22 | DD-12: the first v5 release has open-source models only (`ai_split` 1.0/0.0); proprietary models in a later release. |
| 2026-12-23 | DD-17: the build seed is committed on chain (commit-reveal with the block hash, as D-57), the texts and answers notarized before the first evaluation, the reveal checkable with `verify_detector_period.py`. |
| 2026-12-28 | DD-21: the time limit is 38 minutes (about 5 minutes to start and load + 0.2 s per text), not 60. |
| 2026-12-28 | DD-18: Opus code review of every bundle before its run; the price card detector-2026-12-28 adds the review (hold $11). |
