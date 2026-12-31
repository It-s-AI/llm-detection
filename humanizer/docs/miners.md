# Submitting a humanizer (SN32 humanizer competition)

This is the miner's guide to the humanizer competition: what to build, how to submit it, what you pay and
what you see. Prices, refunds and the exact rules are in [`billing-policy.md`](billing-policy.md); the
metric is in [`spec.md`](spec.md).

## 1. What you build

A **bundle**: one `bundle.tar` with your code, its Python wheels and your weights. It runs on one GPU, an H100 80GB
HBM3 or, when none can be rented, an H200 or H200 NVL (fit your code in 80 GB), with **no network**, within 60 minutes (counted from when your code starts: our download, checks and build never use your time), and is at most **50 GB**. The layout, the entrypoint contract
(`humanize(items) -> list[str]`) and a complete working example are in
[`examples/ref_humanizer`](../examples/ref_humanizer/README.md). Check your bundle locally before you pay:

```
python src/humanizer_eval/runner/bundle.py bundle.tar        # format check, prints the manifest
HUMEVAL_SUB=bundle HUMEVAL_IN=items_dir HUMEVAL_OUT=out python harness/run.py   # a real run
```

### Languages: English and Arabic

Every period holds **English and Arabic** texts (Arabic = **Modern Standard Arabic**, no dialect), and both count
in your one score S. The share of each language is set per period in the evaluator's `configs/period.json`
(`languages`; it starts at **50 % English / 50 % Arabic** and may be tuned later). The period's manifest shows
the actual counts (`lang_counts`). Both languages use the same genre mix and the same crown detectors
(GPTZero, Pangram, Originality.ai), and your Arabic outputs are compared only with Arabic human texts, your
English outputs only with English ones.

Every item your entrypoint receives names its language:

```
{"text": "...", "lang": "en", "genre": "academic"}
{"text": "...", "lang": "ar", "genre": "essay"}
```

* `lang` is `"en"` or `"ar"`. A batch can hold both languages.
* Route by `lang` as you like: **one model for both languages**, or **one model per language** in the same
  bundle (e.g. load both and send each item to its own).
* Return the text **in the item's language**: an output in another language fails the quality gates (level 0).
  Keep Arabic in Modern Standard Arabic; a dialect rewrite counts as a change of style.
* The languages weigh in S by their share of the items: a bundle that handles only English (e.g. returns
  the Arabic texts unchanged) is judged on the Arabic half as it is.

## 2. What you need

* **A hotkey registered on SN32.** Each registration of a hotkey can make **one** submission; to submit
  again, register a new hotkey (or the same one again after it was deregistered). Keep the hotkey
  registered while you hold a crown: a king whose hotkey loses its registration drops out of the payouts.
* **A Hugging Face account** with a model repo for the bundle: **public**, or **private and shared with our
  read account** (see below) when the evaluation starts.
* **TAO** for the evaluation hold. Your balance is kept in USDC and shared by all hotkeys of your coldkey
  (what is left after a run pays for the next one from a new hotkey); a typical quote is about 110–150 USDC,
  depending on the period's number of texts (`miner_submit.py --api <evaluator> info`). You are charged the metered cost (usually less) and the rest stays on your balance.

## 3. Submit

The one-command way (needs `pip install "bittensor==10.5.0" huggingface_hub`, the validators' version: bittensor 11 changed its API; and `huggingface-cli login` for the
upload):

```
python scripts/miner_submit.py --api https://<evaluator> --wallet <coldkey> --hotkey <hotkey> \
    publish --repo <you>/<repo> --file bundle.tar --wait
```

It does three things, which you can also do yourself:

1. **Upload** `bundle.tar` to the root of your model repo and note the **full commit sha** (40 hex
   characters) of the commit that contains it.
2. **Commit on chain**, from the same hotkey, the string `<you>/<repo>@<commit sha>`:
   ```python
   import bittensor as bt
   from bittensor_wallet import Wallet
   bt.Subtensor("finney").set_commitment(Wallet(name="<coldkey>", hotkey="<hotkey>"), 32,
                                         "<you>/<repo>@<40-hex commit sha>")
   ```
   It must fit in 128 bytes and be made **after** your hotkey's current registration.
3. **Submit** through the API (requests are signed with your hotkey; the script does it):
   `miner_submit.py ... submit --commitment "<you>/<repo>@<sha>"`. If the evaluator has not seen your
   commitment yet (it reads the chain every few minutes), you get "no commitment ... yet": retry shortly.

### Paying

There is no web site to log in to: everything happens in the terminal. You pay in TAO; your balance is
USDC.

1. If your balance does not cover the quote, `publish` / `submit` prints your hotkey's **deposit
   address**, the TAO to send and the deadline (the quote's lifetime, **60 minutes**). The amount is the
   USDC missing plus a 5% buffer at the current rate, plus the bridge's cost; the rest stays on your
   balance.
2. Send it: add `--send` to transfer it from your wallet's coldkey at once, or use `btcli wallet transfer
   --dest <address> --amount <tao>`, any wallet or an exchange.
3. Run `miner_submit.py ... paid <submission_id>`. Your TAO is bridged to Base and swapped to USDC (a few
   minutes); once your balance covers the quote the submission joins the queue. Running `paid` again is
   safe, and we also notice the TAO by ourselves, so the queue follows the order of payment even if you
   forget this step.

The deposit address is yours for good (`deposit` shows it, with the rate and your balance): TAO sent there
at any time is converted and credited. TAO sent before the deadline counts if it lands up to an hour after
it. A window that closes unpaid expires the submission; that does not use your registration, so just
submit again. Submissions run one at a time, in the order they were paid. How the conversion works and its
risks: [`billing-policy.md`](billing-policy.md#paying-in-tao).

### The version is pinned

Only the exact commit in your commitment is evaluated. Branch and tag names (`main`, `v1`), short shas
and anything else are refused, and a branch named like your commit makes the submission ambiguous and is
refused too. The bundle's sha256 is read from that commit's metadata when you submit and checked again
when the pod downloads it, so **pushing to the repo after submitting changes nothing**: to evaluate a new
version, register a new hotkey, commit the new sha and submit again.

### Private repos: share them with our read account

Your repo may stay **private** the whole time, so other miners cannot see or copy your bundle (the
commitment on chain names the repo). Two things are needed:

1. **List your hotkey** in a file `sn32_hotkeys.txt` at the root of the repo, in the commit you pin (one
   hotkey ss58 address per line; `#` starts a comment). Only hotkeys listed there may submit that commit
   while the repo is private: our account reads every repo shared with it, so without this anyone could
   copy your public commitment string and submit your model as theirs.
2. **Give read access** to our Hugging Face account, named in `GET <evaluator>/v1/info` →
   `private_repos.share_with`:

* a repo under your user: *Settings → Collaborators*, add the account (read);
* a repo under an organization: add the account to the organization (read role);
* a **gated** repo works only once that account has been granted access; a private repo is simpler.

`miner_submit.py publish --keep-private ...` does the first step for you (the upload commit carries
`sn32_hotkeys.txt` with your hotkey, keeping the hotkeys already listed), never makes the repo public and
prints the account to share it with; the second step is yours. Without the flag the script also lists your
hotkey, but makes the repo public once you have paid.

We read the bundle with that account; the pod gets only the Hub's short-lived signed download link, never
a token. Share it before you submit: then the sha256 and the hotkey list are read and checked at once. We
take no tokens from miners. Like every bundle, it runs on a rented GPU server (Lium), whose operator can in
principle see what runs there.

Or keep it public. You may also keep the repo private while you submit and pay and make it public right
after (what `miner_submit.py publish` does by default; with `--send` as soon as the TAO is sent). Either way the bundle is read
when the evaluation starts. A repo we cannot read then waits up to 15 minutes from the moment your payment
was credited; if we still cannot read it after that, it is refused: nothing is charged, but the
registration counts as used. An identical copy from another hotkey counts only for whoever committed it on chain
first (a later copy is refused or dropped, nothing charged).

## 4. What happens next

`miner_submit.py ... status <submission_id> --wait` shows the stage: `awaiting_payment`, `queued`
(with your place), `running`, `gating`, `detecting`, `scoring`, then `done` (or `failed` if our side
failed: nothing is charged and your registration stays usable). When it is done you see:

* `S`, the crown decision, the king's `S_king`, `delta` and the confidence `lower_bound`;
* how many of your outputs got quality level 1 / 0.75 / 0.5 / 0, overall and per gate (`levels`, `gates`);
* per detector: evasion `E`, `auroc` and the mean "human" probability `p_human`;
* `charged_cents` (cents of USDC), and the itemized statement (`statement <submission_id>`).

Your outputs and the judges' written reasons are published when the period closes (they quote the
hidden texts): `GET <evaluator>/v1/periods/<id>/files.json` lists the files, and
`scripts/verify_period.py` recomputes every score and crown test from them. If you won, the stage goes through `archiving`: we download your bundle again from the pinned
commit into our archive, and **the crown counts only when that copy matches** (keep the commit
downloadable until then). Re-runs of the king on later periods use our copy.

**Publication.** 12 hours after the coronation `GET /v1/kings` links the king's bundle. The link is your
repo at the pinned commit (`huggingface.co/<you>/<repo>/tree/<sha>`), but only if anyone can download that
commit without a token. We check the link every 6 hours. If the repo is (or became) private, gated, deleted, or has a branch named like the commit, we publish our archived copy in a
public repo of ours instead, and that copy stays.

## 5. Money

`balance` shows your balance in USDC (`balance_usdc`, `available_usdc`) and your deposits on their way.
`refund --key <any-unique-key> [--amount-usdc X]` sends USDC of your balance back in TAO, at the rate of
that moment, to **any address you name** with `--to` (default: your wallet's coldkey; about 30 minutes); `--quote` shows what it would
send without moving money, and `refund-status --key <key>` shows the TAO sent and the bridge message.
The way back costs about 3.9 USDC (bridge fee and gas), taken from the amount. Retrying with the same key
never refunds twice; refunds are refused while one of your submissions is held. See
[`billing-policy.md`](billing-policy.md#refunds).

## 6. Payouts

> **v5 (on this branch; on `main` about a week after the announcement):** the humanizer competition and the
> new detector competition ([`detector-miners.md`](detector-miners.md)) get **50% each** of every
> validator's weights; the axon detection mechanism is retired (validators query no miners and need no GPU).
> A competition with no miner king has its 50% **burned** (weight to the subnet owner's UID). The v4 text
> below describes the split before v5.

The competition gets 35% of every validator's weights (detection keeps 65%; SN32 v4, one weight vector)
and pays 85% of it to the current king and 10% / 5% to the two previous kings with different hotkeys; the
share of a missing previous king goes to the current king. Nothing is burned. The split and the shares are
fixed in the validator code; the leaderboard signed by the subnet owner tells validators only who the kings are.
