# 🧑‍🏫 Validating

# System Requirements

Validators will need enough processing power to inference multiple models. It is required to have a GPU (we commend NVIDIA A100) with minimum 80GB of VRAM. 
Also you need to have at least 1T of disk space.

## Installation

Make sure that your server provider support systemd (RunPod doesn't support it).
Otherwise ollama service won't be restarting automatically and you'll have to restart it on your own from time to time.

1. Clone the repo

```bash
apt update && apt upgrade -y
git clone https://github.com/It-s-AI/llm-detection
```

1. Setup your python [virtual environment](https://docs.python.org/3/library/venv.html) or [Conda environment](https://conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html#creating-an-environment-with-commands).
2. Install the requirements. From your virtual environment, run

```shell
cd llm-detection
python3 -m pip install -e .
python3 -m pip uninstall mathgenerator -y
python3 -m pip install git+https://github.com/synapse-alpha/mathgenerator.git
```

1. Make sure you've [created a Wallet](https://docs.bittensor.com/getting-started/wallets) and [registered a hotkey](https://docs.bittensor.com/subnets/register-and-participate).

```bash
btcli w new_coldkey
btcli w new_hotkey
btcli s register --netuid 32 --wallet.name YOUR_COLDKEY --wallet.hotkey YOUR_HOTKEY
```

1. Export wandb api key for logging

```bash
export WANDB_API_KEY="<YOUR_WANDB_API_KEY>"
```

## Install driver

Install PM2 and the jq package on your system.

```bash
sudo apt update && sudo apt install jq && sudo apt install npm && sudo npm install pm2 -g && pm2 update
```

Make `run.sh` file executable.  

```bash
chmod +x run.sh
```

So Ollama models can detect GPUs on your system

```bash
apt update
apt install lshw -y
```

## Download models

Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Run ollama service in background (make sure that you don't have any running instances of ollama before running this command)

```
pm2 start --name ollama "ollama serve"
```

If you want to update your pulled models run this:

```
ollama list | tail -n +2 | awk '{print $1}' | while read -r model; do
  ollama pull $model
done
```

Install cc_net (validator-only).

First install the project and the build toolchain cc_net needs to compile
kenlm/sentencepiece:

```bash
sudo apt-get install build-essential cmake libboost-system-dev libboost-thread-dev libboost-program-options-dev libboost-test-dev zlib1g-dev libbz2-dev liblzma-dev zip unzip -y
rm -rf detection.egg-info
pip install -e .
python -c "import bittensor, detection; print('ok', bittensor.__version__)"
```

The install above must build `detection` (not `cc-net`) and pull `bittensor`.
If you use `uv` and the wrong package builds, run `uv cache clean && uv pip install -e . --refresh` before continuing.

Then build and install cc_net itself. `TAR_OPTIONS=--no-same-owner` avoids a
`tar: Cannot change ownership ... Operation not permitted` failure when running
as root in a container. Install cc_net (editable) *before* `make install` so
that `make` skips its own internal `pip install .` step.

```bash
cd cc_net
export TAR_OPTIONS="--no-same-owner"
pip install -e .
make install
make lang=en dl_lm
cd ..
```

Note: cc_net must be installed into the same environment your validator runs in.
If you manage the venv with `uv`, use `uv pip install -e .` instead of
`pip install -e .` — the plain `pip` binary does not exist inside a uv venv, so
cc_net would silently install elsewhere (or not at all) and you'd hit
`ModuleNotFoundError: No module named 'cc_net'` when starting the validator.

## Running the Validator

Note (from bittensor docs): the validator needs to serve an Axon with their IP or they may be blacklisted by the firewall of serving peers on the network.

If you want to properly serve your Axon you need to change --axon.port from 70000 to a real one.

```bash
pm2 start run.sh --name llm_detection_validators_autoupdate -- --wallet.name YOUR_COLDKEY --wallet.hotkey YOUR_HOTKEY --axon.port 70000 --neuron.device cuda:0
```


## v5: the detector competition replaces axon detection

From v5 a validator sets its weights from two signed leaderboards only, 50/50: the **humanizer
competition** (`/v1/leaderboard`, schema `sn32-humanizer-leaderboard/2`) and the **detector competition**
(`/v1/detector/leaderboard`, schema `sn32-detector-leaderboard/1`, its own pinned key). Each gives 85/10/5
to its current and two previous kings; a competition with no king to pay has its half burned (the weight goes to
the subnet owner's UID), and with no king at all both halves are burned. The validator no longer generates texts or queries the
miners: **no GPU and no Ollama are needed any more** (the sections above about drivers and models are for
v4 and older). New flags: `--detector.disable`, `--detector.urls`, `--detector.public_key`,
`--neuron.loop_sleep_s` (60). The v4 query flags are still accepted and ignored.

## Humanizer competition (v4)

From v4 the subnet runs two competitions on **one** set of weights; there is no second mechanism.

* **Detection** (unchanged): your validator scores the detection miners as before. They get **80%** of
  your weights, in the same proportions as in v3.
* **Humanizer competition**: the other **20%**, split 85% / 10% / 5% between the current king and the two
  previous kings with distinct hotkeys. The subnet owner's evaluator (its code is in
  [`humanizer/`](../humanizer)) runs the miners' humanizers against paid AI detectors and publishes **who
  the kings are** (their hotkeys, newest first) as a **signed leaderboard**. Your validator fetches it,
  checks the ed25519 signature against the key built into the release, the subnet, the expiry and that
  the sequence number never goes back, drops kings that are not in the metagraph (the rest close ranks)
  and gives the shares of missing slots to the current king. You run no extra evaluation, need no new API
  key and pay nothing extra.

The split and the 85/10/5 shares are constants of this code (`HUMANIZER_SHARE`, `KING_SHARES` in
`detection/validator/humanizer_mechanism.py`), so every validator on the same release sets them the same
way.

If no fresh leaderboard can be had (the owner's server is down, a bad signature), the kings of the last
valid leaderboard keep their share; it is kept on disk and survives restarts. When there is no king to pay
(the owner's baseline is king, none of the kings is registered, or the validator has never received a
valid leaderboard), the validator uses the detection weights alone: the humanizer 20% goes to detection.
Nothing is burned.

An older v4 validator (leaderboard schema `sn32-humanizer-leaderboard/1`) refuses the new leaderboard and
keeps paying the kings of the last `/1` leaderboard it had until it is updated.

**Updating.** v4 is on `main`. A validator started with `run.sh` on `main` updates itself: within ~30 minutes
it sees the new `__version__` (4.x), pulls, runs `pip install -e .` and restarts (no new packages, no new
flags). If you switched to the `v4` branch earlier, switch back to `main` once, so that later updates reach you:

```bash
git fetch origin && git checkout main && git pull && pip install -e .
pm2 restart llm_detection_validators_autoupdate     # or however you run the validator
```

| Flag | Default | Meaning |
|---|---|---|
| `--humanizer.urls` | built-in | comma-separated leaderboard URLs (a mirror, for example) |
| `--humanizer.public_key` | built-in | hex ed25519 public key of the leaderboard signer |
| `--humanizer.disable` | off | leave the humanizer competition out (not recommended: your weights then differ from the other validators') |
