#!/usr/bin/env bash
# Set up a rented GPU pod like a validator (docs/validating.md), for the detector competition's period
# builder: the repository's requirements, nltk data, cc_net with its English models, and Ollama when the
# plan has open-source models. Runs from /work/repo (the repository's code, uploaded by the builder).
#   bash detector_pod_setup.sh <with_ollama: 0|1>
set -euo pipefail
trap 'echo "SETUP_FAILED at line $LINENO: $BASH_COMMAND"; tail -20 /work/ollama_install.log /work/ccnet_install.log 2>/dev/null' ERR
WITH_OLLAMA=${1:-1}
cd /work/repo
export DEBIAN_FRONTEND=noninteractive TAR_OPTIONS=--no-same-owner PIP_ROOT_USER_ACTION=ignore
# pods lose their network for minutes now and then (2026-12-16): network steps get a few tries
retry() { local k; for k in 1 2 3 4; do "$@" && return 0; sleep $((20 * k)); done; "$@"; }
retry apt-get update -qq >/dev/null
retry apt-get install -y -qq build-essential cmake libboost-system-dev libboost-thread-dev \
  libboost-program-options-dev libboost-test-dev zlib1g-dev libbz2-dev liblzma-dev zip unzip wget curl lshw zstd pciutils \
  >/dev/null
# a venv of our own (Python 3.11, uv): the template's Python and its preinstalled packages do not matter
curl -LsSf https://astral.sh/uv/install.sh | sh >/work/uv_install.log 2>&1
export PATH="$HOME/.local/bin:$PATH"
uv venv -q --python 3.11 /work/venv
. /work/venv/bin/activate
uv pip install -q -e . 2>&1 | tail -5
uv pip uninstall -q mathgenerator 2>/dev/null || true
python - <<'EOF2'
import nltk
for p in ("punkt", "punkt_tab", "stopwords", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"):
    nltk.download(p, quiet=True)
EOF2
# downloads (pip, the LM from dl.fbaipublicfiles.com) fail now and then on pods: 3 tries, then the log's tail
ok=0
for k in 1 2 3; do
  if ( cd cc_net && uv pip install -q -e . && make install >/work/ccnet_install.log 2>&1 \
       && make lang=en dl_lm >>/work/ccnet_install.log 2>&1 ); then ok=1; break; fi
  sleep $((30 * k))
done
[ "$ok" = "1" ] || { tail -20 /work/ccnet_install.log; false; }
if [ "$WITH_OLLAMA" = "1" ]; then
  curl -fsSL https://ollama.com/install.sh | sh >/work/ollama_install.log 2>&1
  # models live on the pod's largest disk; OLLAMA_NUM_PARALLEL lets one model serve a few requests at once;
  # current Ollama loads a model with its full context (llama3.1: 131k tokens, a 214 GB KV cache, 2026-12-16):
  # 8k is plenty for a 1500-char prompt and 900 tokens out
  mkdir -p /work/ollama
  OLLAMA_MODELS=/work/ollama OLLAMA_NUM_PARALLEL=4 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve >/work/ollama.log 2>&1 &
  for i in $(seq 1 30); do curl -fs http://127.0.0.1:11434/api/tags >/dev/null && break; sleep 2; done
fi
echo SETUP_OK
