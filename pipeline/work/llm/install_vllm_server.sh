#!/usr/bin/env bash
# OPTIONAL — only if the plain `~/wc-llm-venv/bin/pip install --timeout 300 --retries 10 vllm` failed (slow downloads,
# ). Downloads the wheels first, retrying until complete, then installs offline into ~/wc-llm-venv.
# Usage: bash install_vllm_server.sh <vllm version>   (see: ~/wc-llm-venv/bin/pip index versions vllm)
set -euo pipefail
V=${1:?give the vllm version to pin, e.g. from: ~/wc-llm-venv/bin/pip index versions vllm}
VENV=~/wc-llm-venv; [ -x $VENV/bin/python ] || python3 -m venv $VENV
export PIP_DEFAULT_TIMEOUT=600 PIP_RETRIES=15
mkdir -p ~/wc-wheels
until $VENV/bin/pip download "vllm==$V" -d ~/wc-wheels --timeout 600 --retries 15; do echo "download interrupted — retrying in 15 s"; sleep 15; done
$VENV/bin/pip install --no-index --find-links ~/wc-wheels "vllm==$V"
$VENV/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count)"
echo "installed; remove the wheel folder to recover 8–10 GB:  rm -rf ~/wc-wheels"
