#!/bin/zsh
# One-time setup on the capture Mac. Needs: Google Chrome installed, internet. Stops at the first error.
set -e
cd "$(dirname "$0")"
if [ ! -d "/Applications/Google Chrome.app" ]; then echo "Google Chrome is not installed: install it from google.com/chrome first."; exit 1; fi
# Python: newest available of 3.13 / 3.12 / 3.11 / 3.10 (python.org), else the macOS one (/usr/bin/python3, 3.9); 3.8 is not used
PY=""
for c in python3.14 python3.13 python3.12 python3.11 python3.10 /usr/bin/python3 python3; do
  p=$(command -v $c 2>/dev/null) || continue
  if "$p" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' 2>/dev/null; then PY=$p; break; fi
done
if [ -z "$PY" ]; then echo "No Python 3.9 or newer found. Install Python 3.12 from python.org (or run: xcode-select --install) and run ./setup.sh again."; exit 1; fi
if "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then SEL=4.51.0; else SEL=4.36.0; fi
echo "using $PY ($("$PY" --version 2>&1)), selenium $SEL"
rm -rf .venv
"$PY" -m venv .venv
./.venv/bin/python -m pip install --quiet --upgrade pip
./.venv/bin/pip install --quiet "selenium==$SEL" pillow numpy
./.venv/bin/pip freeze > pip_freeze.txt
./.venv/bin/python -c "import selenium, PIL, numpy; print('packages ok: selenium', selenium.__version__)"
S=$(./.venv/bin/python -c "from paths import shots_root; print(shots_root())"); mkdir -p "$S"; touch "$S/.wc_shots"                      # marks the right pictures folder
free_gb=$(df -g "$S" | tail -1 | awk '{print $4}')
echo "pictures folder: $S — free there: ${free_gb} GB (need about 45 GB)"
if [ "$free_gb" -lt 50 ]; then echo "WARNING: less than 50 GB free where the pictures go — see README (shots_dir.txt)."; fi
echo "setup done"
