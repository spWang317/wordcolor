#!/bin/bash
# Double-click this file to open the Word Colour screen (macOS / Linux).
# The first start prepares a private Python environment inside this folder (a few minutes); later starts are immediate.
# Everything it fetches is kept inside this folder. To remove it all, delete the folder.
cd "$(dirname "$0")" || exit 1
ENV=".wordcolor-env"; TOOLS=".wordcolor-tools"
UV_VERSION="0.13.12"                                   # the set-up tool, pinned: its checksums are written here
say() { printf '\n%s\n' "$*"; }
fail() { say "Could not start: $*"; say "Press Enter to close this window."; read -r _; exit 1; }

if [ ! -f data/meta.json ]; then
  fail "the dictionary files are not here yet. Download them from the archive named in the README and put them in a folder called \"data\" next to this file, then start again."
fi
# downloads and caches stay inside this folder
export WORDCOLOR_DATA="$PWD/data" WORDCOLOR_WN="$PWD/.wordcolor-wn" PIP_CACHE_DIR="$PWD/$TOOLS/pip-cache" UV_CACHE_DIR="$PWD/$TOOLS/uv-cache"

with_uv() {
  say "Fetching a Python for this folder (about 40 MB)."
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) T=aarch64-apple-darwin; WANT=d905e1a64548255c3ed1235fc933e5f7d0d5b7351d2b458c715d47577fe1412c ;;
    Darwin-x86_64) T=x86_64-apple-darwin; WANT=ed4e96c5b2c69dc1d3f0866ad5e3b659eeb6bd3e0f2dcf60b7c7d8fa39e77e72 ;;
    Linux-x86_64) T=x86_64-unknown-linux-gnu; WANT=0bc2e0afabc7791518b20545e54bc5dec8c401b4063ce4b5060133a73210f8ee ;;
    Linux-aarch64) T=aarch64-unknown-linux-gnu; WANT=33566e9a9736a658745e843cae59e9d749c46b370ec1a96394a1bbae4cfc64bc ;;
    *) fail "this kind of computer is not supported by the automatic set-up. Install Python 3.12 and start again." ;;
  esac
  mkdir -p "$TOOLS" && curl -fsSL "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$T.tar.gz" -o "$TOOLS/uv.tar.gz" \
    || fail "the set-up tool could not be downloaded (is the internet connection working?)."
  GOT="$(shasum -a 256 "$TOOLS/uv.tar.gz" 2>/dev/null | cut -d' ' -f1)"; [ -n "$GOT" ] || GOT="$(sha256sum "$TOOLS/uv.tar.gz" | cut -d' ' -f1)"
  [ "$WANT" = "$GOT" ] || fail "the downloaded set-up tool is not the expected file; nothing was run."
  tar -xzf "$TOOLS/uv.tar.gz" -C "$TOOLS" --strip-components 1 || fail "the set-up tool could not be unpacked."
  rm -rf "$ENV"
  UV_PYTHON_INSTALL_DIR="$PWD/$TOOLS/python" "$TOOLS/uv" venv --seed --python 3.12 "$ENV" || fail "Python could not be fetched."
}

if [ ! -x "$ENV/bin/python" ] || ! "$ENV/bin/python" -c "import wordcolor" 2>/dev/null; then
  say "First start: preparing Word Colour in this folder. This takes a few minutes and needs an internet connection."
  rm -rf "$ENV"
  PY=""
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    p="$(command -v "$c" 2>/dev/null)" || continue
    # on macOS /usr/bin/python3 is a placeholder that opens an installer window unless the developer tools are present
    if [ "$p" = "/usr/bin/python3" ] && [ "$(uname -s)" = "Darwin" ] && ! xcode-select -p >/dev/null 2>&1; then continue; fi
    if "$p" -c 'import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)' 2>/dev/null; then PY="$p"; break; fi
  done
  if [ -n "$PY" ]; then
    say "Using the Python already on this computer ($("$PY" -V 2>&1))."
    "$PY" -m venv "$ENV" 2>/dev/null && "$ENV/bin/python" -m pip --version >/dev/null 2>&1 || { rm -rf "$ENV"; PY=""; }
  fi
  [ -n "$PY" ] || with_uv
  "$ENV/bin/python" -m pip install --disable-pip-version-check -q . || fail "the module could not be installed (is the internet connection working?)."
  say "Ready."
fi
say "Opening the Word Colour screen in your browser. Keep this window open while you use it; close it to stop."
"$ENV/bin/python" -m wordcolor "$@" || fail "the screen stopped with the message above."
