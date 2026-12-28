#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/scratch/uv-cache}" UV_SYSTEM_CERTS=true UV_LINK_MODE=copy
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/scratch/python}"
if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.12 .venv; fi
uv pip install --python .venv/bin/python -r mechanism/requirements.txt
case "${1:-cpu}" in
 cpu) ;;
 cuda13|cuda12) uv pip install --python .venv/bin/python "jax[$1]==0.8.3" ;;
 *) echo 'choose cpu, cuda13 or cuda12'; exit 2 ;;
esac
uv pip check --python .venv/bin/python
