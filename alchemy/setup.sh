#!/usr/bin/env bash
# Run from any directory. Keep upstream and build products outside tracked files.
set -euo pipefail
cd "$(dirname "$0")/.."
rev=68a26254b5c0f15e84fa0c15d66bf0c626ede8e0
base="$PWD/scratch/symbolic"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/scratch/uv-cache}" UV_LINK_MODE=copy UV_SYSTEM_CERTS=true
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/scratch/python}"
mkdir -p "$base"
if [[ ! -d "$base/source/.git" ]]; then
    git init -q "$base/source"
    git -C "$base/source" remote add origin https://github.com/google-deepmind/dm_alchemy.git
fi
if ! git -C "$base/source" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$base/source" fetch --depth 1 origin "$rev"
    git -C "$base/source" checkout --detach "$rev"
fi
test "$(git -C "$base/source" rev-parse HEAD)" = "$rev"
git -C "$base/source" diff --quiet HEAD --
if [[ ! -x "$base/env311/bin/python" ]]; then
    uv venv --python 3.11 "$base/env311"
fi
uv pip sync --python "$base/env311/bin/python" alchemy/requirements.txt
uv pip check --python "$base/env311/bin/python"
cd "$base/source"
"$base/env311/bin/python" -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. dm_alchemy/{encode,protos}/*.proto
