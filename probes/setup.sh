#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base="$PWD/scratch/p12"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/scratch/uv-cache}" UV_LINK_MODE=copy UV_SYSTEM_CERTS=true
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/scratch/python}"
mkdir -p "$base"

prepare() {
    local src="$base/${1##*/}" rev="$2" env="$base/$3"
    if [[ ! -d "$src/.git" ]]; then
        git init -q "$src"
        git -C "$src" remote add origin "https://github.com/$1.git"
    fi
    if ! git -C "$src" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$src" fetch --depth 1 origin "$rev"
        git -C "$src" checkout --detach "$rev"
    fi
    test "$(git -C "$src" rev-parse HEAD)" = "$rev"
    git -C "$src" diff --quiet HEAD --
    if [[ ! -x "$env/bin/python" ]]; then
        uv venv --python "$4" "$env"
    fi
    uv pip sync --python "$env/bin/python" "probes/$3.txt"
    uv pip check --python "$env/bin/python"
}
prepare Apostal322/causalverse 1363d900927ccf1144c46d1cc8ba7ff38b083214 cv 3.12
prepare mjedmonds/OpenLock 9fcc831aab91c877cb9563c7c6dfc3801b96deeb lockenv 3.11
prepare kanishkg/boxing-gym b43e38cb03d09c13efa9cf4d9bae740d51157bfd box 3.12
