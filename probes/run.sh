#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base="$PWD/scratch/p12"
if [[ ${1:-} == --study ]]; then
    set -- "${2:-scratch/p12-study}" --study
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYGLET_SHADOW_WINDOW=false
export PYTENSOR_FLAGS="base_compiledir=$base/cache" MPLCONFIGDIR="$base/mpl" XDG_CACHE_HOME="$base/cache"
for pair in cv:causalverse/src lockenv:OpenLock box:boxing-gym/src; do
    env=${pair%:*}
    PYTHONPATH="$base/${pair#*:}" "$base/$env/bin/python" -m "probes.$env" "$@"
done
PYTHONPATH="$base/causalverse/src" "$base/cv/bin/python" -m probes.response "$@"
python3 -m probes.analyze "${1:-scratch/p12-smoke}"
