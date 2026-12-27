#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/scratch/symbolic/source" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec scratch/symbolic/env311/bin/python "$@"
