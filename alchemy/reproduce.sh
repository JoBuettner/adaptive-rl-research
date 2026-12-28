#!/usr/bin/env bash
# Requires the two local environments from alchemy/setup.sh and mechanism/setup.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=scratch/chem
mkdir -p "$base"
g++ -std=c++17 -O3 -Wall -Wextra alchemy/pair.cpp -o "$base/pair"
./alchemy/python.sh -m alchemy.tables
./alchemy/python.sh -m unittest alchemy.test_learning alchemy.test_alchemy
case "${1:-smoke}" in
  smoke)
    .venv/bin/python -m alchemy.learn 23 50
    .venv/bin/python -m alchemy.audit --smoke
    ./alchemy/python.sh -m alchemy.tables --check "$base"/replay-23-*.npz
    exit 0 ;;
  train)
    for seed in 41 42 43; do
      .venv/bin/python -m alchemy.learn "$seed" 1500
    done ;;
  replay)
    for seed in 41 42 43; do test -f "$base/p$seed.npz"; done ;;
  *) echo "choose smoke, train or replay"; exit 2 ;;
esac
.venv/bin/python -m alchemy.audit
./alchemy/python.sh -m alchemy.tables --check "$base"/replay-4?-*.npz
.venv/bin/python -m alchemy.overlap
./alchemy/python.sh -m alchemy.control
./alchemy/python.sh -m alchemy.pairs
for file in map.csv graph.csv audit.csv control.csv; do
  cmp "$base/$file" "results/alchemy-learning/$file"
done
