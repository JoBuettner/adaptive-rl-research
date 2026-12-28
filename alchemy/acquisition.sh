#!/usr/bin/env bash
# First run alchemy/setup.sh and mechanism/setup.sh cpu.
set -euo pipefail
cd "$(dirname "$0")/.."
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=scratch/acquire
mkdir -p "$base" scratch/chem
g++ -std=c++17 -O3 -Wall -Wextra alchemy/pair.cpp -o scratch/chem/pair
./alchemy/python.sh -m alchemy.tables
./alchemy/python.sh -m unittest alchemy.test_acquisition alchemy.test_learning alchemy.test_alchemy
.venv/bin/python -m unittest alchemy.test_episodic
./alchemy/python.sh -m alchemy.choice
case "${1:-smoke}" in
  smoke) .venv/bin/python -m alchemy.episodic 60 15; exit 0 ;;
  train)
    for i in 61 62 63; do .venv/bin/python -m alchemy.episodic "$i" 1500; done ;;
  replay) for i in 61 62 63; do test -f "$base/p$i.npz"; done ;;
  *) echo 'choose smoke, train or replay'; exit 2 ;;
esac
./alchemy/python.sh -m alchemy.field --generate
.venv/bin/python -m alchemy.field
./alchemy/python.sh -m alchemy.tables --check "$base"/replay-6?-*.npz
./alchemy/python.sh -m alchemy.occurrence
.venv/bin/python -m alchemy.assay
for file in field.csv candidates.csv occurrence.csv choice.csv assay.csv frozen.json; do
    cmp "$base/$file" "results/alchemy-acquisition/$file"
done
