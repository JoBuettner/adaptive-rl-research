#!/usr/bin/env bash
# Use the two pinned environments from the prior Alchemy studies.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
mkdir -p scratch/series
./alchemy/python.sh -m alchemy.tables
.venv/bin/python -m unittest alchemy.series.test_series
./alchemy/python.sh -m alchemy.series.native
.venv/bin/python -m alchemy.series.example
.venv/bin/python -m alchemy.series.timing
case "${1:-smoke}" in
  smoke) exit 0 ;;
  study) ;;
  *) echo 'choose smoke or study'; exit 2 ;;
esac
.venv/bin/python -m alchemy.series.study
.venv/bin/python -m alchemy.series.pressure
.venv/bin/python -m alchemy.series.transfer
.venv/bin/python -m alchemy.series.last_test
for f in values.csv pressure.csv transfer.csv shift.csv last_test.csv example.json; do
  cmp "scratch/series/$f" "results/alchemy-series/$f"
done
