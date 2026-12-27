# Causal diagnostics · reproduction

[Report](../reports/probes.md) · [Study plan and deviations](../RESEARCH_JOURNAL.md) · [Recorded measurements](../results/probes)

## Exact calculations and interactive explanation

From the repository root, CPython 3.12 and the standard library suffice. Use normal assertion-enabled Python. Open the generated HTML locally. It is self-contained and makes no network requests.

```bash
mkdir -p scratch/check
python3 -m unittest
python3 -m probes.exact > scratch/check/exact.json
python3 -m probes.gates > scratch/check/gates.json
python3 -m probes.visualize > scratch/check/experiments.html
for item in exact gates; do cmp "results/probes/$item.json" "scratch/check/$item.json"; done
```

The exact results include every budget evaluated, counts of correct answers, mean counts under uniform sampling without replacement, and the per-root replay of optimal policies for the priced task. Fractions use exact arithmetic. The interactive reader shows precomputed optimal traces. Edit the HTML template and rerun the generator to change the presentation.

## Upstream simulations

Linux x86-64, Bash, Git, uv, Python 3.12 and network access for setup. The [installer](setup.sh) fetches three pinned source trees into scratch/p12 and syncs three dedicated virtual environments there. It uses uv-managed Python 3.11 for OpenLock and 3.12 for the others. Reserve that directory for these environments. The package lists cover the tested numeric paths only. No paid services, model downloads, GPU or training. The old OpenLock stack may require system OpenGL libraries even in headless mode.

```bash
./probes/setup.sh
./probes/run.sh
./probes/run.sh scratch/replay --study
for item in OpenLock.csv causalverse.csv response.csv boxing-gym.csv summary.json; do
    cmp "results/probes/$item" "scratch/replay/$item"
done
PYTHONPATH="$PWD/scratch/p12/causalverse/src" scratch/p12/cv/bin/python -m pytest scratch/p12/causalverse/tests/{unit,statistical}
```

The smoke run uses indices 702–703, seeds 1998–1999 and one layout per OpenLock scenario. Results default to scratch/p12-smoke. Full runs use the development samples in the report. The runner caps numerical thread counts and records process timings separately from deterministic results. Timing varies. The pinned machine reproduced each CSV exactly. On other platforms floating point differences can affect ties.

To recalculate the bootstrap summary without installing any upstream dependencies, copy the CSVs to a fresh directory and run the analyzer there.

```bash
mkdir -p scratch/recount
cp results/probes/*.csv scratch/recount/
python3 -m probes.analyze scratch/recount
cmp results/probes/summary.json scratch/recount/summary.json
```

## Source map

- [OpenLock](lockenv.py) uses the public position interface and upstream completion check. [CausalVerse](cv.py) uses the original episode runner plus observation-only inference. [Response check](response.py) replaces a single round of environmental noise. [BoxingGym](box.py) uses numerical predictions and the direct goal evaluator.
- [Exact solver](exact.py) covers lock objectives and ordered control. [Switch solver](gates.py) represents consistent mechanisms by bit sets. [Tests](../tests/test_probes.py) cross-check the bounds, simulator and stored results.
- Source revisions, Python versions, Linux peak RSS and timings are stored next to each CSV. The external source trees stay outside version control.
