# CPU cost of running Mechanism Panel

**A candidate run fits in five minutes on this CPU.** The six-label diagnostic took 72 seconds for 4,000 updates with evaluation. For the six-order transfer task, 2,000 updates took 186 seconds and 4,000 took 374. Those times are for individual runs. The full repeated-seed studies and exact reference calculations take much longer.

[Main report](benchmark.md) · [Run instructions](../mechanism/panel/README.md#timing) · [Measurement code](../mechanism/panel/benchmark.py) · [Simulator data](../results/adaptation/timing/simulation.jsonl) · [Agent data](../results/adaptation/timing/training.jsonl)

## Cost of a complete run

Linux CPU with four CPU equivalents (five logical processors in the affinity mask), a 32 GiB cgroup memory limit and a 16 GiB research target. CPython 3.12.14, JAX 0.8.3, Flax 0.12.6. One training process at a time, no concurrent research jobs. OpenBLAS, MKL and OpenMP set to one thread. XLA can use the available CPU pool. Fresh Python process per row, GRU seed 101, batch 128, PPO with three passes per batch. Only actual environment steps counted, including failed attempts. Zero retries. Every evaluated trajectory was checked against the scalar simulator.

| Preset | Updates | Setup through saving | Full wall | Training actions | Evaluation actions | Actions/s | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| path | 4,000 | 42.4s | 43.6s | 2,985,235 | 408 | 68,498 | 526 MiB |
| path_6x15 | 4,000 | 70.8s | 71.9s | 2,277,208 | 798 | 31,664 | 544 MiB |
| transfer | 2,000 | 184.1s | 186.0s | 6,545,277 | 2,157 | 35,204 | 613 MiB |
| transfer | 4,000 | 372.8s | 374.3s | 14,328,577 | 3,965 | 38,294 | 554 MiB |

Wall time includes starting Python, imports, world generation, compilation, training, saving, evaluation, trace checks, writing results and shutdown. Training and saving time starts inside the runner before JAX import. Each update starts 128 trials. The tiny path uses its entire IID census, including 64 evaluation trials. Both larger presets redraw private rules at training time, then evaluate on 128 fixed IID draws. Simulator padding costs time but does not advance completed trials. Agent behavior affects steps per second by changing the number of real actions per padded batch. One run per condition is a feasibility check. Use the [replicated studies](panel.md) for scores.

The six-label model was byte-identical to M21 seed 101 after the same training on a different CPU affinity. M21 used a larger evaluation bank. Caches and package installation are separate. In a fresh clone, [setup](../mechanism/setup.sh) created a virtual environment and installed the packages from an offline cache in 3.0s. Network download time is unmeasured.

## Simulator with uniform legal actions

One process across all nine rows. Each row generates and packs a bank from scratch. Time the first synchronized execution separately, then report the median rate over five synchronized 1,024-step scans. The first call can reuse compilation artifacts within the process. Each lane samples a legal command on the device, advances the machine, counts boundaries, and restarts the same world when its trial ends. An explicit retry is a different operation. All steps are legal and none are padding. This excludes neural inference, optimization and resampling hidden systems.

| Preset | Retries | Batch | Generate + pack | Compile + first scan | Million actions/s | Trials finished | Explicit retries |
|---|---:|---:|---:|---:|---:|---:|---:|
| path_6x15 | 0 | 32 | 115ms | .75s | 1.68 | 20,486 | 0 |
| path_6x15 | 0 | 128 | 110ms | .94s | 2.35 | 81,989 | 0 |
| path_6x15 | 0 | 512 | 146ms | 1.00s | 2.40 | 328,778 | 0 |
| transfer | 0 | 32 | 68ms | .68s | 1.42 | 3,432 | 0 |
| transfer | 0 | 128 | 102ms | .97s | 1.68 | 13,692 | 0 |
| transfer | 0 | 512 | 188ms | 1.20s | 2.02 | 54,912 | 0 |
| transfer | 1 | 32 | 9ms | .69s | 1.41 | 2,569 | 9,080 |
| transfer | 1 | 128 | 34ms | .69s | 1.74 | 10,302 | 36,380 |
| transfer | 1 | 512 | 138ms | 1.34s | 2.00 | 41,364 | 145,746 |

Counts over all five measured scans are based on 163,840, 655,360 and 2,621,440 actions per row at the three batch sizes. The JSON lines also record order completions, wins, per-scan times and memory. Peak process RSS 315 MiB. The raw rate alone substantially overstates what can be trained per second.

## Repeat the measurement

Use Linux with uv. The measurements ran at 8235ee1 using the benchmark module introduced in 3b13e74. Use a new destination each time.

```bash
./mechanism/setup.sh
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m mechanism.panel.benchmark
python -m mechanism.panel.benchmark --fits scratch/measure
```

For a single candidate use `python -m mechanism.panel.run --config configs/panel/path_6x15.toml --split redraw --updates 4000 --out scratch/candidate`. For a compatible NVIDIA driver, in a fresh environment use `./mechanism/setup.sh cuda13`, activate it and add `--device gpu` to the runner or timing commands. GPU execution, including the RTX 5090, remains unverified. No GPU speed estimate.
