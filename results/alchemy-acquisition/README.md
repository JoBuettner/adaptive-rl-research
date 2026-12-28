# Reproduce the Alchemy acquisition study

[Research report](../../reports/alchemy-acquisition.md) · [Study record](../../alchemy/acquisition-plan.md) · [Playable example](../../reports/alchemy-choice.html)

From this folder's repository root on x86-64 Linux, use Bash, g++, Git, uv and HTTPS access for the initial setup. Use the two separate environments from the preceding study. The official simulator is fetched separately at 68a26254b5c0f15e84fa0c15d66bf0c626ede8e0 under Apache-2.0. No third-party model is used. The base repository revision is c87b82f with the local files in this archive. Keep assertions on. Setup and runs replace generated files in .venv, scratch/chem and scratch/acquire.

```bash
./alchemy/setup.sh
./mechanism/setup.sh cpu
./alchemy/acquisition.sh smoke
./alchemy/acquisition.sh train
```

The smoke includes the exhaustive fixture, 13 tests and a 15-update fit. The train command runs the complete audit after three sequential fits. The original measurements used concurrent CPU cores 1–3 via taskset, one process per core. An equivalent parallel run after smoke is

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
for i in 1 2 3; do
    taskset -c "$i" .venv/bin/python -m alchemy.episodic "$((60+i))" 1500 &
done
wait
./alchemy/acquisition.sh replay
```

The download contains trained weights under scratch/acquire. To use them directly run the two setup commands then `./alchemy/acquisition.sh replay`. It regenerates the data and compares the five principal CSVs and frozen.json. Small differences in hardware or libraries can change stochastic trajectories. The optional assay restriction was added after training. The recorded training-source hash precedes that addition. The branch is inactive by default. Seed 61 reproduced the exact training history and weights after the change.

## Using the controlled distribution

Run through `./alchemy/python.sh` with `from alchemy.choice import make`. Call `env = make(seed, condition)` with useful, redundant or short. Supply the announced condition separately to a policy or use separate runs. Use env.reset() for the first observation and env.step(action) for each of 20 steps per trial. Call make again with a fresh seed for a new world. A repeat reset replays the same draw. Follow the [standard slot API](../../alchemy/README.md). Only pass symbolic_obs, counters and the policy's own history. Keep seeds and environment internals private. The shipped reference uses legal deposits and waits. The interactive page automates the cue and banking, and randomizes the world on request.

## Evidence

- field.csv holds 2,048 draws per fit. First and later rewards, colors learned and opening differences use the same world draw and matched action randomness. A known pair means a nonzero outcome on either color. The forced columns are the donor-opening condition. Held means the mapping and graph combination is excluded by construction. Other combinations are eligible for training, with no promise of prior exposure. rule lists potion map, stone map, graph and rotation indices. first_good and first_used count positive directions among the first vial choices in trials 2–10. field.json includes the means by fit, split and constraint count.
- assay.csv contains four scored schedules per fit and draw. The tape lists four zero-based colors. The fixed stone sequence is 0,1,2,0. First and later use normal play after four uses. Cut forces stop as the fifth decision, giving zero in trial 1, and measures subsequent total reward. Known counts newly revealed directions by pair. Cover shuffles available vials, uses the first from each pair, then fills from the unused vials. It is a fixed comparator without an optimality guarantee.
- choice.csv contains one row per condition, hidden world, cue orientation, two slot orders and policy. Missing identifies the axis missing from the test stone. X and Y name fixed targets. Curve lists actual payouts. Trace records trial, slot and displayed values before and after each use. The supplied reference receives the upgrade axis. frozen.json contains first-action probabilities computed by the three saved models from clamped public histories. The demo intervention adds one correct positive upgrade observation.
- occurrence.csv counts candidate axis pairs per trial within world. occurrence.json gives counts and draws with at least one match. candidates.csv describes all trial-start matches. Alive means swapping the two axes in the potion mapping preserves every observed transition so far. Information measures the value in the next inventory alone. safe2 and experiment2 are doubled expected points without and with distinguishing these two mappings, with −1 for an unavailable experiment. oracleA and oracleB are the two fully informed scores. The calculation is (oracleA + oracleB − max(safe2, experiment2)) / 2. See [the solver](../../alchemy/pair.cpp).
- history*.csv and train*.json capture sampled training reward, decisions, wall time including compilation and RSS. All intervals in the reports and JSON summaries use 1.96 standard errors of paired differences after averaging the same draw across fits. The second array element is the half-width. No private test sample or training seed population inference.
