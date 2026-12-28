# Mechanism Panel · active experiments and changed goals

[Fixed vs adaptive policies](reports/baselines.md) · [Research report](reports/benchmark.md) · [When does probing help?](reports/pressure.md) · [Run an experiment](mechanism/panel/README.md) · [Public validation](reports/panel-results.md) · [Development studies](reports/panel.md)

Calibrate two dials for an order that no individual instrument can check. The instruments share hidden settings. Each action costs time. Only correct delivery pays a point.

**Research status · needs revision.** In the six-label, 15-action task a controller that chooses experiments after an initial sweep succeeds in 85.62% of cases. The best fixed list with flexible stopping and delivery succeeds in 67.81%. These are exact reference results. A small recurrent policy still struggles to collect the needed evidence.

```bash
./mechanism/setup.sh
source .venv/bin/activate
python -m mechanism.panel.demo
python -m mechanism.panel.evaluate
python -m mechanism.panel.viewer > lab.html
python -m mechanism.panel.baseline_view > selection-lab.html
```

See [measured CPU costs and GPU setup](reports/panel-cost.md) for baseline training. The [paired evaluation](mechanism/panel/README.md#run-a-paired-experiment) runs on CPU and accepts your own policy. The quick command compares simple policies, including a sweep. See the [full study](reports/panel.md#m16--a-harder-test-of-experiment-selection) for the optimal fixed list. Open `lab.html` in a browser. Try a few readings, open **Which action is worth taking next?** and vary the time left. Then try **Transfer replay** to see a recorded policy use a reading from an earlier order.

| Question | [Preset](configs/panel) | Labels | Actions per order | Orders |
|---|---|---:|---:|---:|
| How does the hardware work? | tiny.toml | 3 | 8 | 1 |
| Does the best next experiment depend on feedback? | path.toml | 3 | 9 | 1 |
| Does it revise a longer plan as evidence arrives? | path_6x15.toml | 6 | 15 | 1 |
| How strong is a single revision after a sweep? | long_path.toml | 6 | 20 | 1 |
| Can a learner use a reading from an earlier order? | [Clean path](mechanism/panel/README.md#try-the-four-label-reuse-test) | 4 | 6 | 3 |
| What survives a change of goal on a new tree? | transfer.toml | 8 | 12 | 6 |

Run `python -m mechanism.panel.demo --long` or open **Longer task** in the lab to see which reading changes the best next instrument. For random-tree experiments use [fresh private rules](mechanism/panel/README.md#controlling-memorization-of-training-layouts) to avoid the fixed-bank shortcut.

This branch contains development and public validation studies. The previous environments and their original commands follow.

# Mechanism · test-time adaptation

[Run the environment](mechanism/README.md) · [Results and limitations](reports/mechanism.md) · [Milestones](PROGRESS.md)

Discover hidden logic through ordinary SET and TRIGGER actions. RESET restores the system while keeping the same world, objective and agent memory. The only reward is one point for success.

```bash
python3 -m mechanism.demo --auto
python3 -m mechanism.viewer > replay.html
```

The simulator and replay above use the standard library. For CPU training run `./mechanism/setup.sh` and activate `.venv`. The branch contains research milestones through 3F. The earlier studies follow below.

# Relay · within-trial adaptation on a CPU

A courier gets twelve orders, two inspection tickets and a dial. Which station clocks should it pay to read? Can a failed delivery teach it how to serve a route it has never tried?

See the [study report](reports/relay.md), [locked validation plan](reports/plan.md) and [handoff](PROGRESS.md). [START_HERE.md](START_HERE.md) describes the original starter. This research branch includes the implementation.

## Follow-up studies

[Which experiments need feedback?](reports/probes.md) compares OpenLock, CausalVerse and BoxingGym, then solves three small causal tasks exactly. [Run the diagnostics and build the interactive walkthrough](probes/README.md). See the [Symbolic Alchemy study](reports/alchemy.md) for the earlier memory and transfer comparison.

## Run

From the repository root on Linux, CPython 3.12.14 as measured. Standard library only, no installation, credentials, data download or service. For isolation run `python3 -m venv --without-pip .venv` and use `.venv/bin/python` in place of `python3`. Keep one process. Do not pass -O since integrity checks use assertions.

```sh
python3 -m unittest -v
python3 -m relay.run                   # annotated five-order example in the report
python3 -m relay.exact                 # exact skip/read values as fractions
python3 -m relay.study                 # smoke, fit on even rules and evaluate 16 even instances
python3 -m relay.analyze scratch/smoke
python3 -m relay.timing --quick
```

Reproduce the registered validation (already exposed, unsuitable as a final test). Use a new output directory to avoid overwriting a run.

```sh
python3 -m relay.study --validation --out scratch/repro
python3 -m relay.analyze scratch/repro
python3 -m relay.timing --out scratch/repro/timing.json
cmp scratch/repro/summary.json results/v1/summary.json
gzip -cd scratch/repro/trials.csv.gz | cmp - <(gzip -cd results/v1/trials.csv.gz)
```

The last comparison uses Bash. Timings and checkout metadata vary. A source export without .git can run the code, but revision detection will say unavailable. The historical pilots use the code at 056fb38 (P0) and bcf0503 (P1). Run `python3 -m relay.pilot` **at those revisions** to reproduce the respective CSV files.

## Public protocol

An experimenter creates an immutable [World](relay/env.py). Its fixed clocks and full tape are private. Here is a development example. Instantiate an entirely fresh player for every trial. A real entrant receives only the arguments of act and learn, never the evaluator's World, Trial, key, index in a file, or results.

```python
from relay.env import draw
from relay.agents import Player
from relay.run import interact

w = draw(n=6, horizon=12, split='even', key='dev/example')
result = interact(w, Player('active'))
print(result.total, result.scores)
```

- Station 0 has clock 0. Stations 1…n have fixed clocks in {0,1,2,3}. The target is (destination clock − source clock + posted shift) modulo 4. A world is one clock vector. Orders are exogenous, sampled afresh per trial. All agents on a paired instance get the same tape regardless of their choices. Use even sums for development, odd for withheld combinations. The reference posterior assumes independent uniform clocks without a parity hint.
- For each order sample source uniformly on the ring 0…n. Half the time choose a random adjacent destination, otherwise any other station uniformly. Shift is zero half the time and otherwise uniform over 0…3. Independently sample fee uniformly from 1,4,5 and bounty 4,8,16 with probabilities 1/2,1/4,1/4. The hidden gear is +1 with probability 3/4 and −1 otherwise. No inspection or delivery changes future orders.
- The [Observation](relay/env.py) tuple contains n, horizon, zero-based episode, source, destination, shift, fee, phase, reading (−1 until inspected), dial, gear (0 until revealed), tickets and bounty. `actions(obs)` returns a public range. Illegal actions raise ValueError before transition. Every phase takes exactly one integer action.

| Phase | Actions | Transition and reward |
|---|---|---|
| 0 | 0 skip, 1 read source, 2 read destination | A read costs one ticket and the posted fee. It returns the exact clock through both remaining observations. Only skip is legal at zero tickets. |
| 1 | 0 flip, 1 turn | Start dial at 0. Flip negates it mod 4 and earns 1 now. Turn adds 1 and earns 0. Reveal gear. |
| 2 | 0 flip, 1 turn | Flip negates the dial, turn adds gear, mod 4. Receive the bounty on a hit, zero otherwise. The correct answer is never displayed. |

All other rewards are zero. `Trial.step` returns the next observation, reward and episode/trial end flags. After phase 2 immediately start the next episode with fresh order, dial 0 and no reading. Keep clocks, remaining tickets and player state. After the last order both flags are true and the observation is None. A new Trial restores two tickets and a new player must restore starting parameters, optimizer, RNG and memory. `interact` calls learn on the previous observation, action and reward, so phase and index identify both end flags. The game has no extra timeouts or terminal bonuses. Primary score is mean total undiscounted net points per trial across worlds. Each standard trial uses 36 transitions and scores between −10 and 204. Keep conditions separate.

## Files and reproducibility

- [Agents](relay/agents.py) includes an exact filter for small n. It enumerates 4ⁿ assignments via bit masks and is limited to n ≤ 8. The simulator needs no enumeration. [Controls](relay/controls.py) has the frozen empirical baseline, forced actions and composition test. The oracle and greedy controls receive clocks explicitly.
- [Study runner](relay/study.py) writes compressed per-instance CSV and metadata. One row per (n, split, j, rep). Keep clocks and action strings as strings, including leading zeroes. Unadorned agent names are total returns. `fit0…2` are individual frozen fits. `*_count` counts inspections. `*_curve` encodes space-separated net points by order. `scans` and `moves` are active action digits, in chronological order. Matched controls have separate scan strings. `link` and `control` contain fractional prediction credit. `*_loss` and `*_hits` are Brier score and prefix successes. `readH/skipH` are forced returns, `buyH` the active decision. Other indicators are defined in collect. Use `instance((0, *map(int, row['clocks'])), key)` with the [registered key](reports/plan.md) to reconstruct a tape.
- [Analysis](relay/analyze.py) audits support, tape overlap and raw row counts. [Timing](relay/timing.py) uses Linux resource counters. All external literature is background only. No upstream source, artwork or model files are required.
- The public interface is a scientific convention, not a security sandbox. For a future blind test keep evaluator seeds and tapes private, isolate submitted code, freeze a reviewed revision and generate new data independently.

## Ticket intervention and figure

[Follow-up plan](reports/followup.md) and [implementation](relay/ticket.py). Each row in ticket.csv.gz is a paired initial decision for one rule/tape and case. The three returns are forced read, skip and skip with a reserved ticket (burn). Immediate is the read-minus-skip first-order difference.

```sh
python3 -m relay.ticket --out scratch/ticket
cmp scratch/ticket/ticket.csv.gz results/ticket/ticket.csv.gz
python3 tools/plot.py
```

The plotting script regenerates the SVG from the tracked summary files with standard-library Python. See [the report](reports/relay.md) for all comparisons and limitations.

## Symbolic Alchemy comparison

The [separate CPU study](reports/alchemy.md) evaluates the official DeepMind simulator, including memory ablations, paired experiments and a privileged finite-inventory planner. Use its [isolated setup](alchemy/README.md). Relay itself still needs only the Python standard library.
