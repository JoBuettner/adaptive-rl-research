# Variable-inventory Symbolic Alchemy

Start with the [playable example](../../reports/alchemy-series.html), [report](../../reports/alchemy-series.md) and [design log](../../alchemy/series/plan.md). All results are development data. The example runs offline. Click **Use on Y** and then **Compare first results**. This swaps between two selected chemistries on the same schedule. **New world** samples from 16 schedules per length and 288 chemistries. Replay and hints are teaching features. The evaluator gives neither to policies.

## Run locally

From the repository or extracted archive root, use Bash on Linux with Git and uv. The download includes the generated transition table and six fitted parameter files under scratch. With Python 3.12 and NumPy installed, the download can run the code below and `python -m unittest alchemy.series.test_series` without fetching dependencies. For a source checkout, generate the table first with the smoke command.

```bash
./alchemy/setup.sh
./mechanism/setup.sh cpu
./alchemy/series/run.sh smoke
# Full replay includes the smoke steps
./alchemy/series/run.sh study
.venv/bin/python -m alchemy.series.viewer > scratch/series/viewer.html
cmp scratch/series/viewer.html reports/alchemy-series.html
```

Setup fetches [dm_alchemy](https://github.com/google-deepmind/dm_alchemy/tree/68a26254b5c0f15e84fa0c15d66bf0c626ede8e0) at a pinned revision (Apache 2.0) in an isolated Python 3.11 environment and installs CPU JAX in a separate Python 3.12 environment. The study generates scratch files, retrains the networks and compares all five CSVs and the example byte for byte. Timings and peak memory vary. Accelerator or BLAS differences can affect learned weights and close decisions. No upstream source is bundled.

```python
from alchemy.series.core import make

episode = make(123, k=5, variant="mixed", prior="chain")
history = []
for t, row in enumerate(episode.plan):
    slot = 0  # example policy always uses the first stone
    observation, reward, done = episode.step(slot)
    history.append((slot, observation, reward))
    print(row, history[-1])
assert done
```

Only pass the announced plan, turn and public history to a policy. Withhold the environment object, world, seed and table row. A plan contains k tests and three upgrades. Each row gives the vial code, ordered targets and upgrade flag. Vials 0–5 are A1 through C2 in pairs. A target 0–2 is the only high attribute X/Y/Z in a test and the only low attribute in an upgrade. Actions are **indices in the current target list** or −1 for banking. A step returns a visible reaction (0 unchanged, 1/2 X down/up, 3/4 Y down/up, 5/6 Z down/up), total trial deposits and completion. Start a fresh world with a fresh seed. Use `Episode(schedule(schedule_seed, k), world, prior)` for matched comparisons.

Variants are `pairs` (two stones), `wide` (three), and `mixed` (either). The pressure study uses its own nested schedules. The uniform priors use 48 mappings crossed with 6 graphs for `chain`, 19 for `other`, 1 for `open`, 25 for `top` and 109 for `all`. The open graph is included in other. All use identity stone coordinates. Evaluation of the full 109-graph prior was limited to simulator checks. Exact planning grows rapidly with length.

## Evidence

- `values.csv` has 64 rows per main condition. Scores are integer sums of gains above automatic deposits. Divide by n and add base (9). The hex orbit ignores slot order, axis names, pair labels and within-pair swaps. `summary.json` reports points, paired gains, counts of strict wins and distinct orbits. Paired arrays are [mean, 1.96 standard errors across schedules]. A sacrifice marks at least one reachable branch requiring an immediate concession under the selected optimal policy. At five tests this occurs on 46 of 64 schedules.
- `fixed` optimizes the list before seeing evidence. `revision` can replace the remainder once with adaptive timing. `adaptive` replans freely. `passive` skips all tests. `oracle` knows the chemistry. `greedy` prioritizes immediate reward then splitting the remaining worlds evenly. `split` reverses those priorities. `myopic` breaks immediate ties optimally for the entire horizon subject to the same constraint. All share optimal upgrades. `late` measures what the total-optimal adaptive policy earned during upgrades. `late_fixed` and `late_revision` explicitly optimize upgrades.
- `pressure.csv` and JSON use points directly. The fixed, revise and best columns optimize upgrades alone. Total and committed optimize all deposits. At 18 a coverage argument suffices for upgrades. Flipping the final vials at five changes all optimal last choices on 4.25% of the original policy’s probability mass. Ignoring the change until upgrades costs 0.193 ± 0.086 total points.
- `transfer` and `shift` CSV/JSON files use points on the same 64 schedules. Each network uses two 64-unit tanh layers, Adam and 1,000 batches of 256 expert decisions, sampled by reach among 18,124 branches. The lookup counts expert votes on the 33,076 candidate keys. Unseen candidates score zero and ties favor the first slot. Coverage requires every candidate key to be known at that decision. The short networks share lookup inputs. Blank masks history for the full selector only. All retain ideal interpretation. The shift planner knows the changed prior. The separate main other5 control uses different schedules.
- `last_test.csv` records world counts per schedule and `last_test.json` gives conditional accuracy. Switch requires optimality for both versions when the sets are disjoint. Sacrifice requires optimality for the original version when every optimal last test sacrifices immediate value. This second event covered 980 cases across 13 schedules. The three seeds scored 46.5–66.3% versus 46.7% random. Histories repeat across worlds.
- `example.json` gives exact branch values for the first illustrative reversal. `timing.json` measures a single worker, 5,000 resets and 40,000 random target selections. About 70,000 decisions/s excludes table generation, planning and training.
