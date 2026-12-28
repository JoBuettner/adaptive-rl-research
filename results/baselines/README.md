# Reproduce phases 1–3

[Research conclusions](../../reports/baselines.md) · [Hardware and actions](../../mechanism/panel/README.md#rules)

Use Bash in the repository root after `./mechanism/setup.sh` and `source .venv/bin/activate`. The two commands below read the stored evidence. No retraining or network access is needed.

```bash
python -m mechanism.panel.baseline_results
python -m mechanism.panel.baseline_view > selection-lab.html
```

The contrast columns are budget, comparison, first and second success percentages, difference, training-seed half-width and assignment half-width in percentage points. A dash means no seed sampling. Read the report for uncertainty assumptions.

## Rebuild the studies

Use a fresh output directory. The sweep reuses the tracked prior certificates in [structure](../adaptation/structure) and [frontier](../adaptation/frontier). It recomputes missing fixed-list optima, unrestricted small and short cases, and checks every fixed and greedy count. The native solver generates demonstrations offline. It needs a C++17 compiler with 128-bit integer support, such as g++ on x86-64 Linux. The reward-only joint and ideal-answer fits do not use demonstrations.

```bash
root=scratch/paired-study
mkdir -p "$root"
python -m mechanism.panel.opportunity --out "$root"
g++ -std=c++17 -O3 -march=native mechanism/panel/teacher.cpp -o "$root/teacher"
python -m mechanism.panel.lessons --solver "$root/teacher" --out "$root/demos.npz"
python -m mechanism.panel.transcripts --demos "$root/demos.npz" \
    --out "$root/transcripts.csv" --sensitivity "$root/exposure.csv"
python -m mechanism.panel.fit_matched --out "$root/fits" --demos "$root/demos.npz"
python -m mechanism.panel.score_matched --fits "$root/fits" --out "$root/scored" \
    --demos "$root/demos.npz"
python -m mechanism.panel.baseline_results --root "$root/scored" --out "$root"
```

For the recorded sweep we first cached the smaller two-reference lists with `python -m mechanism.panel.bounds --sizes 3 4 5 --anchors 2 --out scratch/b2` and passed `--bank scratch/b2` to opportunity. The same computation is inline by default. Timings in timing.csv exclude this optional precalculation. Cold compilation, load and processor contention change runtime.

With the supplemental fitted models, unzip the archive into an empty folder. It contains fits/, demos.npz and scored/. To use the last command directly with that folder as `$root`, copy transcripts.csv into it first. To rescore policies, run score_matched with a fresh `--out` instead. For individual checks pass the same `--arms` and `--seeds` to fit_matched and score_matched. The full contrast script expects all 28 runs.

## What the learner sees

One public order AF, no retries. The two 64-by-64 tanh MLPs separately choose a query and decide whether to stop and which answer to give. The query network sees the five edge directions, initial and remaining time, current dials and 20 indicators of completed tests. The adaptive version also sees the corresponding outcomes. The fixed version receives zeros in those channels. The stopping and answer network sees outcomes in both conditions. This explicit working memory is constructed from public readings on each trial. Parameters, sample count, optimizer and initial random streams match within pairs.

A query `4 * sensor + position` or answer `20 + position` moves the dials by the shortest route, X first, and reads or delivers. Position is `2 * X + Y`. All physical costs apply. No repeat queries, and a query must leave at least two actions. A result with only one action left could never change which setting is delivered. The policy cannot see the simulation table. Ideal interpretation enumerates the public generator, conditions on measured bits and chooses the most probable affordable target, breaking ties by lower position.

| Arm | Experiments and stopping | Interpretation | Training signal |
|---|---|---|---|
| fixed / adaptive | Learned | Learned | Terminal reward |
| fixed_ideal / adaptive_ideal | Learned | Exact public posterior | Terminal reward |
| decoder | Certified fixed teacher, including stopping | Learned | Terminal reward for the answer |
| fixed_clone / adaptive_clone | Learned | Learned | Supervised teacher decisions, including unsuccessful trials |

Each update samples 128 independent triples of orientation, training assignment and budget uniformly with replacement. All arms use 2,000 updates. PPO uses complete-trial returns, a learned value baseline, two optimization epochs, ratio clipping at 0.2 and entropy coefficient 0.01. The answer-only arm is a one-decision contextual bandit. Imitation uses one cross-entropy update on demonstrated states per batch. Adam learning rate is 0.003 with gradient norm clipping at 0.5. Evaluation is greedy. The two imitation teachers coincide at the two control deadlines. The adaptive teacher at 15 reads all instruments at 00 and optimally continues. It knows the public prior. The decoder and imitation conditions supply information unavailable to joint PPO.

## Data layout

- **layouts.csv** gives counts for one path orientation, reference count and budget. The orientation string must retain leading zeros. Each 1 reverses the corresponding edge. The script column lists physical queries. Blank post-sweep entries mean no corresponding reference was used. **curves.csv** averages the scores over layouts. The lower bound takes the strongest available strategy per public layout, including the fixed policy itself. The upper bound is one outside the unrestricted computation. The exact flag also covers a lower bound of one.
- **fits.csv** gives CPU timings and peak process RSS in KiB. **training.csv** stores per-block counts, summed physical steps, loss and seconds. Blocks contain 250 updates. Imitation wins and steps describe sampled teacher trajectories, not the learner. Training with an ideal interpreter counts its actual delivery cost. There are no physical resets. A shorter trajectory ends in masked padding.
- **scores.csv** is per fit and budget. Columns with full_ use all 81,920 systems. Unprefixed scores use the 16,384 withheld systems. ideal replaces the answer at the same stop with the public posterior decision. donor_ replaces only outcomes given to the experiment head with results for the same queries from an independent prior draw on the same layout. Donor indices use NumPy default_rng(20261228) in layout-major order. branching is the fraction of trials outside the best covering list for each layout, allowing early stopping. middle is the fraction reading CD.
- **paired.npz** stores held-out success masks named `arm-seed-budget-metric`. Unpack each array with `np.unpackbits(array, axis=1, bitorder="little")` for 32 × 512 binary scores. **effects.csv** stores paired means, half-widths, ranges of mean layout differences, fractions improved and harmed. Rescored means use the ideal answer for both. The disjoint assignment partition is the first 512 entries of NumPy default_rng(6012026).permutation(2560), sorted. A row is indexed by 64 times the operation-vector index in prior.assignments plus the six binary settings packed with A least significant. Orientations are sorted as binary strings. All combinations are development data.
- **transcripts.csv** records masks for the two teacher policies, their history dictionaries, posterior rescoring and known complete histories. Hexadecimal masks are least significant bit first within each orientation. **exposure.csv** varies the number of unique training assignments, using nested permutations of the training portion at 15 actions. A missing history always triggers immediate delivery at the current position. Only the diagnostic rescoring supplies ideal answers.
- The optional **scored/** files keep every trial's action sequence, win, ideal win, reads and steps. The first two axes are orientation and assignment. Entries prefixed donor_ use the 512 withheld indices only. Sequences end in a delivery and use −1 for padding. **demos.npz** indexes fixed then adaptive, 5/15/24, layout, assignment and action. The packed trial mirror is checked against the scalar environment in [tests](../../tests/mechanism/test_panel_matched.py).
