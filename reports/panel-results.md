# Mechanism Panel · public validation

[Plan recorded before evaluation](panel-validation.md) · [Environment and development evidence](panel.md) · [Reproduction](../mechanism/panel/README.md#locked-validation)

The candidate for V2 and V3 was 7d1e04285a12a4c5f5f0f9fe6099312a78d5819e. No policy received future goals, identifiers or hidden factors. All scores include the cost of exploration. Each order pays one point only on success. A world has either one or six orders in V2. Simulated hardware resets between orders. No player retries in these conditions.

## V2 · 1,024 new eight-label layouts, 12 actions per order

**The first-order comparisons passed.** The active controller picks an experiment using the expected gain in immediate delivery accuracy per action, breaking ties by how evenly the possible readings split the remaining explanations. The library chooses the best of up to 24 fixed experiment lists for the public goal and layout under the public prior. It can stop early, decode feedback and choose a new list for the next order. The library is a lower bound on what fixed tests can achieve. Both methods have exact inference and pay for physical actions.

| Planned comparison | Measured gain | Paired 95% interval | Target | Result |
|---|---:|---:|---:|---|
| First order over library | 7.76 percentage points | 7.51 to 8.01 | 5 | Pass |
| First order over free local truth tables | 8.23 percentage points | 7.07 to 9.38 | 5 | Pass |
| Six orders over forgetting between orders | 2.03 points | 1.93 to 2.13 | 1 | Pass |
| Six orders over delivery feedback alone | 3.18 points | 3.09 to 3.27 | 1 | Pass |
| Six orders over library | 0.29 points | 0.24 to 0.34 | 0.5 | **Miss** |

The active controller beats the library on 958 layouts and loses on 66, averaged over all 3,584 hidden states for each. Across all assignments, 21.41% are solved only by the active controller and 13.65% only by the library. The advantage remains positive on even and odd calibration parity (+7.96 and +7.56 points). The free local observer sees the complete truth table of every instrument touching either goal label. Beating this observer requires information from farther away on at least some tasks. This is a property of the task and analytical reference. No learned policy was tested here.

### When do the conclusions change?

These first-order success rates are percentages. Each layout is integrated over its entire hidden support. Shape counts ignore label names and sensor indexing and allow a global swap of the dials.

| Labels | Actions | Layouts | Distinct shapes | Active | Library | Skip known readings | Free local | Active minus library, points |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 5 | 1,024 | 984 | 37.20 | 39.47 | 28.09 | 50.56 | −2.27 |
| 8 | 12 | 1,024 | 984 | 58.78 | 51.02 | 49.26 | 50.56 | +7.76 |
| 8 | 20 | 1,024 | 984 | 75.28 | 68.30 | 77.57 | 50.56 | +6.98 |
| 10 | 12 | 512 | 512 | 53.38 | 48.98 | 47.81 | 47.05 | +4.39 |
| 10 | 16 | 512 | 512 | 61.79 | 54.73 | 54.93 | 47.05 | +7.05 |
| 10 | 20 | 512 | 512 | 68.77 | 59.97 | 67.00 | 47.05 | +8.80 |
| 12 | 12 | 384 | 384 | 49.46 | 48.39 | 41.49 | 41.23 | +1.07 |
| 12 | 20 | 384 | 384 | 63.82 | 56.55 | 58.77 | 41.23 | +7.26 |

Giving each distinct shape equal weight changes the primary library gap to +7.77 points. At five actions the fixed library wins. At 20 actions on eight labels, a sweep that skips readings with predictable outcomes wins by 2.29 points (2.18 to 2.40) over active selection. Skipping is itself a simple form of feedback. The value of selecting experiments depends on the deadline and comparator.

### What changes with six orders?

Use one sampled hidden system per eight-label layout and six distinct requests, each with 12 actions. The table shows mean total out of six, success by order, and mean instrument readings per trial. The first column of per-order scores differs slightly from the full census above due to sampling.

| Strategy | Total | 1 | 2 | 3 | 4 | 5 | 6 | Readings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Active, retained | 5.578 | .596 | .984 | .998 | 1 | 1 | 1 | 12.37 |
| Active, fresh | 3.544 | .596 | .599 | .575 | .607 | .569 | .598 | 42.75 |
| Active, local acquisition | 5.105 | .425 | .780 | .933 | .979 | .994 | .995 | 13.31 |
| Fixed sweep | 5.288 | .491 | .854 | .957 | .991 | .998 | .996 | 15.56 |
| Skip known readings | 5.411 | .491 | .925 | .997 | .999 | .999 | 1 | 13.12 |
| Goal-aware library | 5.287 | .517 | .854 | .942 | .985 | .993 | .996 | 18.43 |
| Delivery feedback alone | 2.397 | .262 | .294 | .362 | .407 | .517 | .556 | 0 |
| Random legal | .979 | .162 | .161 | .163 | .155 | .157 | .181 | 27.75 |
| Privileged witness | 6 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |

Retaining evidence matters greatly. By the third order even the simple skip strategy reaches 99.7% success. With no probes at all, the controller can still learn from the delivery outcome. The six-order total is a useful measure of reuse and a weak stand-alone measure of active experiment selection. At 20 actions the active minus skip gap over six orders is −0.026 (−0.060 to 0.007).

### Measurement and checks

One independent layout per sampling unit. For a first order, average paired wins within layout before computing differences. For a sequence, difference the two total rewards in each sampled world. Approximate intervals are the paired mean ± 1.96 standard errors. Secondary comparisons are descriptive. No aggregation over sizes, budgets or parity partitions. Layouts are reused across deadlines. [Train-bank overlap](panel.md#what-is-fresh-about-a-new-seed) concerns prior development studies. V2 itself used no learned parameters.

All 336 blocks finished. Across 5,376 layout and deadline pairs, 108,527,616 assignments were scored per first-order method, with 3,584, 18,432 or 90,112 assignments per layout respectively. Each sampled assignment was checked in the scalar environment. The 3,072 sampled sequences across three deadlines used 847,303 physical actions in total over nine methods. One CPU process, concurrent training, 117m22s, peak RSS 45 MiB. No private test sample.

[Paired comparisons including parity](../results/adaptation/validation/effects.csv) · [Graph counts](../results/adaptation/validation/graphs.csv) · [Sampled sequences](../results/adaptation/validation/sequences.csv) · [Timing](../results/adaptation/validation/runtime.csv) · [Evaluator](../mechanism/panel/validation.py)

## V3 · which earlier evidence changes behavior?

**The clean-path finding replicated.** Train the same GRU with 16 fresh seeds, 301–316, for each of the two small paths. Freeze it and run every three-order sequence where the first and second orders share exactly one label. Keep the second order identical. During the first order only, flip the calibration of the newly needed label or of the unused label. Neither is tested by the first delivery. These interventions can change the agent's experience only through instrument readings and their consequences. The primary measure is second-order success after the irrelevant flip minus success after the newly needed flip.

| Four-label family | Unchanged | Shared flip | Newly needed flip | Irrelevant flip | Erased | Primary effect and 95% interval |
|---|---:|---:|---:|---:|---:|---|
| Clean | 78.42% | 27.25% | 51.17% | 70.41% | 57.32% | +19.24 points [14.64, 23.84] |
| One absolute reference | 41.60% | 15.76% | 38.57% | 38.36% | 25.00% | −0.21 points [−2.62, 2.19] |

The clean effect clears the five-point target and was positive in 15 of 16 fits. It was +24.1 points in development. On the harder path the corresponding development estimate was +0.9 points. Here, carrying history still helps, but there is little evidence for selective use of the newly needed calibration. Both families respond strongly to the shared label, which can be learned from the first delivery itself.

When the previous action, final reading and reward matched between the two flips, the clean effect was +15.02 points across 646 episode pairs and the harder effect was −0.21 points across 6,144. These subsets depend on the agents' behavior. On ordinary histories, the best possible decoder of the earlier readings, actions, rewards and order identities could predict the new bit with 73.54% and 58.46% accuracy, respectively. Using only the last transition and second order gives 59.08% and 50.00%.

This checks **use** of earlier evidence. It leaves open whether collecting that evidence was deliberate. The flips deliberately violate the usual stationarity of the system, so these are diagnostic scores. The paired t intervals describe variation over training seeds. All 64 clean or 384 harder eligible starting trials are evaluated per fit. This replicates training on finite, exposed support. It does not test new wiring.

[Per-fit history contrasts and outcome masks](../results/adaptation/replication/history.csv) · [Runs](../results/adaptation/replication/runs.csv) · [Illustrated example from development](panel.md#a-matched-pair-from-a-trained-gru). One CPU training process, 38m19s, 177,983,172 training actions, no resets, peak RSS 709 MiB, other CPU studies concurrent.

## V4 · a stronger fixed control changes the interpretation

The [independent follow-up](fixed-validation.md) used 384 new eight-label layouts with the same 12-action deadline. Each result integrates all 3,584 hidden states. **Greedy probing loses to a well-chosen fixed list.** An adaptive continuation does beat every fixed list on average within each layout. Its mean advantage narrowly misses the planned five-point target.

| Policy | Mean success | Difference from exact fixed, percentage points | Paired 95% interval |
|---|---:|---:|---:|
| V2 goal-aware library | 50.98% | −9.13 | −9.27 to −8.99 |
| V2 greedy | 58.53% | −1.58 | −1.98 to −1.17 |
| Optimal fixed list | 60.11% | 0 | Reference |
| Same start, then adaptive | 64.74% | +4.63 | +4.50 to +4.75 |

Greedy beats the library by 7.55 points (7.10 to 8.01), close to V2. Against the optimal list it wins on 144 layouts, ties on one and loses on 239. The adaptive continuation executes the start of the chosen fixed list until a measurement reaches or crosses step four. This was four readings on every layout. It then chooses optimally from the evidence within the remaining time. It can always follow the original list. Its gain ranges from 3.01 to 7.70 points by layout. It wins on 15.36% of assignments where the fixed list loses, while the reverse occurs on 10.73% of assignments. These are fractions of **all** assignments. The bound applies to fixed physical tests with adaptive stopping and delivery. A single feedback-dependent revision may explain some of the benefit.

Both five-point comparisons miss. There are 380 distinct first-order shapes. Giving each equal weight yields +4.63 points for the continuation and −1.59 points for greedy. Twenty-three of the 384 layouts have a first-order shape in V2. No parameters were learned. The sampling unit and paired intervals follow V2.

The optional native evaluator used the M6 subset argument on 2,091,199 affordable subsets per layout, 803,020,416 total. The Python decoder reproduced every winning fixed script's count, and scalar replay matched the predictions for a sampled assignment per layout and strategy. The native solver also agreed with the independent NumPy implementation for all 64 six-label orientation and gate-count cases from M6 and M16 at twelve actions. Run time 59m24s, one worker with a sequential helper, peak reported RSS 255.5 MiB per process, concurrent training. Candidate 63f674d44fe6f716c5709497f83e762e452b3ffa.

[All counts, scripts and times](../results/adaptation/validation/fixed.csv) · [Native helper](../mechanism/panel/subsets.cpp) · [Public replay](../mechanism/panel/fixed_audit.py). Recompute paired effects using `python -m mechanism.panel.results results/adaptation/validation/fixed.csv`.
