# V4 · does the eight-label task reward feedback beyond the best fixed experiment list?

This follow-up was designed after V2 on codex/mechanism-adaptation. The V2 library win leaves a material confound. Some stronger fixed lists might also win over that library. The candidate is the commit adding this plan, on top of 9265757. No public V4 seed has been scored. The four development examples at seeds 120000–120003 suggested that greedy may trail an optimal list. An adaptive suffix after at least four paid actions gained 3.35–6.25 percentage points over a fixed list on these examples. They set expectations only.

## Comparison

Use the unchanged eight-label tree with one absolute reference, the first public request, 12 paid actions and no resets. Every controller can use all observations when choosing to stop and deliver. The test list specifies sensor identity and both dial values at each measurement. Redundant actions and duplicate readings cannot improve its result. The type and position of the absolute reference remain hidden.

1. Reproduce the V2 goal-aware library and greedy reference.
2. Solve the unrestricted fixed-list problem exactly for this layout and goal using the same argument as M6. Enumerate 2,091,199 affordable subsets. Compare all shortest-tour endpoints when only two steps are left. A script earns its counted value only if the independent public decoder reproduces it. Use the first optimal script in the specified deterministic enumeration order.
3. Keep the beginning of that same optimal script up to and including the first measurement ending on or after step four, or until it runs out. The prefix uses at most six actions. Then maximize success by exact branching on readings with the actual remaining time. This is an attainable lower bound on full adaptation. It can always continue with the original list. The comparison asks how much a later adjustment to a very strong initial plan can add. It does not bound how many times a plan must change.

No changes to the task, new training, or selection using V4 outcomes. Only the evaluator sees the assignment index. The optional C++17 counting helper accelerates fixed subset evaluation. Tests check it against the NumPy solver and verify a primitive replay of the suffix calculation on a smaller case. Reconstruct the public fixed script in Python and check its score over the complete hidden support. For each layout also replay one sampled assignment in the scalar environment under greedy, fixed and adaptive continuation. Stop on discrepancies.

## Sample, decisions and uncertainty

Use all 384 layouts from fresh seeds 330000–330383. Enumerate all 3,584 hidden states per layout under the public IID prior. The sampling unit is the layout. First average paired differences over hidden assignments within each layout. Report mean and approximate 95% normal interval across layouts. Report unique shapes as in V2. Resume by completed layout with the same code. No score-based stopping, replacements or tuning. If the time budget intervenes, report the completed count and leave the comparison incomplete.

- Primary question about the environment. Does a flexible continuation add at least five percentage points over the optimal fixed list with an interval above zero? Use the same meaningful difference as in V2.
- Separate question about the reference. Does the V2 greedy strategy itself beat the optimal fixed list by five points with an interval above zero? Expect this to fail. Report its margin over the original library as a check.
- Keep V2 unchanged irrespective of V4 results. These are public validation layouts. A private final evaluation remains outside this investigation.

## Reproduction on CPU

```bash
mkdir -p scratch
g++ -std=c++17 -O3 -march=native mechanism/panel/subsets.cpp -o scratch/subsets
python -m mechanism.panel.fixed_audit --smoke --exe scratch/subsets --root scratch/v4-smoke --out scratch/pilot.csv
python -m mechanism.panel.fixed_audit --exe scratch/subsets --root scratch/v4-blocks --out scratch/v4.csv
```

This optional audit is expensive. The C++ helper uses the architecture's parallel bit extract instruction if available, with a portable fallback. No compiler is needed to play, sample, train or view the recorded scores. Use separate directories for smoke and full runs. File format follows M6. The prefix column records the number of measurements in the fixed prefix, including the final one that crosses the time threshold.
