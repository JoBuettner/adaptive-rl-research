# Relay v1 validation plan · 2026-12-27 UTC

Candidate dbefdf9caffd7df1989e34b358cb5a52a3ed641c. No fresh validation scores inspected. P0–P2 used even development keys. Evaluate this code once, without tuning. This is validation, **never** the final test.

## Population and budget

- Primary condition six stations plus depot, twelve three-action orders, two inspection tickets. Four plus depot changes only size and is a smaller diagnostic. Mean undiscounted net trial points including all fees. No pooling across sizes, parity, horizons or price conditions.
- Each size separately, census all labeled assignments with even sum (familiar rules, fresh instances) and odd sum (withheld combination). Lexicographic index j, zero based, depot excluded. Respectively 128 and 2048 per split at four and six. Independent tapes per rule, eight repetitions at four and two at six. Keys `relay-v1/{n}/{split}/{j}/{rep}`. Match tapes across policies, separate streams for price/route/gear, stake and randomized actions. No key, split or future shown. Fit the public histogram three times on all even assignments, one independent tape per rule per fit using `fit/{n}/{seed}/{j}`, seeds 0–2. Freeze before both evaluations.
- No early stopping, subsampling, exclusion or seed replacement. Stop for integrity failures. Any change based on these results makes them development data for that change. No final evaluation sample.
- Average fits for the histogram and tapes within each labeled rule before comparisons. Paired mean ±1.96 sample SD of rule differences divided by sqrt(rule count). These descriptive world intervals include between-rule spread even though support is exhaustively covered. Also give sensitivity to grouping reflected encodings and tape-only Monte Carlo uncertainty from within-rule variances. Report variability of histogram means across fits separately. No multiple-testing or optimality claims.

## Predictions and practical checks

For each primary split expect the following mean differences in points, with the paired world interval above zero. Practical thresholds apply to means. A primary failure merits revision or an explicit limitation before freezing.

1. Active minus reset at least 8. Also compare never against never_reset and against a cache of unordered edges (pair), to remove changing inspection opportunities. Require never minus pair at least 2.
2. On the untried edge 1→2, a 1→0 then 0→2 prefix should improve top-1 accuracy by at least 0.03 over 1→3 then 0→2. Both execute FF twice without inspection, score **all** assignments with fractional tie credit. Also report Brier and two-hit cases. These are exact census contrasts, no tape uncertainty.
3. Active minus never at least 4. At fee 4 throughout, spend exactly one ticket in each six-order window. Timing by expected gain (timed) should beat taking the first opportunity (fixed) by at least 2. Compare also to waiting for the first 16 (premium). The latter is a stronger challenge, with unknown sign. All three choose the same best endpoint given their current beliefs.
4. Oracle minus greedy at least 10 with identical rule access. Oracle minus active at least 10. Probe shortcut risk with public coupon, replay, blind, frozen histogram, simple, rush, cheap, tariff, express and script. Expect active to beat all by positive means, by at least one point over the best acquisition script. Check whether myopic (no reuse bonus) or hits (no negative feedback) matches it. These are stress tests, not a search over policies.
5. The exact fee-5, bounty-8 diagnostic at the depot should reverse between one and two identical-route orders. In generated trials estimate frequency of comparable first orders and later repeats. Separately impose 0→1 with shift 0 and the same fee and bounty first, retaining ordinary gear and successors. Compare forcing read vs skip followed by active at horizons 1 and 12. Expect a switch in the active choice. Long-run net benefit here is uncertain due to ticket scarcity. Report both outcomes even if the heuristic fails.

Report per-episode curves, frequencies, worst and best active tapes (first in file on ties). Measure raw and full single-worker throughput across batch sizes 1/32/128 and wall time of the study. Run tests and reproduce smoke from an exported clean tree before recommending review.
