# Development screen

Recorded before running the comparisons on 2026-12-28. Independent reimplementations of mathematical models, no upstream code or trained agents. No tuning on final test data.

* Treat ten percentage points of attainable improvement over strong fixed experimental design as a proposed practical target for the main difficulty, not a published standard. Estimate upper limits from the success of cheap policies. Full score is one.
* Under Huang et al.'s default synthetic targeted active learning configuration, a design fixed before seeing outcomes might be enough. Measure one nearest available query per option and predict the highest of those four readings. Ignore initial context values. Record both current context only (nearest per option) and queried decisions. Extra queries can always be ignored. Use 20,000 independent worlds, seed 4196. Compare a reduced pool of 24 as a sensitivity check on separate draws. Use Wilson intervals for absolute accuracy. Evaluate a single target per world.
* Recompute the decision accuracy of the best list and a contingent second test for bedrl sequential_probes under a four-way terminal identification objective, exactly by enumeration. Include the original information comparison.
* If the above leave a gap in coverage, try a controlled continuous alternative with four settings, two lab conditions per setting and a target at the midpoint. Test all budgets 0 to 8. Enumerate fixed allocations up to symmetry. Use a simple adaptive ranking after one measurement per setting. Same posterior decision rule. 50,000 development draws with seed 4197, aggregate paired differences across worlds, show all fixed alternatives. No optimization of learned policies or claim about the full family.

## Follow-up after the midpoint result

The midpoint is solved too well by a single revision. Check the seven-test ceiling independently via reflected outcomes. Then screen a richer related design on 10,000 independent development systems, seed 4198. Four options, five standard normal gains each, five tests per option. Instrument j mixes condition j and the next in a cycle with weights 1 and 0.6. Use deployment weights (4,3,2,1,1) and (1,1,1,1,1). Check 1, 4, 8, 12, 16, 19, 20 tests. Score a myopic expected-improvement-in-best-mean policy and a single revision after testing each option once, with a common probability-of-winning decoder. Evaluate all undominated fixed allocations up to symmetry. Use 64 intervals per univariate integral. Same proposed 10-point effect size. These exploratory choices follow the earlier screens and are not validation.

## Stronger controls

After seeing that the round-based rule divides extra tests evenly at multiples of four, check a stronger single revision at 12 and 16. Test all options equally at first. Complete the most promising options by posterior mean first, assigning leftovers in rank order. Report each switch time that leaves at least four tests. Same development worlds, post hoc diagnostics. Independently check the seven-test ceiling and compare the model at higher quadrature resolution.
