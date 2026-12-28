# Variable Alchemy inventories

Development work on c87b82f plus local Alchemy files. Start 2026-12-28 21:24 UTC, no deadline or new publication request. Preserve the earlier studies, no final test. Four CPU equivalents and 32 GiB.

Build a public sequence of short one-vial inventories. Early trials offer costly negative potions on different stones. Later inventories offer the opposite potions. Keep ordinary banking and transitions. Vary menu order, available targets, colors, hidden graph and color mapping. A single fixed chemistry governs all decisions. Announce inventory plans so that a fixed plan has the same access to future opportunities as an adaptive policy. Use compressed actions with an exact expansion to the official simulator.

Before larger evaluation, check development cases. Compare exact adaptive choices, strongest fixed plan with optimal interpretation, optional feedback-dependent skipping, one chance to revise a plan, no testing, and privileged knowledge. Test transfer to held-out inventory structures and beyond exact history lookup, including symmetry. Include cheap shortcuts. Separate information acquisition from use of evidence. A meaningful result should survive adaptive stopping and an unrestricted final decision rule. Record the larger study settings before looking at them.

## Pilot and locked study

The pilot with known polarity and costly downward probes on +1 stones gave only 0.003–0.056 mean points of added value over a list revised once for lengths 3 to 6 on random and top-connected graphs. The original controller allowed optional skips. A second pilot tested unknown polarities. Its preliminary scoring simplified downward moves on +1 goal stones, incorrectly giving them no penalty. Retain the idea, discard those rates and use checked native payoffs. Low-stakes experiments had a larger fixed-plan gap on the six most constrained graphs with every gold edge open. A three-vial alternative was less promising than retaining a single vial and choosing a stone. Final design keeps one vial per trial. Development used seeds 4511–4522 and 367.

Lock three upgrades, one color drawn per pair in random order, at the end of each schedule. Tests use two or three distinct −1 stones. Upgrades use all three +1 stones. Each test can earn at most 1, each upgrade can add 14. Randomize all signs and mappings. The main prior is uniform over six three-constraint graphs with all three upgrades possible and 48 potion mappings. A separate control uses the remaining 19 graphs with those upgrades possible. Additional open control. Schedule sampled independently of chemistry.

Evaluate all hidden worlds on 64 manifests per setting, lengths 1, 3, 5 and 7 (chain), plus length 5 on each other prior. Seeds 930000 + 1000 per setting, in this order. Retain duplicates and report orbit counts. Use paired means and 1.96 standard error across manifests. No private evaluation. Require mean total gain of 1 point over the best fixed list, positive late gain even over the list maximizing late points alone, and 0.25 points over an adaptively timed revision for repeated selection. Also check myopic control with optimal tie breaks, split heuristic, and whether one immediate sacrifice buys later payoff. All final decisions adapt to observations under all controls.

For lookup at five, train on the first 256 distinct schedule orbits starting at 951000 excluding the 64 evaluation orbits, with full teacher-tree access on the training prior. Assess even a symmetry-normalized lookup ignoring the rest of the test inventory schedule. Supply ideal interpretation after acquisition. Report fallback and dictionary coverage. These are development tests, not evidence that no other shortcut exists.

## Supplemental transfer audit

After the main values, compare the preplanned lookup to a small two-hidden-layer neural imitator on exactly the same public expert histories. Use 256 canonical-distinct teaching schedules at length five, every reachable expert branch weighted by reach. Score both after replacing experiment selection, always retaining exact late decisions. Canonicalize colors against the final manifest. Normalize axes relative to each candidate and sort the remaining axes. For each candidate store the distinct previous tests and their outcomes, its color and the current set of stones. Ignore future test menus in lookup. On a missing or tied key use the first highest-vote slot in the randomized order. Report coverage encountered on the policy's own paths. Retain the announced future assay menus for the network. Three fixed imitation seeds, 1,000 minibatches of 256 with Adam. This is diagnostic imitation with perfect interpretation, no claim of reward-only learning.

## Supplemental pressure and goal controls

After finding a small multi-revision difference, keep that null result. Check the original time-pressure hypothesis directly. Use 32 new schedules (971000–971031), each three shuffled passes through the six colors with all three low stones. Use nested prefixes at lengths 1, 3, 5 and 7. At 18 a fixed coverage schedule reveals every possible assay outcome. Prove the ceiling for subsequent reward there. Report best delayed-only values separately from the ordinary cumulative objective. At five, change all three upgrade colors to their opposites but keep every assay, belief and cost the same. Measure how often no optimal last test overlaps, plus the point loss from ignoring the change until test choices are finished. This is exploratory. Do not select schedules by effect.

## Additional pressure check

The full menus at seven have a sizable late-only gap. Check the same adaptive-timing revision comparator on these exposed cases. Preserve the full and late-only objectives and report separately. At 18, certify later points only. Also check the learned and table policies trained on the six chain graphs when scored on the other 19 graphs, with the same 64 withheld schedules and a decoder matched to the changed prior.

For fairness, train a second set of imitators with the same restricted features as the lookup. Omit future test menus in axis normalization and neural inputs while retaining final orientation. Also measure the original imitator with history withheld from selection, preserving the decoder's information. All additions are post hoc development diagnostics.

## Last-test audit

After the transfer experiment, check the frozen full imitators on the reachable histories of the optimal teacher just before test five on the 64 development schedules. Change the final vials to their paired opposites, holding the past fixed. Report probability mass with disjoint optimal actions, and how often the network is optimal on both sides within that subset. Also measure strict sacrifices where all optimal moves give up immediate expected value. Compare with choosing a uniformly random slot and report support. These are exploratory checks of decisions on common histories.
