# Relay · can the courier afford to learn?

**Ready for review.** I recommend the six-station regime with two tickets and variable stakes. It has a measurable return to composing evidence and choosing when to inspect. Memory has the largest effect. The benefit of looking ahead when buying information is smaller, and the reference sometimes pays too much. Keep the four-station version for debugging. The final evaluation sample remains untouched.

![Episode returns with and without memory, and net effects of two types of initial inspection](evidence.svg)

## What is learned

A hidden clock at each station reads 0 through 3. Depot 0 always reads 0. For a shipment from a to b, land on **(clock[b] − clock[a] + posted shift) mod 4**. Pay to inspect either endpoint or skip. Then flip the dial (negate mod 4) or turn (+1), starting at zero. Flipping first earns one point now. After this commitment, the second turn direction is revealed (+1 with probability ¾, otherwise −1). Flip or turn again. A hit pays the posted bounty. A miss pays zero and rules out the attempted difference. A fresh shipment resets the dial. Clocks and remaining tickets persist for 12 shipments. Every policy gets 36 actions and all fees count.

[Protocol and commands](../README.md) · [Simulator](../relay/env.py) · [Public loop](../relay/run.py) · [Agents](../relay/agents.py) · [Tests](../tests/test_integrity.py)

### One trajectory

Run `python3 -m relay.run`. This shortened five-order demo has clocks **0,1,1,3,3** including the depot, hidden from the courier. F means flip, T means turn. The target column is for the reader.

| Order | Route + shift | Bounty | Decision | Gear, moves → dial | Target | Net | Public evidence |
|---|---|---:|---|---|---:|---:|---|
| 1 | 3→0 +0 | 4 | Pay 1, read 3 at source | −, FF → 0 | 1 | 0 | Target known, but negative gear makes 1 unreachable. |
| 2 | 2→0 +1 | 4 | Skip | +, FF → 0 | 0 | 5 | Hit implies clock 2 is 1. |
| 3 | 3→1 +2 | 16 | Pay 5, read 1 at destination | +, FF → 0 | 0 | 12 | Combine with the first reading. No tickets left. |
| 4 | 3→4 +0 | 16 | Skip | +, FF → 0 | 0 | 17 | Hit means 4 and 3 agree. |
| 5 | 4→0 +0 | 4 | Skip | +, FT → 1 | 1 | 5 | New route solved from orders 1 and 4. |

Net 39. With positive gear, reversing FT to TF gives 3. For target 3 and bounty 8, flipping first guarantees one coupon but can hit only with negative gear (expected total 3). Turning first and flipping next earns 8 for either gear.

## Design choices and prior work

- [Wang et al., Alchemy](https://arxiv.org/abs/2102.02926) motivated persistent latent rules, interventions and ordered change. In the inspected [symbolic implementation](https://github.com/google-deepmind/dm_alchemy/blob/master/dm_alchemy/symbolic_alchemy.py#L285-L375), reset draws chemistry, inner trials replace stones and potions, and actions use potions or cash stones in a cauldron. Our trial corresponds to their episode. Reusing that implementation preserves richer bottlenecks and inventory constraints. Simplifying its inventory still leaves perceptual mappings, item generation and belief tooling. Replacing it lets us enumerate the full small rule family and price an inspection independently. The [Docker instructions](https://github.com/google-deepmind/dm_alchemy) concern the packaged environment. I did not establish a Docker requirement for symbolic play. The paper's abstract and PDF returned HTTP 403, so the comparison uses upstream code and documentation.
- [RockSample](https://github.com/JuliaPOMDP/RockSample.jl#problem-description) is the closest sensing alternative. It charges for noisy, distance-dependent information about individual rocks and requires navigation. Relay drops travel and sensor noise, and the same exact reading enters many **differences**. [Tiger](https://github.com/JuliaPOMDP/POMDPModels.jl/blob/master/src/TigerPOMDPs.jl) is closer to the tiny decision tree, but opening a door redraws the hidden state.
- [XLand-MiniGrid](https://github.com/dunnolab/xland-minigrid#rules-and-goals-) supports generated production sequences, randomized layouts and JAX batching. Its richer navigation and rule composition could be preferable for longer plans. [bsuite Deep Sea](https://github.com/google-deepmind/bsuite/blob/main/bsuite/environments/deep_sea.py) tests costly exploration with hidden action mappings but lacks this endpoint-sharing diagnostic. No external code or assets were incorporated. Only Relay was timed. No relative speed or priority claim.

### Two revisions before validation

[Unrestricted readings](../results/pilot/worlds.csv) let a script buy every unread clock and come within 1.78 points of active at six. [Capping reads at two](../results/capped/worlds.csv) hurt that script, yet buying only at fee 1 came within 0.57. The [candidate](../DECISIONS.md) keeps the cap and varies the bounty (4, 8, 16 with probabilities ½, ¼, ¼), maintaining mean 8. This creates a reason to consider the current order alongside reuse. These were paired development runs, not evidence from fresh validation.

## Evidence

[Locked plan](plan.md) · [Paired records](../results/v1/trials.csv.gz) · [All intervals and curves](../results/v1/summary.json) · [Runner](../relay/study.py) · [Analysis](../relay/analyze.py)

Fresh instances have even clock sum. Held-out combinations have odd sum. All proper subsets have identical marginals, and no station permutation changes sum parity. The depot anchors global offsets. On the route ring only reflection preserves adjacency and the depot besides identity. There are 72/64 reflection classes at four and 1,056/1,024 at six (even/odd). Even ignoring all station labels, the two supports have disjoint multisets (19/16 and 44/40). Each labeled rule is unique within a split before replication. All even rules appear in histogram fitting by design. No odd rules enter training. All 10,240 validation tapes are distinct within size and disjoint from fitting and pilot tapes. Published keys permit memorization, so keep future test keys private.

Every cell covers all labeled rules, **128 per split × 8 tapes** at four, **2,048 × 2** at six. Average repetitions within rule first. Below are mean net points. ± denotes an approximate 95% across-rule interval half-width on the **paired difference** (1.96 standard errors). This includes world heterogeneity even though the rule census is complete. For active minus reset at six the reflected-cluster half-widths are 0.42/0.43 and tape-only Monte Carlo half-widths 0.42/0.43. Descriptive intervals, no multiplicity correction.

| Ordinary trial | 4 familiar | 4 held out | 6 familiar | 6 held out |
|---|---:|---:|---:|---:|
| Random legal | 23.55 | 24.07 | 22.87 | 23.35 |
| Always skip, FF | 36.07 | 37.17 | 36.08 | 35.83 |
| Frozen public histogram | 35.35 | 35.76 | 35.97 | 36.05 |
| Repeat last successful moves | 31.08 | 31.39 | 30.19 | 30.33 |
| Single-order planner (blind) | 42.57 | 43.21 | 41.30 | 41.12 |
| Active with belief reset each order | 38.82 | 39.59 | 37.66 | 37.43 |
| Simple clock notebook | 58.61 | 59.42 | 46.56 | 46.73 |
| Pair cache, no inspections | 49.68 | 50.09 | 43.84 | 43.47 |
| Joint belief, no inspections | 56.78 | 57.40 | 47.03 | 47.02 |
| Myopic inspection | 67.67 | 68.53 | 55.96 | 56.03 |
| **Active** | **69.27** | **69.65** | **56.82** | **56.97** |
| Clock access, greedy | 60.13 | 61.08 | 60.14 | 60.18 |
| Clock access, planner | 90.65 | 91.37 | 89.82 | 90.20 |

The [filter](../relay/agents.py) starts uniform over all 4ⁿ clock assignments without the split label. It removes hypotheses inconsistent with readings and hit/miss feedback. It compares both first moves by expected immediate plus best second reward conditional on gear. Myopic inspects for positive expected current surplus. Active adds a heuristic reuse credit of 2 × probability of that station recurring × (number of possible readings − 1)/3. It ignores competition for tickets. Reset clears the same filter every order, preserving public order number and remaining tickets. Blind resets the myopic rule. The notebook reads unknown endpoints at fee ≤4 and propagates successful differences with one known endpoint. The histogram fits random public deliveries on positive gear, then freezes. SD across three independent fits was 0.45/0.47/0.20/0.20 in table order. Other agents have no training runs.

| Claim and comparison | Six familiar | Six held out | Interpretation and limit |
|---|---:|---:|---|
| Memory, active − reset | +19.16 ±0.43 | +19.55 ±0.42 | Same first action and return. Ticket usage can diverge later. |
| Memory without scans, never − never_reset | +10.95 ±0.38 | +11.19 ±0.38 | Free feedback alone helps. |
| Sharing, never − pair | +3.19 ±0.27 | +3.55 ±0.28 | Pair already uses reverse routes, shifts and misses. |
| Inspecting, active − never | +9.79 ±0.38 | +9.95 ±0.38 | Later dial choices can also change. |
| Matched timing, timed − fixed | +2.99 ±0.31 | +3.01 ±0.32 | Same fee, two reads and exploitation. Artificial windows. |
| Matched timing, timed − premium | +1.87 ±0.28 | +2.14 ±0.30 | Even a public high-bounty trigger trails. |
| Planning, oracle − greedy | +29.68 ±0.51 | +30.02 ±0.50 | Both know clocks, neither knows future gear. Only two moves. |
| Headroom, oracle − active | +33.00 ±0.51 | +33.23 ±0.49 | Includes unavoidable partial information. |
| Reuse bonus, active − myopic | +0.86 ±0.27 | +0.95 ±0.28 | Much of the gain is available within one order. |

### What crossed an unseen edge?

In the [triangle intervention](../relay/controls.py), try FF twice without inspection, then predict 1→2. Compare 1→0 then 0→2 with 1→3 then 0→2. Same actions, same marginal hit rates, same probe count. The latter leaves the components disconnected. Across **all** assignments, top-1 accuracy with fractional tie credit rose from 25% to 37.5% and multiclass Brier loss fell from 0.750 to 0.667 in every cell. After two hits (1/16 of rules per condition), accuracy was 100% vs 25%. In ordinary six-station trials the active posterior already fixed the correct difference on 1.21/1.25 of 8.39/8.43 previously untried unordered pairs per trial before any current inspection. Ignoring negative feedback cost 5.88/6.48 points. This verifies inference given the right model class. The split holds out global combinations, not local primitives or a new causal law.

### Do the tickets buy future value?

**Exact case.** Consider 0→1 with shift zero, bounty 8, and two equiprobable worlds where clock 1 is 0 or 3. Initial observations agree. FF wins 9 including the coupon in the first, TF wins 8 in the second. A reading costs 1 now and gives mean 7.5 net. Without it the best mean is 5. At fee 4 the reading yields 4.5, so skip. With all four targets equally likely and fee 5, an informed route earns 7.5 gross on average. For one order read gives 2.5 vs skip 3. For two identical-route orders with fresh gear and second fee, read gives 10 vs optimal skip 103/12. The [exact recursion](../relay/exact.py) maximizes both moves and later inspections after updating on hits and misses. One scan resolves the only unknown, so a second is redundant.

**Ordinary trials.** A first depot shipment with fee 5 and bounty 8 occurred 114/4,096 and 104/4,096 times at six. Only 1 and 6 respectively later repeated the directed route, shift and bounty. The exact example is a rare special case. On the V1 forced 0→1 opening, active switched from 0% inspecting at horizon one to 100% at twelve. Reading still lost 0.46/0.50 points at one and **1.43/1.55 at twelve** against skipping with the same continuation.

**Independent [follow-up](followup.md).** Compare with skipping while permanently reserving a ticket. At six, the expensive reading beat this equal-future-budget control by 3.02/3.17 net points, but saving the ticket beat it by 4.61/4.75. Thus reading lost 1.59 ±0.30 and 1.58 ±0.31 overall. The heuristic underprices future opportunities.

Now condition only on a fee-1 order between two unknown stations. Reading the source leaves the destination uniform. It **always costs exactly one point on that order** under these policies, with identical moves and delivery result. At horizon one active skips. At twelve it buys, and the subsequent gains cover the cost even after sacrificing a ticket. Read minus skip was **+0.61 ±0.22 and +0.41 ±0.23** at six, +1.99 ±0.40 and +1.61 ±0.39 at four. Such openings occurred 954/4,096 and 990/4,096 times at six in V1. [Paired follow-up data](../results/ticket/ticket.csv.gz) · [Estimates](../results/ticket/ticket.json). These are policy-conditional effects.

### Can a script do it?

Active inspected first on 43%/44% of ordinary six-station trials and used 1.98/1.97 tickets. It always bought at fee 1 on the first order and never bought for bounty 4 at fees 4 or 5. Scripts with the **same posterior planner** came close. Buying previously unread endpoints only when cheap scored 54.88/55.06. Buying when 0.625 × bounty − 0.5 exceeds the fee scored 54.78/55.20. Active beat the better of these by 1.94 ±0.27 and 1.77 ±0.24. Always rushing, waiting for 16, and reading the first uncertain endpoint at fee ≤4 all did worse.

To isolate timing, hold fees at 4 and require one reading in each six-order window. All three controls choose the endpoint with highest current expected improvement, breaking ties by uncertainty then source. Read immediately (fixed), wait for bounty 16 (premium), or wait for expected improvement ≥3 (timed), with mandatory spend at window end. At six they scored 49.32/49.54, 50.44/50.41 and 52.31/52.55 respectively. At four, timed beat fixed by 2.23/2.17. Matched cost supports contingent acquisition, though most ordinary return can still be obtained by a price script with sophisticated inference.

### Tails and limits

The worst six-station familiar tape (j=1197, rep=1) missed all twelve deliveries. Five negative gears included a final 16-point target 2 that was unreachable after paying 5. Despite narrowing 4,096 hypotheses to six, active scored 5 vs oracle 39. In the highest-scoring familiar trial (j=1040, rep=0), four non-depot clocks were zero, repeated 5→6 orders were cheap to solve and active hit all twelve for 134 vs 142. Held-out extremes were 7 and 137. Never assess a policy from one rollout.

Much of this game can be represented as a small contextual decision tree with four command pairs. It tests short planning, not deep search. Parity is a mild shift invisible to any proper subset. The symbolic filter hard-codes the correct structure and scales exponentially. Public-process isolation relies on an honest runner. The empirical shortcut is intentionally small. There is no evidence here about neural training cost, unseen rule families or superiority to another benchmark.

## Cost and reproduction

Single worker, CPython 3.12.14, Linux, CPU quota 4, affinity 5, 32 GiB cgroup memory, no accelerator. [Median transitions/s](../results/v1/timing.json), three runs each of 1,024 trials including resets. Batches interleave independent scalar trials. Raw reuses tapes with fixed legal commands. Full regenerates worlds, adapts, checks boundaries and accumulates rewards.

| Stations | Raw 1 / 32 / 128 | Active 1 / 32 / 128 |
|---|---|---|
| 4 | 588k / 638k / 655k | 180k / 181k / 185k |
| 6 | 597k / 642k / 635k | 145k / 148k / 146k |

Imports took 24 ms and the first six-station trial including table construction 25 ms. No compilation. [V1](../results/v1/study.json) logged 332,672 trial starts, 3,575,808 episode starts and 10,701,312 transitions including training and partial diagnostic prefixes. [Process wall time](../results/v1/wall.json) was 54.67 s for generation, fitting, adaptation, scoring and writing, then 5.48 s analysis. Peak child RSS 77,440 KiB. Follow-up took 27.19 s for 4,423,680 more transitions. A fresh local clone at d04967b including venv creation, 18 tests, smoke, both studies and comparisons took 90.73 s. Both compressed result files reproduced byte-for-byte, as did V1 summary JSON. This meets five minutes for these references on the assigned CPU. No extrapolation to other learners.

```sh
python3 -m unittest
python3 -m relay.study --validation --out scratch/repro
python3 -m relay.analyze scratch/repro
python3 -m relay.ticket --out scratch/ticket
python3 -m relay.timing --out scratch/repro/timing.json
```

[Full setup](../README.md) · [Experiment history](../RESEARCH_JOURNAL.md). Review whether the small exploration margins and mild split fit the intended downstream question before freezing. Use independent private draws after review. Algorithm discovery remains out of scope.
