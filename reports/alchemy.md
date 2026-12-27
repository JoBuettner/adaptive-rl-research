# Does Symbolic Alchemy reward test-time adaptation?

**Yes for retaining evidence. Inconclusive for strategic experimentation.** Use the official randomized bottleneck environments alongside Relay. Retain Relay's explicit information-cost tests. I would not use aggregate Alchemy reward alone to select for active learning.

[Setup and reproduction](../alchemy/README.md) · [Plan recorded before validation](../alchemy/plan.md) · [Per-world results](../results/alchemy/worlds.csv) · [All curves and paired intervals](../results/alchemy/summary.json)

## What was measured

The [upstream symbolic simulator](https://github.com/google-deepmind/dm_alchemy/blob/68a26254b5c0f15e84fa0c15d66bf0c626ede8e0/dm_alchemy/symbolic_alchemy.py) samples a persistent chemistry per episode and refreshes the inventory of three stones and twelve single-use potions each trial. A policy has 20 actions per trial for ten trials. It sees stone features and value indicators, potion types, consumed slots and the time index. Spending a potion can change the stone. Cashing in a +3 indicator earns 15 points. The objective here is total undiscounted reward, including all experiments. Maximum theoretical payout 450, often impossible given resources and blocked transitions.

Three settings, 128 independent generator seeds each. The open cube is a diagnostic configuration of the symbolic factory. The other two are standard random bottleneck settings, without and with rotations. Worlds differ across columns, so changes between columns cannot isolate rotation. Within a column we verified identical chemical parameters and ten initial inventory observations across all eight policies on each seed. We found 116, 127 and 126 distinct chemistry fingerprints respectively and 128 distinct inventory tapes in each condition. All draws included. Means follow the generator's sampling frequencies. Uncertainty on contrasts uses paired differences with a 95% normal interval clustering residuals by identical chemistry, including repeat seeds of the same rules. No correction for multiple comparisons.

## Memory mattered, and direction alone was insufficient

| Mean points per episode | Open | Bottleneck | Rotated bottleneck |
|---|---:|---:|---:|
| Deposit positive stones immediately | 72.0 | 67.8 | 68.0 |
| Reactive, current observation only | 188.6 | 159.9 | 168.4 |
| Learn within each trial, then reset | 238.8 | 190.3 | 204.5 |
| Carry only potion directions between trials | 281.5 | 220.3 | 234.2 |
| Carry directions and remembered outcomes | 304.2 | 244.3 | 256.4 |
| Privileged optimum without temporary decreases | 315.6 | 271.4 | 281.3 |
| Privileged optimum | 315.6 | 291.6 | 297.3 |

The [public references](../alchemy/agents.py) are diagnostic rules, with no neural training. Reactive protects maximum stones, spends potions on the most valuable remaining stone in slot order and banks remaining positives. The memory variants infer the beneficial direction of each of three opposite potion pairs from changes in displayed value. They avoid known decreases and remember the sign of the outcome, including no change, for an exact stone and potion type. They prioritize high-value stones, then known improvement. Reset clears both tables between trials, sign retains just directions, carry retains both. All start empty at the next world. They know the public pairing structure. They never receive true latent coordinates, the graph or environment seed.

- Carry minus reset was **+54.0 ±5.2** on bottleneck and **+51.9 ±5.0** on rotated. In each, carry won on 127 of 128 seeds. On rotated, trial 1 averaged 20.08 for both. By trial 10 carry earned 26.77 vs reset 19.62.
- The directions-only control recovered **55% and 57%** of those gains, below the predicted 75%. Keeping exact outcomes added 24.0 ±3.2 and 22.2 ±3.6. A simple table still captures about 84% and 86% of the respective privileged means. High reward alone is weak evidence of a learned causal model.
- On the open cube carry earned 96% of the privileged mean. This level is useful for debugging and offers relatively little headroom for this reference.

## Does targeted experimentation pay?

We forced the first four interactions on stone slots 0,1,2,0. Passive chose uniformly among available vials. Probe preferred vials from direction pairs still unresolved, then sampled uniformly within that set. Both learned from each observation, then used identical carry logic. This is a matched consumption test. The actual resources left and stone outcomes can differ. These controls can even disturb already valuable stones. Neither policy computes an optimal value of information.

| Probe minus passive, paired mean ±95% half-width | Open | Bottleneck | Rotated bottleneck |
|---|---:|---:|---:|
| More direction pairs known after four actions | +0.27 ±0.13 | +0.38 ±0.13 | +0.22 ±0.12 |
| Trial 1 reward | +2.37 ±1.69 | +0.46 ±1.41 | −0.45 ±1.27 |
| Trials 2–10 total reward | −0.58 ±0.83 | +1.45 ±1.72 | 0.00 ±1.88 |
| Full episode reward | +1.79 ±1.87 | +1.91 ±2.35 | −0.45 ±2.53 |

On rotated, targeted and passive openings differed on 89/128 seeds. The targeted strategy learned more early, but neither standard condition met the preregistered five-point gain. This weakens the case for using this particular probe. It does not show that experiments have no value. Direction may be easy to learn incidentally, and probing uncertain graph edges could matter more. A useful next diagnostic would hold immediate stakes comparable and change how many future trials can benefit from learning an edge.

## Do temporary losses matter?

The [privileged planner](../alchemy/oracle.py) enumerates legal simple paths for each stone and allocates the finite vial counts jointly across stones to maximize payout. A cycle can be deleted without changing the endpoint, freeing resources. There are at most twelve potion uses and three deposits, so the 20-step budget permits any such plan. We executed the winning commands in the upstream simulator for every trial and checked rewards against the calculation. The restricted ceiling forbids any move that lowers a stone's base value. It is computed on the same initial inventories.

Temporary decreases raised the optimum in **198/1,280 bottleneck trials** and **179/1,280 rotated trials**. Allowing them gained 20.2 ±4.2 and 16.0 ±3.8 episode points respectively, and zero on the open cube. This measures opportunity under full knowledge. It does not show that the public policy can infer the detour.

For example, rotated seed 827075, trial 1, starts with values −1, −1, −3. The unrestricted planner earns 1 on each of the first two stones. The third follows **−3 → −1 → +1 → −1 → +1 → +3** and pays 15. With the temporary loss the total is **17**, against at most **3** without. Upstream action IDs are 6, 1, 17, 14, 39, 28, 35, 33, 38, 27, then ten waits.

The [exploratory breakdown](../results/alchemy/breakdown.json) shows that the random bottleneck generator also draws open graphs (29 and 38 cases). Among the 20 rotated draws with three constraints the detour opportunity averaged 37.5 points and 3.1 trials. Report constraint strata alongside a natural-distribution score. Do not select worlds by outcome.

## CPU feasibility and reproducibility

[Timing records](../results/alchemy/timing.json) · [Study metadata](../results/alchemy/run.json) · [Integration tests](../alchemy/test_alchemy.py)

One CPU worker, Linux, CPython 3.11.18, one BLAS thread, CPU quota four, cgroup memory 32 GiB. Median transitions per second from three runs of eight episodes per batch setting. Independent scalar simulators are interleaved. Fixed replays a legal action tape and includes observation construction. Carry includes decisions, updates and bookkeeping. Both include fresh construction and reset per world.

| Level | Fixed, batch 1 / 8 | Carry, batch 1 / 8 |
|---|---:|---:|
| Open | 4,522 / 4,465 | 4,707 / 4,491 |
| Bottleneck | 1,533 / 1,620 | 1,224 / 1,404 |
| Rotated bottleneck | 1,563 / 1,663 | 1,679 / 1,626 |

Fixed and carry take different actions, including different numbers of waits and deposits. Small timing differences should not be read as policy overhead. Imports took 0.26 s. The first rotated episode took 0.12 s. A separate **128-episode rotated carry evaluation took 17.97 s** for 25,600 transitions (1,424/s), of which 11.81 s went to construction and reset. Peak timing process RSS 93,040 KiB. Upstream rebuilds the graph distribution on random bottleneck resets. There is no compilation or simulator modification here.

Study revision 214928b ran 3,072 episodes, 30,720 trials and 614,400 transitions in 156.24 s with two workers, including planning and pairing checks. Peak parent/maximum child RSS 88,932/87,140 KiB. The follow-up timing and breakdown use 3f36aef, which also handles metadata in ZIP exports. Fresh archive setup took 7.47 s on this machine with network access. Smoke CSV reproduced byte-for-byte. All 88 upstream symbolic tests, four local integration tests and 18 existing Relay tests passed. The full 384-draw study was run once. No downstream training time was measured. Setup needs network access once and a legacy-compatible NumPy pin for the upstream ideal observer tests.

**Recommendation.** Keep both environments. Alchemy is affordable and has real opportunities for experience reuse and detours. Relay provides a more direct test of the price of information. Neither current result proves that a learned policy discovers new rules or optimally chooses experiments. All these draws are development evidence. No final evaluation or algorithm search was conducted.
