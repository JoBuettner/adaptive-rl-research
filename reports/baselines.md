# Does a learned policy benefit from choosing its next experiment?

**Phases 1–3 · Development verdict · Needs revision before release.** The environment creates the proposed opportunity. With a common ideal answer decoder, planners trained by imitation gained **0, 4.56 and 0.42 percentage points** at five, 15 and 24 actions. With their own answer heads the adaptive imitators lost 4.08 points in the middle. Ordinary reward-only training did not demonstrate an adaptive advantage.

[Reproduce the experiments](../results/baselines/README.md) · [Run one policy](../mechanism/panel/README.md#compare-fixed-and-adaptive-experiment-selection) · [Earlier memory interventions](pressure.md)

## 1 · Does the opportunity exist?

The public goal on the six-label path is AF. Five instruments cover neighboring labels. Each compares the two dial settings with its labels’ hidden bits. Two instruments use AND or OR, the others XOR. The agent knows the distribution and visible wiring. It must discover which tests to run and what the results imply. A correct delivery earns one. Every dial change, read and delivery costs one action. A wrong delivery or timeout ends the trial.

A fixed plan commits to instrument **and dial position** before any measurements. It may still use all readings to stop early and decide what to deliver. The adaptive controller can also change the next test. Neither receives the current hidden settings.

| Six labels, two absolute references | Best fixed list | Greedy | Adaptive reference | Advantage over fixed |
|---|---:|---:|---:|---:|
| 5 actions | 35.63% | 35.63% | 35.63% | 0 pp, exact |
| 15 actions | 67.81% | 68.76% | 85.62% | ≥17.81 pp |
| 17 actions | 76.92% | 75.48% | 95.89% | ≥18.97 pp |
| 24 actions | 100% | 96.96% | 100% | 0 pp, exact |

These values cover **all 81,920 systems**. At five actions the fixed procedure reads AB and EF at 00, then has three actions for setting the dials and delivering. This beats a blind 25% guess. The zero gap concerns the choice of experiments. At 15, every certified fixed script begins with the five measurements at 00, just like the adaptive reference. The latter can react to that sweep and every subsequent reading. At 24 a single precommitted list per layout suffices.

The [sweep](../results/baselines/curves.csv) covers 144 combinations of size, reference count and budget, with [2,528 orientation rows](../results/baselines/layouts.csv). We replayed the fixed-list and greedy counts, solved unrestricted adaptation for three and four labels and for every size up to seven actions, and reused certified larger post-sweep continuations. The strongest available policy per public layout supplies the lower bound. When that policy achieves 100%, the value is exact. Elsewhere a stronger adaptive strategy may exist.

- **Six labels, two references.** All 32 layouts gain at least 15 points throughout budgets 14–18. At 15, layout gains range from 16.60 to 18.67. The highest *observed lower bound on the gap* occurs at 17. Keep 15 as the previously specified comparison.
- **Five labels, two references.** All 16 layouts clear 15 points at budgets 14 and 15. At 14 the mean gain is at least 17.24 points. This is a smaller candidate for future training studies.
- **Reference count matters.** With six labels and one reference, the largest demonstrated mean gap is 11.04 points. The larger-task bounds cannot exclude greater gains. The earlier three-label mixed census used a variable reference count, so its numbers differ from these fixed-count rows.

## 2 · Can matched learned policies capture it?

Both policies have a query network, a stopping and answer network, and an explicit record of completed tests. Mask only the measured values at the fixed policy's query network. Both answer networks see every reading. Query choices expand into ordinary hardware actions. Shortest dial moves and avoiding repeated queries remove irrelevant control problems. The hardware, information available from a trial and reward stay unchanged.

We drew fresh assignments with replacement from 2,048 training combinations and **withheld 512 combinations across every layout**. Every complete response vector is unique within a layout. Four paired seeds each trained on 256,000 trials with deadlines sampled uniformly from 5, 15 and 24. Scores below cover all 16,384 withheld systems per deadline. This subset has a different mix of difficulty than the complete generator. Its reference scores should be compared within the subset.

| Held-out success at 15 actions | Fixed | Adaptive | Difference | ± seeds | ± assignments |
|---|---:|---:|---:|---:|---:|
| Joint terminal-reward PPO | 35.27% | 33.79% | −1.48 | 4.85 | 2.06 |
| PPO trained with ideal answers | 61.01% | 61.76% | +0.75 | 3.36 | 2.28 |
| Neural imitation | 60.87% | 56.79% | −4.08 | 1.11 | 3.24 |
| Same imitation plans, ideal answers | 64.58% | 69.14% | **+4.56** | 1.64 | 3.31 |
| Demonstration history lookup | 65.39% | 77.61% | +12.21 | — | 3.31 |
| Demonstrating controllers | 65.54% | 85.23% | +19.69 | — | 3.40 |

Differences and approximate 95% half-widths are in percentage points. For seed uncertainty we average over systems first and use a paired t interval over four fits. For assignment uncertainty we average over all paired fits and orientations first and use a normal approximation over 512 assignments. These conditional intervals cover different sources of variation. They are descriptive and share one training partition. See [per-fit scores](../results/baselines/scores.csv), [paired contrasts](../results/baselines/effects.csv) and [raw masks](../results/baselines/paired.npz).

### A positive result with a boundary

We looked for a gain of at least three points at 15, positive lower paired limits, and gaps below three points in magnitude at the ends. Imitated planners with the same ideal answer routine pass this **diagnostic**.

| Actions | Fixed imitation + ideal answer | Adaptive imitation + ideal answer | Difference |
|---|---:|---:|---:|
| 5 | 37.89% | 37.89% | 0 pp |
| 15 | 64.58% | 69.14% | +4.56 pp |
| 24 | 98.55% | 98.98% | +0.42 pp |

The middle gain is positive on all layouts after averaging seeds. Even on the complete generator, including the training portion, all four adaptive imitation plans with ideal decoding exceeded the 67.81% fixed optimum, averaging 70.42%. The teacher already demonstrates useful branching at 15 and uses the same fixed solution at both ends. This establishes that the learned plans can carry the effect through imitation. It leaves discovery from terminal rewards unresolved.

## 3 · Why do the policies fail?

**Separate interpretation from collection.** At the agent's own stopping point, replace only the answer by the most likely affordable delivery under the public prior. This keeps every experiment and its cost. On withheld systems the resulting score is a diagnostic, not a mathematical upper bound for that subset.

- A fixed PPO policy scores 35.27%. Replacing only the answer gives 43.64%. Training the planner with ideal interpretation from the start gives 61.01%. The 17.37-point difference between the two assisted scores indicates that interpretation during training affects which evidence is collected.
- Supplying the optimal fixed list **and stopping rule** and training just the answer from terminal reward gives 50.69% at 15, versus 65.54% with ideal answers. At 24 the learned answer gets 51.95% from evidence sufficient for 100%. This isolates a substantial inference problem.
- The adaptive imitator loses 12.35 points to its own ideal readout at 15. The fixed imitator loses 3.71. The extra interpretation loss reverses the adaptive advantage. At 24 the two learned plans leave almost equally informative evidence even though their learned delivery scores differ by 4.40 points.

**Does the planner use the right evidence?** Feed the adaptive query network results from an independent system on the same layout for just the tests taken. Keep the interpreter's measurements and the delivery target real. At 15, the imitation score falls from 56.79% to 42.72%, a 14.06-point effect. The joint PPO effect is −0.32 points and the ideal-answer PPO effect is +0.23. Both include zero across seeds. The intervention can create unfamiliar histories. It tests evidence dependence, not deliberate intent.

**Can a lookup table imitate this behavior?** Store each teacher's next decision for every demonstrated public history. On an unfamiliar history, immediately deliver at the current dials. At 15 the [adaptive dictionary](../results/baselines/transcripts.csv) recognizes 87.78% of entire held-out histories and wins 77.61%. The fixed dictionary recognizes 99.39% and wins 65.39%. With [128 demonstrations per layout](../results/baselines/exposure.csv) instead of 2,048, adaptive history coverage falls to 25.00% and success to 38.34%. These tables require demonstration supervision. They show how stored response branches can look adaptive on unseen worlds.

## Recommendation

Keep the six-label 5/15/24 suite for behavioral diagnostics. Keep fresh hidden assignments and the single terminal reward. Use the fixed optimal list, the learned fixed counterpart and the history dictionary as distinct controls. Report how often evaluation histories were already demonstrated. For a stronger claim about reasoning, the next development check should hold out public wiring patterns as well as assignments, with identical teacher access across policies. The researcher should decide on a release after that check. No private test was sampled.

**Cost and validation.** The 28 fits used 7,168,000 sampled trials and 92,314,888 charged physical actions, including teacher trajectories for imitation. Training took 10m40s wall time including startup on a four-CPU-equivalent machine. Summed per-fit train plus evaluation times ranged from 11.4 to 61.7 seconds, with process peak RSS below 1.1 GiB. Separate processes overlapped. These times exclude offline teacher construction and environment installation. The public actor reproduced all 34,333 actions in 2,688 independent scalar replays sampled across checkpoints, layouts and deadlines. A clean run reproduced seed 501's fixed model byte for byte. [Costs](../results/baselines/fits.csv) · [Training blocks](../results/baselines/training.csv)
