# Which experiment should come next?

**A controlled extension of Symbolic Alchemy** · Development study, 28 December 2026

A single observation can reverse which experiment is best, even when the available stones, vials and future opportunities stay the same. We can measure the value of making that adjustment. The harder question is how often an agent needs to adjust again.

## Try one decision

In the [offline demo](alchemy-series.html), start with **Use on Y**. This applies vial A2 to a stone with only its Y attribute high. The next vial is C2, with a choice between Y and Z. Click **Compare first results** to repeat the opening move under a different hidden chemistry.

| A2 on Y | Possible chemistries left | C2 on Y | C2 on Z | Best next test |
|---|---:|---:|---:|:---:|
| No change | 224 | 24.616 | **24.835** | Z |
| Y falls | 16 | **22.000** | 20.750 | Y |

These are two of four possible outcomes. The numbers are expected points from the second trial onward, assuming optimal subsequent decisions. The policy sees the past reaction and the public schedule. It never sees the true chemistry.

**Why choose Z after no change?** Y offers 0.196 points now and Z offers 0.179. But testing Z is worth an extra 0.237 points over the rest of the game. It is worth giving up 0.018 now. Nothing physical from this trial carries forward. The only possible benefit later comes from what the agent learns.

When Y falls instead, the same comparison favors Y. An agent that memorizes the opening result and waits until the final trials to use it has already missed an opportunity. Any fixed second choice must be wrong on at least one branch.

### What the experiments establish

At seven tests, adapting the list earns **1.42 extra points** compared with the best fixed list. Giving the planner a single opportunity to rewrite the remaining list at a time of its choosing captures over 99% of that gain. Use this environment to study which test to perform under pressure. The results are weak evidence for needing many rounds of scientific reasoning.

[Study plan](../alchemy/series/plan.md) · [Data and reproduction](../results/alchemy-series/README.md)

## A world with one hidden chemistry

The environment uses [DeepMind’s Symbolic Alchemy](https://github.com/google-deepmind/dm_alchemy) transitions and deposits. The controlled distribution changes the inventories, announces the full schedule in advance and fixes the stone coordinate system. It strips away movement, perception and routine deposits. One world lasts for the whole sequence. Each trial replaces all stones and vials. There is no retry or agent reset.

**What is hidden?** Three potion pairs each control one different attribute. One vial in a pair raises the attribute, the other lowers it. In the main distribution one attribute can change freely, a second requires the first to be high and the third requires both. Six possible orders and 48 potion assignments give 288 equally likely worlds. A failed experiment can rule out several explanations.

**What is the goal?** Maximize deposited points. Use the single vial on one available stone or bank immediately. There is no reward for identifying a rule.

- **Tests.** Two or three stones start with one high attribute. Raising another earns one point. All other outcomes score zero. Using an expiring vial is always at least as good as skipping.
- **Upgrades.** Each of the final three trials offers three stones, each missing a different attribute, and a vial from a different pair. Banking earns three points. A successful upgrade earns 17 in total. Damage leaves two. An unchanged stone leaves three.

### Give every planner the same memory

The fixed planner chooses the best entire test list for each announced schedule before observing any outcomes. The single-revision planner may choose when to replace its remaining list once, using the evidence so far. The adaptive planner can choose afresh every time. **All three** use every observation and the same optimal decision rule during upgrades.

For each history we retain every consistent world, group them by each candidate experiment’s possible outcomes and work backward from the final deposit. This gives exact expected values for a given schedule and prior. Even the fixed baseline can infer hidden rules perfectly when the evidence permits it. The comparison isolates the value of changing which evidence is collected.

This design makes testing cheap. Keep a separate costly choice between banking and experimenting to study **whether** to probe. A high test count here would tell us very little.

## What changes under time pressure?

**Main study.** Mean total points with random vial colors and two or three available test stones. Each row averages 64 schedules over every hidden chemistry. The last column compares the adaptive planner’s upgrade points with a fixed list optimized specifically for upgrades. This gives the fixed planner the strongest possible comparison for later rewards.

| Tests | Fixed | One revision | Adaptive | Total gain vs fixed | Upgrade gain |
|---:|---:|---:|---:|---:|---:|
| 1 | 20.147 | 20.147 | 20.147 | 0 | 0 |
| 3 | 23.702 | 24.088 | 24.095 | +0.393 | +0.286 |
| 5 | 26.202 | 27.121 | 27.130 | +0.928 | +0.620 |
| 7 | 27.577 | 28.987 | 28.998 | +1.420 | +0.839 |

At seven the total gain is 1.420 ± 0.100 and the upgrade gain is 0.839 ± 0.100. Both meet the planned criteria of one total point and a positive upgrade gain. The extra 0.011 ± 0.004 over one revision misses the 0.25 target. An agent that always maximizes immediate payoff but breaks ties optimally finishes within 0.090 points. A simple rule favoring observations that split the remaining worlds evenly comes within 0.283.

**Separate pressure control.** To isolate information, both sides now optimize only upgrade points. We reuse 32 schedules with three available targets and shuffled passes through the six vials. Only the early prefix length changes. These scores answer a different question from the totals above.

| Tests | Fixed | One revision | Adaptive | Adaptive gain vs fixed |
|---:|---:|---:|---:|---:|
| 1 | 19.892 | 19.892 | 19.892 | 0 |
| 3 | 23.402 | 23.808 | 23.814 | +0.412 ± 0.044 |
| 5 | 25.932 | 27.211 | 27.230 | +1.298 ± 0.076 |
| 7 | 26.892 | 28.648 | 28.648 | +1.756 ± 0.115 |
| 18 | 30.000 | 30.000 | 30.000 | 0 |

One test leaves no follow-up. At eighteen, a fixed list can try all six colors on all three stones. It attains the fully informed average upgrade score of 30, even though some worlds still look identical. Seven has the largest measured advantage among these budgets. We did not search for a peak or solve the eighteen-test total objective.

All ± values use 1.96 paired standard errors across schedules. Worlds are enumerated, with repeated histories counted according to their probability.

## Can a learned policy choose useful tests?

We trained small networks to imitate the exact planner’s **test choices** on 256 schedules. Evaluation used 64 unseen five-test schedules, excluding equivalent schedules under stone reordering, axis renaming and potion relabeling. Every selector handed its observations to the same exact upgrade planner. The 18,432 schedule–world pairs share the training distribution of chemistry.

| Test selector | Total | Gain vs fixed | Upgrade gain vs fixed |
|---|---:|---:|---:|
| Best fixed list for each objective | 26.202 | 0 | 0 |
| Lookup from expert histories | 25.980 | −0.223 | −0.326 |
| Neural imitation, history hidden at evaluation | 25.610 | −0.593 | −0.593 |
| Neural imitation, same inputs as lookup | 26.887 | +0.685 | +0.380 |
| Neural imitation, full schedule | 26.885 | +0.683 | +0.386 |
| Exact adaptive planner | 27.130 | +0.928 | +0.620 |

The lookup found all candidate keys on 51.2% of its decisions. Function approximation helped on this split. Removing future test menus barely changed performance. A short reactive rule using accumulated results may suffice. Three training seeds gave totals of 26.877–26.894. This experiment supplies expert demonstrations, structured inputs and ideal interpretation. Reward-only RL remains untested here.

### Two checks against overinterpretation

**Change the future.** Hold the teacher’s history fixed before test five and reverse all three upcoming vials. On 1,624 of 18,432 cases, spanning 20 schedules, the two sets of optimal actions are disjoint. The networks chose optimally on both sides in 24.8–34.9% of those cases, versus 20.0% for independent uniform guesses. This is a limited response to the goal. These histories were generated by the teacher.

**Change the rules.** Freeze the networks and replace the six graphs with 19 different graphs. Give the upgrade planner the new prior. The learned selector still beats the best fixed total by 0.267 ± 0.055 but trails the best fixed upgrade score by 0.093 ± 0.050. Better total reward can hide worse information acquisition. Uncertainty here describes schedule variation after averaging the three fits.

**Recommendation.** Keep this as a calibrated diagnostic. Before scaling up training, try interleaving valuable upgrades and tests. Require a reproducible advantage over one well-timed revision and cheap heuristics on fresh schedules. A finite catalog and a weaker lookup baseline leave open the possibility of better shortcuts.
