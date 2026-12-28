# What did the agent learn to ask?

**Keep standard Symbolic Alchemy for evaluating adaptation. Add a separate, controlled test of experiment selection.** A compact policy learned to use experience very effectively. Yet choosing its own opening contributed almost nothing to its later score. We can now reproduce both behaviors and test a decision where picking the right experiment matters.

## 1 · A learned policy that uses memory

In one Alchemy world an agent plays ten trials with the same hidden rules. Each trial brings three new stones and twelve single-use potions. The agent can try to improve each stone and bank its value. Some transformations are blocked. A perfect stone pays 15. All ten trials count.

Across **2,048 new worlds**, the three trained agents scored 248.2, 248.7 and 248.4. The table averages across these fits on identical inventories.

| Controller or intervention | Mean points |
|:--|--:|
| Reactive heuristic using current inventory | 160.1 |
| Learned policy with memory always blank | 155.9 |
| Learned policy with memory cleared each trial | 201.2 |
| Hand-coded heuristic retaining outcomes | 243.4 |
| Learned policy retaining outcomes | **248.4** |
| Learned policy with color memories reassigned every trial | 122.7 |

Retaining experience gained **47.20 ±1.02 points** over clearing it at trial boundaries. Reassigning the memories was worse than forgetting. After trial 1, 98.0% of the first potion choices pointed in a positive direction. Positive direction alone does not ensure a successful move.

### What changed from the earlier PPO baseline?

Inspired by the [episodic-memory agent of AlKhamissi et al.](https://github.com/BKHMSI/alchemist/tree/30807c25c0a6f2cfee94afaa1607b8ccdbebcc1c), I stored visible outcomes and trained a shared neural network to score actions. Retrieval is hand-designed. For each candidate it supplies the exact prior outcome, plus the latest nonzero changes for that color and its opposite. The network learns the preferences from the game payout alone.

This is a functional approximation. The published agent uses attention, an LSTM and a different training setup. The earlier recurrent PPO averaged 144.3 on a different sample. Retrieval, representation, optimizer settings and training distribution all changed. The new comparison within each trained policy isolates the effect of memory access more directly.

## 2 · Did choosing the opening help later?

For each trained agent I generated a second world with the same visible starting inventory and independently redrawn potion mapping and graph. I forced the first four decisions from that world in the real one. The recipient observed its own outcomes throughout and regained control on decision five. All physical resources reset between trials.

**The opening changed in 83.3% of comparisons.** Choosing its own opening helped the agent earn more now and discover slightly more direction pairs. The delayed effect was small.

| Normal opening minus borrowed opening | Paired difference |
|:--|--:|
| Direction pairs learned after four decisions | +0.074 ±0.018 |
| Trial 1 points | +1.470 ±0.200 |
| Trials 2–10 combined | **+0.025 ±0.240** |

The later differences for seeds 61, 62 and 63 were +0.05, +0.34 and −0.31. None approached the prespecified two-point target. The donor provides a plausible script independent of the recipient's hidden potion mapping and graph. Both agents can still learn incidentally or catch up during trial 1.

### A stricter comparison

I then forced four potion uses on the same sequence of stone slots. The only choice was which vial to use. The coverage list tries one vial from each available opposite pair before filling remaining slots. The last column ends trial 1 immediately after four uses, preventing the agent from learning anything else before the next inventory.

| Selection rule | Pairs learned | Trial 1 | Later score | Later with cutoff |
|:--|--:|--:|--:|--:|
| Learned choice | 1.355 | 18.51 | 227.61 | 224.96 |
| Borrowed choice | 1.295 | 18.15 | 227.60 | 224.66 |
| Fixed coverage | 1.361 | 17.60 | 227.51 | 224.67 |
| Random available vial | 1.233 | 17.70 | 227.45 | 224.42 |

With the cutoff, learned choice gained 0.30 ±0.21 over borrowed choices and 0.29 ±0.36 over fixed coverage. These are exploratory controls on the same draws. The point estimate suggests some early benefit under pressure. A simple coverage rule still captured about as much directional information.

These comparisons concern a particular opening and continuation. A planner that intentionally seeks evidence about blocked paths could behave differently. A policy may also run useful experiments later in the world or for use within a single trial.

## 3 · A choice where evidence reverses the best test

I built a small distribution using the official simulator. There is one vial per trial. Each stone has three attributes, X, Y and Z. Two high attributes pay 1 point, three pay 15 and the agent can leave negative stones unbanked. One of X and Y is free to change. The other and Z can only change when the free attribute is high.

**Trial 1 gives evidence.** Try to raise Z on a stone with X low and Y high. If this succeeds, Y is free. If it fails, X is free. The cue orientation also varies across worlds. Its starting attributes and the outcome together identify the rule.

**Trial 2 offers a costly choice.** There are two stones worth 1 each. One lacks X, the other lacks Y. A single test potion lowers an unknown attribute, either X or Y with equal probability. Suppose trial 1 told us X is free.

- On the stone with X low, nothing can happen. X is already low, and Y is blocked. The result tells us nothing.
- On the stone with X high, a drop identifies X. No change identifies Y. Either result resolves the uncertainty, at an expected cost of half a point.

If Y is free, the correct stone reverses. The visible trial 2 inventory is identical in both worlds.

**Trial 3 pays for the answer.** The opposite potion raises the same attribute. Use it on the right stone for a combined payout of 16. The wrong target pays 2. Guessing earns 9 in expectation, so the information is worth 7 points.

| Strategy | Different targets | Identical targets | No third trial |
|:--|--:|--:|--:|
| Bank both in trial 2 | 11.50 | 11.50 | 2.50 |
| Test a fixed target | 14.75 | 11.25 | 2.25 |
| Always test the informative target | 18.00 | 11.00 | 2.00 |
| Test only if useful | **18.00** | **11.50** | **2.50** |
| Given the answer for free | 18.50 | 11.50 | 2.50 |

The totals include the cue trial. Each condition is announced. A fixed target identifies the answer in half the worlds, even with perfect interpretation afterward. Randomizing over those targets cannot improve the mean. Banking scores less in the useful condition. Adaptive selection therefore gains **3.25 points over the best fixed choice**. When the two final targets are identical, the answer cannot affect allocation and testing wastes half a point.

## 4 · Why the learned policy misses the test

I supplied the same legal cue history to the frozen policies and inspected their first decision. They used the vial immediately 98.2–99.9% of the time. Conditional on testing, they selected the informative stone **exactly 50%** of the time.

| Evidence supplied before final allocation | Correct target given immediate potion use |
|:--|--:|
| Only the initial cue | 50% |
| Cue and actual outcome of the informative test | 50% |
| Cue and a demonstration of the successful upgrade | Over 99.99% |

This is a limit of the chosen inputs. The cue uses a different color pair. When scoring the two equally valuable stones, the model retrieves identical features for both candidate tests. After the test it can retrieve a sign for the opposite color, but it lacks the relation needed to distinguish the two upgrade targets. Showing the successful upgrade directly gives it an exact match. This control is a diagnostic on supplied histories, separate from ordinary scores.

The test exposes a shortcut in this model's representation. A learner with access to the full sequence could use the cue. A small lookup table could also pass the controlled example. Its purpose is to verify the incentive, not to establish general reasoning.

### How often is the same decision available in standard play?

I checked the first nine inventories and reached states of the first trained fit on the same 2,048 worlds. I looked for two distinct +1 stones, both possible final upgrades, an available down vial and only one open down edge. This screen uses hidden rules for evaluation.

| Opportunity | Worlds |
|:--|--:|
| Physical pattern in at least one initial inventory | 479 |
| Pattern and a later inventory containing the targets and one reverse vial | 81 |
| Pattern at trial start and both candidate maps still consistent with play | 65 |
| Pattern reached at any decision, including mid-trial | 527 |
| Pattern reached with only one vial remaining | **0** |

The rows answer different questions. Loose matches allow competing resources and other ways to learn. Among 719 trial-start matches, knowing the binary distinction was worth more than half a point in the next full inventory in 19 cases. Only two of those still allowed both mappings given the actual history. This calculation supplies every other rule and solves the next trial exactly. It concerns a narrow pattern, a single fit and one future inventory. Other informative choices may be common.

## 5 · Research decision and verification

**Use two scores.** Keep standard rotated random-bottleneck Alchemy as the main return task. Report the controlled choice separately, including the identical-target control and the cost of testing. A strong result on this pair would show that an agent uses evidence and responds to the value of more information. A broader claim needs varied cues, layouts and held-out combinations that defeat lookup.

### Does memory still help on unfamiliar rules?

I held out a quarter of all potion-map and graph combinations. The input labels are fixed when checking equivalence. There are 3,924 eligible and 1,308 withheld distinct labeled transition tables with zero overlap. All 32 stone-map and rotation combinations have different sets of visible stone features and values. Color relabelings can still relate worlds. The shared policy is designed to exploit that symmetry.

| Evaluation draws | Count | Full memory | Trial reset | Gain |
|:--|--:|--:|--:|--:|
| Withheld combinations | 493 | 248.73 | 202.93 | +45.80 ±2.03 |
| Training-eligible combinations | 1,555 | 248.32 | 200.67 | +47.65 ±1.18 |

Across zero, one, two and three constraints, scores fell from 308.4 to 259.2, 223.7 and 205.6. Retaining memory helped at each level. The overall sample included 1,971 distinct raw chemistries.

### Reproducibility

- Three CPU fits, 96,000 worlds each, 21,975,918 active decisions in total. Each fit took 53–54 seconds on a separate CPU core, including compilation. The paired learned evaluation took 13.2 seconds. Setup, generation and supplemental tests are separate.
- The policy uses a 32-unit shared neural scorer trained with PPO. Candidate inputs also include stone value, availability of multiple vials, action type and trial stage. All training feedback is game payout scaled by 15. Scores are undiscounted.
- The ± values give approximate 95% half-widths across paired world draws, averaging fits within each draw. These intervals condition on the trained fits. The constrained comparison enumerates all hidden bits, cue orientations and slot orders.
- All 13 tests passed. A separate export with the installed dependencies reproduced the saved-model comparisons. A fresh seed 61 training run reproduced its weights and training history byte for byte. The interactive page matched all 672 simulator cases. No final evaluation sample was used.

[Study plan](../alchemy/acquisition-plan.md) · [Data and reproduction](../results/alchemy-acquisition/README.md) · [Interactive example](alchemy-choice.html)
