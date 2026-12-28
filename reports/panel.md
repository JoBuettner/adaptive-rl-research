# Mechanism Panel · can evidence guide the next experiment?

[Main report](benchmark.md) · [Try the demonstration](../mechanism/panel/README.md) · [Public validation](panel-results.md) · [Data](../results/adaptation/panel) · [Why change the original setting?](diagnostics.md)

The earlier long tasks could be decomposed into independent calibration problems. On a panel the same hidden calibration appears in several instruments. The agent has to produce a combination it cannot read directly. Two dials and a small set of deterministic gates suffice. No navigation or reward for measuring.

**Where to start**

- [Six labels and 15 actions](#m16--a-harder-test-of-experiment-selection) for a worked example of adaptive experimentation. [The middle instrument](#m19--can-the-task-be-solved-by-concentrating-on-the-two-ends) explains why information from far away matters. [Learning check](#m21--what-did-the-learner-actually-find-out) shows where a standard policy fails.
- [Learning for future orders](#m13--is-it-worth-learning-something-for-a-later-order) to distinguish a sacrifice today from reusing earlier evidence. [An earlier reading changes behavior](#a-matched-pair-from-a-trained-gru) illustrates what a trained agent can do.
- [Layout recurrence](#what-is-fresh-about-a-new-seed) and [training shortcuts](#m17--when-the-layout-identifies-the-training-world) for experimental design. The M numbers identify development studies in the [journal](../RESEARCH_JOURNAL.md).

## A decision a person can check

Suppose AB and BC are the only instruments. The goal is AC. Each label prefers zero or one and each instrument has a hidden AND, OR or XOR rule. At least one instrument provides absolute information, so exclude the double-XOR case. That leaves 8 calibration assignments × 8 operation pairs, all equally likely.

Try `python -m mechanism.panel.demo --case 8`. At 00 the two readings are 1 and 0. Fourteen systems remain possible. Change X to one and read BC again. It stays dark. Six systems remain, all requiring a one for C. Change Y to one. At 11 a dark AB reading settles the order. The two remaining explanations agree that AC needs 01. Change X to zero and produce. This takes eight of nine actions. In case 2 the third reading lights instead. Now, at the same dial position 11, the best policy used in the replay chooses **BC** for the fourth reading. It eventually guesses 00. In case 16 a guess fails. Reading a sensor has no direct reward.

## When is a measurement worth an action?

Start at 00 and read AB. In half of the 64 worlds it stays dark. Force the next action to be READ BC or take the best alternative. Both choices may use all subsequent feedback. The table counts wins among the 32 surviving systems in each row. Neither the dials nor the immediate measurement reward changes.

| First AB result | Actions left | Read BC | Best other next action | Value of BC |
|---|---:|---:|---:|---:|
| 0 | 2 | 5 | 11 | −6 |
| 0 | 4 | 16 | 14 | +2 |
| 0 | 6 | 18 | 17 | +1 |
| 1 | 6 | 16 | 19 | −3 |

With two actions left after a dark AB, change X to one and produce. With four, read BC first. At six, which action is best depends on the first observation. These [conditional action values](../results/adaptation/panel/choice.csv) provide a test for a habitual probe. The optimal **first** action often stays the same across budgets. Testing only the first action would miss this change.

## How much does adaptive experimentation add?

| Instrument family | Budget | Blind | Fixed physical tests | Fixed sensors, flexible dials | Fully adaptive |
|---|---:|---:|---:|---:|---:|
| AND only | 6 | 2/8 | 6/8 | 6/8 | 6/8 |
| AND only | 8 | 2/8 | 7/8 | 8/8 | 8/8 |
| Mixed | 5 | 16/64 | 30/64 | 30/64 | 30/64 |
| Mixed | 7 | 16/64 | 33/64 | 37/64 | 37/64 |
| Mixed | 8 | 16/64 | 37/64 | 39/64 | 41/64 |
| Mixed | 9 | 16/64 | 45/64 | 49/64 | 53/64 |
| Mixed | 12 | 16/64 | 58/64 | 64/64 | 64/64 |
| Mixed | 14 | 16/64 | 64/64 | 64/64 | 64/64 |

Each cell is an exact count under the same one-episode prior with zero resets. A fixed sequence of experiments is quite strong because its stopping time and final decision use all the observations. At nine actions full adaptation adds **12.5 percentage points** over fixed physical tests and **6.25 points** over preselecting only sensor identities. Only the first clears the ten-point development threshold. At fourteen both gaps close. A finite policy tree can solve the tiny case. A good score alone cannot identify how a learner represents the hidden rules.

### Does the shared label actually help?

Break the connection between the two occurrences of B **in the controller's prior**, leaving the evaluated worlds intact. Give each occurrence its own independent bit. Keep the same planning procedure, costs and gate prior. At nine actions the controller now solves 43/64 instead of 53/64. Keep the original adaptive measurements and stopping time, and apply the broken-link belief only to the final feasible guess. This solves 40/64. Both effects vanish at five actions. At twelve actions the full controller reaches 64/64 and the independent planner 48/64. This is a model misspecification control, with deterministic tie breaking. It does not bound every possible memory strategy. [All paired outcomes](../results/adaptation/panel/link.csv).

### How the counts are certified

Each hidden setting defines the eight possible readings and a required production configuration. The [solver](../mechanism/panel/exact.py) groups systems by public history, considers all reachable guesses and all next measurements, and charges one action per dial change and trigger. A shortest sequence of writes suffices between readings. Fully adaptive search can drop uninformative readings. For fixed physical tests, repetitions convey no new information. Enumerate all 40,320 permutations and allow stopping separately on every history. For fixed sensors, allow the dials to change with feedback. Start with balanced sequences, then search prefixes, bounding each unfinished suffix by granting adaptive choice of the remaining sensors. The deadline bounds the depth because production needs one action.

[Tests](../tests/mechanism/test_panel_exact.py) replay the selected plans on the scalar hardware for all thirty conditions and check the first-action values against the independent primitive-action solver at budgets three and four. [Generator tests](../tests/mechanism/test_panel.py) cover reset and episode boundaries, unobservable rules, complete readout identifiability and solution witnesses.

## M4 · do the existing learners take advantage of the experiments?

For each cell train 16 independent policies, seeds 101–116, 4,000 PPO updates of 128 trials each, retaining the final update. The only reward is one point for success. Every test uses the same canonical three-label path. The observation includes previous feedback and the current instrument display. A feedforward agent can therefore use public state to remember things. The learner studies measure difficulty and shortcuts. No model selection or algorithm search.

| Training | Greedy evaluation | MLP | GRU | GRU with memory cleared each step |
|---|---|---:|---:|---:|
| Clean, 8 actions | Clean, 8 | 63.3% | 74.2% | 29.7% |
| Mixed, 9 | Mixed, 9 | 42.3% | 45.9% | 18.3% |
| Mixed, 9 | Mixed, 3 | 14.6% | 1.4% | 3.9% |
| Mixed, variable | Mixed, 3 | 29.1% | 34.4% | 30.1% |
| Mixed, variable | Mixed, 9 | 29.1% | 34.7% | 32.2% |
| Mixed, even only | Mixed, 9, all assignments | 41.0% | 42.2% | 21.7% |

The models learned enough to exceed the blind 25% baseline on their main budgets. No fitted policy beat the fixed-test ceiling there. On mixed at nine actions, GRU success was 45.9% (approximate 95% t interval 44.6–47.2 across training seeds). Erasing the recurrent state reduced success by 27.6 points (17.7–37.5). Interrupting a trained network can hurt for several reasons. The smaller difference from the intact MLP and the exact fixed score of 70.3% argue for caution about interpreting erasure as evidence of purposeful experimentation.

**How did they use extra time?** Training with a uniform mix of three, five, seven and nine actions let every GRU attain the three-step optimum. At nine actions the same policies averaged just 1.2 readings, achieving almost the same score. The fixed nine-step GRUs took 2.8 readings on average and performed very poorly on an unfamiliar three-step deadline. This is a useful diagnostic for a habitual short script.

**Did decisions track the value of a probe?** Force an initial AB reading and evaluate the next action. One of 16 nine-step GRUs changed from SET X=1 at three actions to READ BC at five after a dark result, the optimal pair of choices. None of the 16 varied-budget GRUs did so. At seven actions three varied-budget GRUs chose BC after a dark response and another action after a bright one, but none chose the best alternative, SET X=1. The forced history was only naturally reached by eight of these 16 varied-budget policies. Under ordinary nine-action conditions eight of 16 fixed-budget GRUs and twelve of 16 MLPs would change their next action between the two forced readings. Reacting to feedback is easier to show than choosing a useful experiment.

**Transfer.** When only even parity was seen in training, the GRU scored 57.8% on familiar assignments and 26.6% on odd ones. With full training support those same subsets already differed (51.2% and 40.6%). The withheld set contains familiar individual factors, with a different joint distribution. The raw generalization gap includes unequal difficulty.

[Training curves](../results/adaptation/learning/curve.csv) · [Paired greedy results](../results/adaptation/learning/rows.csv) · [Recompute](../mechanism/panel/README.md). CPU run 49m05s, 268,496,097 actions, zero resets, 964 MiB peak process RSS, one process, some diagnostics concurrent. Every greedy trajectory, including memory erasure, replayed against the scalar specification. These finite training supports are exposed development cases.

## M5 · how far does the evidence have to travel?

Consider an agent that knows the entire truth table of every instrument touching either requested label. Give it all of this information for free. Let it pick the best possible output. How often can it succeed if it never investigates a more distant instrument?

| Labels in a tree | Default mixed | Exactly two absolute references | Exactly one absolute reference |
|---:|---:|---:|---:|
| 3 | 100% | 100% | 100% |
| 6 | 87.9% | 76.7% | 62.9% |
| 8 | 85.5% | 64.4% | 52.5% |
| 12 | 84.2% | 51.7% | 42.8% |
| 24 | 82.5% | 38.4% | 33.9% |

In a connected set of readings, an AND or OR truth table pins down two absolute settings. An XOR truth table says only whether the preferred bits agree. A component containing only XOR sensors leaves two equally likely explanations related by flipping every setting in that component. A target that depends on one such component can be guessed with probability 1/2. With two separate ambiguous components it is 1/4. The [calculation](../mechanism/panel/locality.py) averages these probabilities exactly over hidden gate assignments for each sampled graph. A separate [brute-force test](../tests/mechanism/test_local_ceiling.py) counts identical local tables.

The default eight-label tree allows high local accuracy. With one hidden AND or OR the ceiling drops by 33.0 points (paired approximate 95% interval 32.1 to 33.9). Expanding visibility by one more edge raises that ceiling to 88.0%. Adding seven chords instead raises the first-neighborhood ceiling to 69.4%. This is why the **number of absolute references** is a useful difficulty control. It changes what has to be inferred without changing public wiring, operations available to the agent or reward.

These are single-order, IID ceilings with zero resets. They describe the information available to a restricted observer, without charging for its experiments. They do not measure an agent's performance under a real deadline. [512 paired development layouts per condition](../results/adaptation/structure/layouts.csv) · [all sizes, graph densities and radii](../results/adaptation/structure/ceilings.csv).

## M6 · can a fixed script explain a high score on a longer problem?

Put the labels on a path, make the first and last the production order, and place a single hidden AND or OR among XOR instruments. Knowing only one end does not settle what to do at the other. We exhaustively varied edge directions, hidden settings, the position and type of the absolute reference, and all deadlines from three through four times the number of instruments plus six. These are deliberately constructed long-range tasks. Their frequency under the random tree generator is a separate question.

| Labels | Actions | Simple sweep | Skip predictable | Greedy | Best fixed tests | Sweep then adaptive |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 9 | 44.8% | 49.0% | 59.4% | 58.3% | 60.4% |
| 5 | 12 | 44.3% | 60.0% | 65.8% | 66.4% | 72.3% |
| 6 | 15 | 48.1% | 68.1% | 68.9% | 70.8% | 77.3% |
| 4 | 14 | 89.1% | 89.1% | 81.8% | 89.1% | 99.2% |
| 5 | 17 | 88.3% | 88.3% | 79.7% | 88.3% | 99.2% |
| 6 | 20 | 87.4% | 87.4% | 81.7% | 87.4% | 98.4% |
| 6 | 21 | 89.2% | 89.2% | 83.7% | 90.0% | 100% |

The first three rows use the planned comparison of three actions per sensor. The next three display the largest mean gaps found in the sweep for each size. Each percentage averages exactly over all hidden alternatives and public orientations. Six labels give 640 hidden systems for each of 32 orientations. Sweep then adaptive reads each sensor at 00 and optimally chooses its remaining experiments given those readings. This provides a **lower bound** on the best adaptive policy. Because all later experiments can depend on the readings, it can also stop and deliver. At 20 actions on six labels this attainable strategy beats the best fixed experiment list by 11.0 points on average, with gaps of 10.6 to 11.3 points on individual orientations. The same advantage is smaller at 15 actions. A simple greedy policy is weaker than a good fixed list at many deadlines.

### Checking the fixed ceiling

A fixed list specifies the physical instrument and both dial values at each reading. All evidence may influence the decision to stop and which final settings to choose. No resets. The original relaxed bound granted a free move to the guessed answer and charged one production trigger. For each subset of distinct tests, count the most common correct answer in every group with identical readings, then charge the shortest dial route visiting those tests. At 20 actions this bound was 90.6%, a gap of only 7.8 points. Our initial ten-point check therefore failed.

A subsequent check tightened the bound. A final reading leaving just one step cannot help. Production at the current dials is the only remaining way to win, and skipping that reading already allows it. Requiring at least two actions after the last useful reading lowers the bound to 87.8%. To get the exact result, observe that with three actions left, every target is still reachable. It is always possible to ignore an extra observation, so no earlier stopping decision can improve on reading up to that point. With precisely two actions left, three targets remain reachable. For each possible last reading on a shortest tour, maximize separately for each prefix history between committing beforehand and taking that reading followed by a feasible delivery. If a shorter route can save even one action, the full-information guess is already attainable. Repetitions and detours add no information.

[All 1,216 orientation and deadline combinations, including original bounds and optimal fixed scripts](../results/adaptation/structure/paths.csv) · [Subset calculation](../mechanism/panel/bounds.py) · [Attainable strategy](../mechanism/panel/continuation.py) · [Tests](../tests/mechanism/test_panel_bounds.py). The exact refinement was made after seeing the initial curves. The tiny fixed values agree with the independent permutation search. The ceiling applies to physical tests. A policy that predetermines sensor identities but chooses dial values using evidence is already outside this class.

[Full scalar replay audit](../results/adaptation/structure/replay.csv). Both the optimal fixed list and the post-sweep adaptive reference were executed through the public interface on every latent system, orientation and budget. All 1,216 pairs of counts matched. The check covered 1,171,456 trajectories and 14,247,735 paid actions in 26m32s on one CPU process while training ran. The policy caches values only by belief and public layout. It receives no latent index.

## M14 · how often must a plan change?

A stronger shortcut explains almost the entire M6 advantage. On the six-label, twenty-action path, read every sensor at 00. **Once**, after seeing all five responses, select a fixed list of follow-up experiments. Use every reading for stopping and the delivery. Allowing subsequent readings to change the experiment list adds only **30 successes out of 20,480** (0.15 percentage points).

| Six-label actions | Best list chosen at start | One revision after sweep | Free choice after sweep |
|---:|---:|---:|---:|
| 12 | 54.06% | 59.84% | 60.06% |
| 15 | 70.78% | 76.02% | 77.34% |
| 17 | 78.43% | 84.26% | 85.84% |
| 20 | 87.40% | 98.30% | 98.45% |
| 21 | 90.00% | 100% | 100% |

Both post-sweep strategies pay for the same initial tests. For each of the 32 public orientations and each possible sweep result we applied the exact M6 fixed-list method to the remaining hypotheses. Known 00 readings need never be repeated. The twenty-action lists were also replayed through the scalar environment, with 350,760 actions and exactly 20,132 successes. The lists are chosen from the **public** observation history. The control still needs substantial inference to choose and interpret them.

Even the largest extra gain after the initial sweep across the four-, five- and six-label curves is only 2.15 points (five labels, 14 actions). The planned five-point test failed. The matched prefix isolates the value of revising the list again. A stronger initial strategy could use different first tests. This is a counterexample to treating high long-path reward as evidence of repeated hypothesis revision.

[Every orientation and deadline](../results/adaptation/structure/two_stage.csv) · [Executable lists for six labels at twenty steps](../results/adaptation/structure/lists.csv) · [Computation and replay](../mechanism/panel/twostage.py).

## M15 · changing the mix of instruments

Vary the number of hidden absolute references (AND or OR) on the same path. Every other sensor is XOR. Keep the 00 sweep, endpoints, deadline and reward fixed. At the planned 14, 17 and 20 actions on four, five and six labels, **none** of the eight additional conditions gained even one percentage point from repeated revision. The test for a five-point gain failed. On six labels with two references the scores at 20 actions were 99.73% and 100%.

Shorter deadlines give an informative lead. On the six-label, two-reference task, each row covers 32 orientations and all 2,560 hidden assignments per orientation.

| Actions | One revision after sweep | Free choice after sweep | Extra percentage points |
|---:|---:|---:|---:|
| 12 | 58.77% | 62.19% | 3.43 |
| 13 | 65.02% | 71.06% | 6.05 |
| 14 | 71.05% | 79.30% | 8.25 |
| 15 | 76.91% | 85.62% | 8.71 |
| 16 | 83.00% | 91.52% | 8.52 |
| 17 | 90.30% | 95.89% | 5.58 |
| 18 | 95.22% | 98.36% | 3.14 |

This is an **exploratory** band selected after looking at the curves. The benefit at 15 actions with one reference was only 1.33 points. The comparison holds the first five measurements fixed. It cannot rule out a better two-stage approach with another initial set. [All 1,944 orientation and budget rows](../results/adaptation/structure/depth.csv) · [Timings](../results/adaptation/structure/depth_runtime.csv) · [Code](../mechanism/panel/depth.py). One process, 40m38s, 73 MiB peak RSS.

## M16 · a harder test of experiment selection

**Try [the six-label, 15-action preset](../configs/panel/path_6x15.toml)** or run `python -m mechanism.panel.demo --long`. This is the strongest small case found in development for checking whether the next experiment depends on feedback. Its selection was informed by M15. It remains exposed.

| Strategy | Successes out of 81,920 | Success rate | Mean readings |
|---|---:|---:|---:|
| Blind delivery | 20,480 | 25.00% | 0 |
| Best fixed list for each layout | 55,552 | 67.81% | 10.08 |
| One new list after reading every instrument at 00 | 63,008 | 76.91% | 9.95 |
| Free experimental choices after the same sweep | 70,140 | 85.62% | 10.05 |

A decision tree with a fixed first sweep beats **every fixed list of physical tests** by at least 17.81 points on average. Its advantage ranges from 16.60 to 18.67 points across the 32 orientations. The last two methods choose roughly the same number of readings, and give an 8.71-point contrast for repeated revision after a common prefix. This comparison does not bound all possible two-stage strategies. A simpler adaptive method is much weaker. Skipping predictable readings scores 62.40% and greedy acquisition 68.76%. Both trail the best fixed list at 16 actions.

### An example where the next instrument changes

Take an all-forward path with order AF. At 00 the readings on AB, BC, CD, DE, EF are 1, 1, 0, 0, 0. Of 2,560 possible hidden systems, 88 remain. Change X to one, read CD again and see it light. Change Y to one. The ninth action reads EF at 11. There are now six actions left.

| EF result | Systems left | Best delivery without another reading | Read AB at 11 | Change Y and read DE at 10 |
|---|---:|---:|---:|---:|
| Dark | 52 | 16 | **39** | 25 |
| Lit | 16 | 10 | 14 | **16** |

Entries are achievable wins with optimal play after the indicated choice. An EF light makes paying for a dial change worthwhile. This history occurs on 68 of the 2,560 systems for this orientation and reference policy. The [worked pair](../mechanism/panel/demo.py) illustrates the two branches. Both finish successfully, with different final deliveries. Neither world is revealed to the policy.

The fixed optimum uses the M6 proof with two absolute instruments and the full 15-action budget. We also replayed all three reference strategies through the scalar environment, 245,760 trajectories and 3,471,762 paid steps. All scores matched. Fixed enumeration took 32m14s and scalar verification 38m05s, one CPU process each, overlapping other studies. [All fixed bounds and scripts](../results/adaptation/frontier/bounds.csv) · [Paired masks, readings and costs](../results/adaptation/frontier/replay.csv) · [Replay timing](../results/adaptation/frontier/timing.csv) · [Reproduction](../mechanism/panel/README.md#strong-controls-on-the-shorter-six-label-path).

## M19 · can the task be solved by concentrating on the two ends?

In the six-label, 15-action task, allow an optimal controller to use all instruments **except CD**, the one in the middle. It can select experiments adaptively from step one, with all 15 actions available. It still knows there are two absolute references and that one of them may be CD. It achieves **69.01%**. The unrestricted post-sweep reference achieves **85.62%**, a 16.61-point advantage ranging from 15.51 to 17.42 points over orientations.

There is a short explanation for the ceiling. Removing CD separates ABC from DEF. Among ten equally likely ways to place two absolute references, only four put one in each visible half. For the other six placements, one side has only XOR measurements. Flipping all three preferred bits in that half changes the required delivery and leaves every observable instrument reading unchanged. A blind guess for that endpoint is correct half the time. Even with **all remaining truth tables for free**, the best success rate is 4/10 + 6/10 × 1/2 = **70%**. This assumes IID calibrations, one order, zero resets and no other source of information.

| Actions | Best without CD | Adaptive after full sweep |
|---:|---:|---:|
| 10 | 51.30% | 49.24% |
| 12 | 59.00% | 62.19% |
| 15 | 69.01% | 85.62% |
| 17 | 70.00% | 95.89% |

At short deadlines a required sweep can waste time. The comparison is conservative because only the full controller has to begin with the sweep. The result establishes a ceiling for policies that ignore the middle entirely. Other strategies could use it once, and the calculation makes no claim about neural representations.

The restricted recurrence branches on every useful measurement and every reachable final guess. All 16 orientations of accessible edges were enumerated. Changing the missing edge's direction cannot change a permitted sensor reading or delivery. All 40,960 restricted paths at 15 actions replayed in the scalar model (578,155 actions). One process, 34m49s, 1.43 GiB peak RSS. [All counts and times](../results/adaptation/frontier/middle.csv) · [Calculation](../mechanism/panel/middle.py).

## M21 · what did the learner actually find out?

On the [15-action preset](../configs/panel/path_6x15.toml), the GRU achieved **26.89%** on 1,024 IID draws. The fit margin is ±3.85 percentage points, the draw margin ±1.64. Blind guessing gives 25%. Erasing memory at every action reduced success to 10.05%. Losing memory can disrupt the mechanics of acting. The large drop by itself says little about the value of the information collected.

| Same 1,024 systems | Win rate | GRU minus comparison in percentage points | Fit margin | Draw margin |
|---|---:|---:|---:|---:|
| Erase every step | 10.05% | +16.85 | 7.62 | 1.14 |
| Best fixed list for each layout | 68.75% | −41.86 | 3.85 | 3.12 |
| One revision after sweep | 78.03% | −51.14 | 3.85 | 2.86 |
| Adaptive after sweep | 86.13% | −59.24 | 3.85 | 2.58 |

These are matched samples from the exposed M16 population. Margins are approximate 95% half-widths across eight paired fits (t) or across draws after averaging fits (normal). The fitted policy clears the five-point erasure criterion and misses the ten-point improvement over blind. The three analytical controls use the exact M16 decisions, with their recorded wins indexed at the same sampled systems.

### Is the failure in collecting or using information?

For each public trajectory count all hidden explanations still possible just after the final reading. Do not use the success signal. The share agreeing with the actual guess estimates its success probability conditional on the readings. The largest share for any still reachable delivery gives the best chance if a perfect decoder takes over. Allow free final dial changes for a further diagnostic of the information content alone.

| Policy | Mean readings | Already predictable | Trials reading CD | Chosen answer | Best feasible answer | Best with free final moves |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 3.48 | 1.81 | 5.77% | 27.95% | 29.93% | 31.76% |
| Greedy information control | 9.21 | 0 | 100% | 68.38% | 68.38% | 69.02% |

Six of eight fits never read the middle instrument in evaluation. The other two did so in 4.8% and 41.4% of trials. Every GRU trajectory contained a reading, yet 52% of all those readings had outcomes already determined by earlier ones. Even granting free final moves, the information collected supports just 31.76% (fit margin 1.57 points, draw margin 0.12). Changing how the last answer is decoded cannot close the gap. This comparison permits no additional measurements. The chosen-answer probabilities and the observed win rates differ slightly due to sampling. The control won 68.16% of these draws.

Train with independent new private assignments on each sampled layout, batch 128, PPO updates 4,000, seeds 101–108. Mean sampled training success rose from 24.96% in the first 500 updates to 30.07% in the last 500. Use final greedy policies on seeds 81000–82023. The trace diagnostic was added after looking at the first fit. All draws and fits retained. Wall time 14m00s on one CPU core with M18 active, 19,170,902 training and 151,697 evaluation actions, no resets, peak process RSS 738 MiB. Every evaluation trace replayed in the scalar model.

[Win masks and training summaries](../results/adaptation/frontier/learning.csv) · [Per-trajectory evidence counts](../results/adaptation/frontier/readout.csv) · [Diagnostic](../mechanism/panel/readout.py) · [Reproduction](../mechanism/panel/README.md#learning-check-on-the-15-action-preset).

## M10 · when does retrying replace probing?

A retry clears the hardware, consumes one action and keeps both the order and hidden rules. It is different from receiving a new order. The optimal retry-only controller uses feedback from failed production attempts but cannot read instruments. The full controller can read even after a failure, and can reset before a failure to restore both dials in one action.

| Actions | Resets | Best without instruments | Best with instruments | Produce first | Read AB first |
|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 32 | 32 | 32 | 25 |
| 6 | 1 | 32 | 42 | 38 | 42 |
| 7 | 2 | 48 | 48 | 48 | 44 |
| 9 | 0 | 16 | 53 | 16 | 53 |
| 9 | 1 | 32 | 59 | 50 | 59 |
| 9 | 2 | 48 | 59 | 55 | 59 |
| 11 | 3 | 64 | 64 | 64 | 64 |

Counts out of 64 mixed systems. The last two columns force only the first action and then allow optimal adaptive play. At four actions with one reset, trying to deliver immediately beats measuring. At six the preference reverses. At nine with one reset, readings are still worth 27/64 or 42.2 points over the best retry strategy. With two resets that falls to 17.2 points. Three resets and eleven actions let a blind script try all four settings. Keep resets disabled for the main acquisition test, and vary their allowance separately to study recovery.

[All reset counts and budgets](../results/adaptation/panel/retry.csv) · [Calculation](../mechanism/panel/retry.py) · [Tests](../tests/mechanism/test_retry.py). The dynamic program adds remaining resets and latch damage to the usual observation history. A wrong production attempt removes the proposed target from the posterior. All calculated wins replay in the scalar model for both controllers.

## M7 · memory across genuinely different goals

One world now has six different orders. Each target pair is absent from the instrument list and appears only once, even under reversal. The objective, hardware and time budget refresh at each order. The hidden system stays the same. A guessed delivery, including a failed one, can itself teach the controller something. Producing the same setting over and over is insufficient.

| Eight labels, one absolute reference | 5 actions | 8 | 12 | 16 | 20 | 24 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed sweep with a persistent cursor | 4.27 | 5.00 | 5.31 | 5.46 | 5.66 | 5.83 |
| Skip predictable readings | 4.32 | 5.16 | 5.40 | 5.62 | 5.83 | 5.90 |
| Greedy experiment selection | 4.81 | 5.28 | 5.58 | 5.66 | 5.78 | 5.86 |
| Same greedy controller, erased between orders | 2.03 | 2.63 | 3.45 | 4.12 | 4.72 | 5.07 |
| Greedy restricted to sensors touching the goal | 4.66 | 4.86 | 5.16 | 5.25 | 5.28 | 5.31 |
| Delivery feedback alone | 2.50 | 2.50 | 2.50 | 2.50 | 2.50 | 2.50 |

Mean total reward out of six over 128 paired development worlds in each column. The controllers know the prior. They eliminate incompatible hypotheses and make the highest-probability feasible delivery. The fixed sweep reads all instruments at 00, then 01, 11 and 10, carrying its place to the next episode. Skip omits measurements with known outcomes. Greedy favors expected immediate improvement in delivery accuracy per action, breaking ties by balance of the possible outcomes per action. The local restriction applies to each new acquisition, with prior evidence retained. All policies pay for every dial change, reading and delivery.

At 12 actions per order the greedy policy earned **2.13 extra points** by retaining knowledge (paired approximate 95% interval 1.86 to 2.41). Both versions solved 59.4% on the first order. They finished at 100% and 53.9% respectively. Yet greedy gained only 0.18 points over skipping predictable readings (0.06 to 0.30), and at 20 actions it trailed that control by 0.05 (−0.14 to +0.05). Even without reading a single instrument, updating from delivery results beats the blind expectation of 1.5. At 12 actions the random legal policy scores 1.02 and the private witness scores six.

This is strong evidence for the value of carrying information into a changed situation. A fairly mechanical sweep gets close to the maximum after several orders. Late success alone is weak evidence that the agent deliberately chose what to learn. [All 18 conditions and paired intervals](../results/adaptation/orders/summary.csv) · [Raw trials](../results/adaptation/orders) · [Controller](../mechanism/panel/prior.py). Seeds 100000–100127, one process, 23.6 seconds with other work running.

## M13 · is it worth learning something for a later order?

Carrying evidence is useful. A stricter question is whether an agent should ever accept a **lower chance of success now** to get that evidence. The answer on the four-label path is yes, but rarely enough to change the average appreciably.

Try an order for AC on the path AB, BC, CD with one absolute reference. Three actions per order. Suppose a first reading of BC at 00 stays dark, leaving 48 possible systems, half the support. With two actions left and no later order, change Y to one and produce 01. This solves 14/48. With two further orders after AC, there are 96 equally likely continuations, including both possible future request sequences. Compare two strategies conditional on the same reading.

| Next action | Current wins | Future wins | Total |
|---|---:|---:|---:|
| Set Y to one and deliver | 28 | 119 | 147 |
| Read CD, then deliver 00 | 20 | 128 | 148 |

The extra experiment costs eight early wins and earns nine later ones. CD is useful even though D is absent from the current goal. This decision occurs with probability 1/6 if a policy always starts AC with BC. Another optimal plan starts with CD. The conditional opportunity alone does not force any particular first action.

### How large is the benefit over all trials?

Compare three **optimal** policies. Plan maximizes total reward, favoring current success on ties. First insists on maximizing immediate success on the first order, with the highest possible trial total subject to that constraint. Each applies the same requirement at every order, granting the best future among tied immediate choices. These controls can remember everything, change their experiments and plan for the future on ties.

| Family | Orders | Actions each | Trials | Plan wins | First | Each | Gain per trial over Each |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | 3 | 3 | 96 | 175 | 175 | 174 | 0.0104 |
| Clean | 3 | 6 | 96 | 262 | 262 | 262 | 0 |
| One reference | 2 | 7 | 576 | 850 | 848 | 848 | 0.0035 |
| One reference | 3 | 3 | 576 | 905 | 899 | 897 | 0.0139 |
| One reference | 3 | 4 | 576 | 1,094 | 1,094 | 1,093 | 0.0017 |
| One reference | 3 | 6 | 576 | 1,362 | 1,362 | 1,362 | 0 |
| One reference | 3 | 7 | 576 | 1,426 | 1,424 | 1,424 | 0.0035 |

These are all positive contrasts and the two M8 training settings. At every other combination of two or three orders and three to nine actions the gap is zero. All 28 miss the 0.05-point development target. The M8 settings are useful for measuring **reuse**. Immediate sacrifice is unnecessary there. A zero gap still allows future knowledge to influence tie breaking.

Exact uniform census of the ordered requests AC, AD and BD without replacement and all compatible latent systems. The solver sums over unseen future requests only at boundaries. Every experiment, failed or successful delivery and final-step reading updates the compatible set. Shortest dial moves suffice between triggers. Waiting without information can be replaced by an attempt at production. The search bounds each decision by its best possible immediate score plus perfect future success. All 28,224 trial replays (308,982 actions) matched the scalar model. A separate primitive-action calculation agreed on short tasks including the 905 vs 897 contrast. These are exposed finite populations. No sampling intervals apply.

[Raw trial masks](../results/adaptation/invest/trials.csv) · [Timings](../results/adaptation/invest/timing.csv) · [Solver](../mechanism/panel/invest.py) · [Tests](../tests/mechanism/test_panel_invest.py).

## M8 · do the learned policies transfer to another request?

Each policy got 4,000 PPO updates of 128 trials with three training passes per batch. Only terminal success earns a reward. Twelve fits per condition and architecture (201–212), all final checkpoints, greedy evaluation. Small paths use the full support in both training and evaluation. Random trees use 512 training trials and 256 evaluation trials with different generator seeds. The question is whether these tasks are learnable under an inexpensive baseline protocol.

| Family | Orders | Agent | Mean score | Erased at boundary | Gain ± fit margin | Mean readings per trial | Success by order |
|---|---:|---|---:|---:|---:|---:|---|
| Clean path | 3 | GRU | 2.188 | 1.663 | .524 ± .167 | 6.78 | .556 .762 .870 |
| Clean path | 3 | MLP | 1.734 | 1.635 | .099 ± .069 | 6.76 | .564 .582 .589 |
| One reference path | 3 | GRU | 1.293 | .755 | .538 ± .040 | 4.70 | .251 .405 .636 |
| One reference path | 3 | MLP | .930 | .778 | .152 ± .023 | 1.77 | .256 .331 .342 |
| Four-label trees | 3 | GRU | .715 | .687 | .028 ± .029 | .24 | .235 .249 .231 |
| Four-label trees | 3 | MLP | .736 | .718 | .019 ± .013 | .28 | .238 .264 .234 |
| Eight-label trees | 6 | GRU | 1.436 | 1.420 | .017 ± .041 | 16.69 | .228 .217 .239 .254 .244 .254 |
| Eight-label trees | 6 | MLP | 1.467 | 1.463 | .004 ± .014 | 1.74 | .222 .231 .251 .249 .251 .264 |

The fit margins are paired 95% t half-widths across seeds. On trees, separate 95% normal half-widths over paired evaluation draws after averaging fits are .043, .025, .040 and .015 in table order. Clearing removes memory and the most recent transition when the next order starts. Even the feedforward policy can be affected by losing that transition.

- **Both path GRUs** exceed the development criteria of .10 per order above blind guessing (.25) and .05 per order from retaining feedback. Reversing the public label IDs without changing any required physical actions reduces the clean GRU to 1.414 and the one-reference GRU to .943. The MLPs fall to 1.307 and .815. The drops expose dependence on a familiar encoding.
- **Neither architecture clears both thresholds on fresh trees.** In the last 500 training updates the GRU averaged 2.155/3 and 3.565/6 on the two tree sizes. The MLP averaged 1.576/3 and 3.947/6. Those are sampled training actions on familiar trials. The table uses greedy actions on different trials. The eight-label GRU takes many readings and still scores close to blind guessing.
- A public controller that updates only from deliveries scores 1.042/3 on both paths, .973/3 on small trees and 2.340/6 on large trees. Relative to this control, the GRU gains 1.146 and .251 on paths, then loses .258 and .904 on trees. The respective fit margins are .088, .035, .020 and .045. The additional tree draw margins are .118 and .172. Greedy analytical probing scores 2.729, 2.259, 2.246 and 5.570 respectively. The information is useful even in the conditions the learners failed.

[96 training curves](../results/adaptation/transfer/curve.csv) · [Evaluation masks](../results/adaptation/transfer/rows.csv) · [Per-trial controls](../results/adaptation/transfer/controls.csv) · [Recompute](../mechanism/panel/README.md#changed-order-learner-diagnostic). One training process, 190m29s, 631,715,046 paid training steps and 809,528 neural evaluation actions, no physical resets. Peak process RSS 1,016 MiB. Other CPU studies were running. Every evaluation trace replayed through the scalar environment.

## M9 · did an earlier measurement change a decision about a new label?

Use the four-label path and hold the entire second order and machine fixed. Consider only sequences where exactly one label is shared between the first two orders. The other requested label is new. The fourth label is irrelevant to both requests. Intervene on one hidden setting **during the first order only**, then compare what the already-trained policy does on the second order.

| Family and policy | Unchanged | Flip shared | Flip newly needed | Flip irrelevant | Erase at boundary |
|---|---:|---:|---:|---:|---:|
| Clean GRU | 78.8% | 27.7% | 48.6% | 72.7% | 54.9% |
| Clean MLP | 58.2% | 54.0% | 56.4% | 57.3% | 56.0% |
| One reference GRU | 41.9% | 18.0% | 38.7% | 39.7% | 25.1% |
| One reference MLP | 34.4% | 20.6% | 34.6% | 34.6% | 25.7% |

The shared label could be learned directly from delivery. Neither the newly needed label nor the irrelevant one is checked by the first delivery. A flip of either can affect the agent only through readings and their consequences. The clean GRU scored **24.1 points higher after the irrelevant flip than after the novel flip** (paired approximate 95% interval 15.9–32.3 across 12 fits). Even when the last action, reading and reward matched, the pooled difference was 18.5 points across 508 paired episodes. This subset is selected by behavior. With one hidden absolute reference the full contrast was just 0.9 points (−1.0 to +2.8). Those GRUs were much more sensitive to the earlier value of the shared label.

There is also a difference in the information the policies collected. On the clean path an ideal decoder of the GRU's first public history and order identities could predict the novel bit 75.8% of the time. For the one-reference GRU this was 57.0%. The corresponding ceilings using just the last transition and current request were 59.2% and 50.4%. These counts measure available evidence in the complete census, without fitting a predictor. The experiment establishes that earlier instrument information can change later behavior in a useful way. It cannot establish that the policy sought this reading in anticipation of a future request.

### A matched pair from a trained GRU

Seed 201, clean path. The preferred settings ABCD are 1001. First request AD, then BD. In both histories the agent reads AB at 00, sets X to one, reads AB again and fails to deliver AD. Its actions, timing, final reward and final display after the boundary are identical. The **only different reading** is the second AB measurement.

- With B=0 the second AB reading lights. On BD the agent sets Y to one, reads BC and produces 01 successfully.
- With B flipped to one during the first order, the second AB reading stays dark. On the identical BD task, it first reads CD, eventually tries 11 and fails.

This is a selected illustration from [the recorded actions](../results/adaptation/transfer/example.csv), not an independently sampled success. The intervention deliberately breaks stationarity in the first episode. [All 48 fits](../results/adaptation/transfer/history.csv) · [Method](../mechanism/panel/history.py). The unmodified and erased subsets match the original evaluation runs.

Across the clean GRU runs, 76 episode pairs had identical earlier actions and final transitions but at least one different reading between the unmodified and novel-flip histories. The first decision on the next order changed in 12 of these pairs. The unmodified histories produced 39 more second-order successes across all 76. The corresponding counts were 160 changed first decisions and 106 extra wins among 1,480 matched pairs on the harder task. These are selected subsets of overlapping histories. The feedforward policy gave identical second-order behavior in both matched subsets.

## What is fresh about a new seed?

The two small M8 paths and V3 use complete censuses in training and evaluation. For random trees, M8 samples 512 training trials and evaluates on 256 other seeds. V2 uses public analytical strategies. For context we also compare its 1,024 eight-label sampled trials with that same training bank. No raw trial repeats exactly between banks. Counting seeds alone misses these recurrences.

| Evaluation bank | Same indexed bits and operations | Same first layout | Same first system | Same complete layout | Same complete system |
|---|---:|---:|---:|---:|---:|
| M8 four labels, 256 | 256 | 256 | 65 | 251 | 6 |
| M8 eight labels, 256 | 39 | 3 | 0 | 0 | 0 |
| V2 eight labels, 1,024 | 146 | 41 | 0 | 0 | 0 |

Counts of evaluation draws with at least one match in training. The indexed comparison ignores wiring and keeps sensor and label numbering intact. For the other columns, ignore names and sensor indexing and allow a global swap of the two axes. Layouts include the directed instruments and the first or all ordered requests. Systems also require the same calibration on corresponding labels and operation on corresponding instruments. We root a tree at the first X label, mark each vertex with its roles in the requests, sort child subtrees and canonicalize over axis conventions. This captures the stated symmetries only. Short trajectories can be indistinguishable more often.

The four-label random condition checks generalization within a small set of recurring structures. The eight-label condition gives a much stronger test of new wiring, although 219/256 draws reuse the same indexed bit vector as a training trial. V2 first-order enumeration covers every hidden assignment on its sampled layouts, so zero sampled full-system matches does not imply disjoint enumerated support. [Audit table](../results/adaptation/transfer/overlap.csv) · [Code](../mechanism/panel/overlap.py) · [Cross-check by enumerating relabelings](../tests/mechanism/test_panel_overlap.py).

## M17 · when the layout identifies the training world

Reevaluate the 48 M8 random-tree checkpoints greedily on the original 512 training trials. Keep the public wiring, goal sequence and deadlines identical. First redraw all private factors independently. Separately complement every preferred bit with sensor types unchanged. In a valid training distribution the initial layout alone should give no clue about the required settings. In a finite bank a distinctive layout can identify a particular answer.

| Task | Model | Original | New rules | All bits flipped | Original minus new | Fit margin | Draw margin |
|---|---|---:|---:|---:|---:|---:|---:|
| Four labels, 3 orders | GRU | 2.192 | .763 | .397 | 1.429 | .086 | .069 |
| Four labels, 3 orders | MLP | 1.600 | .743 | .543 | .856 | .121 | .081 |
| Eight labels, 6 orders | GRU | 3.649 | 1.485 | .740 | 2.164 | .151 | .094 |
| Eight labels, 6 orders | MLP | 3.985 | 1.504 | .708 | 2.481 | .082 | .118 |

All four declines exceed .10 per order. The new-rule scores are close to blind guessing. Complementing the hidden bits makes the familiar answers systematically wrong, and all four policies do worse than blind. Repeating the original fresh-bank evaluation reproduced every M8 mask. This supports a strong dependence on training-specific associations. It does not distinguish exact memorization from interpolation using features of the layout. The same observation space can expose different evidence **after** the first action.

The paired margins are approximate 95% half-widths, separately across 12 fits and across training trials. The latter describe variability within the fitted bank. They are not out-of-sample guarantees. No retraining. [All masks](../results/adaptation/transfer/bank.csv) · [Intervention](../mechanism/panel/banks.py). One CPU core, 2m21s, 575 MiB peak process RSS, 1,312,545 actions, no resets.

## M18 · redraw the hidden rules on each exposure

Repeat the random-tree GRUs with the same 512 training layouts and evaluation worlds, replacing the private rule assignment on each training draw. Calibrations and gate types still persist through every order in a trial. Keep the same 12 seeds (201–212), 4,000 updates of batch 128, PPO settings, reward and observation space as M8. Use the same greedy evaluation on seeds 82000–82255. M17 motivated this change, so the comparisons are exploratory.

| Tree | M8 frozen bank | New rules each draw | Erased at boundary | Delivery feedback alone | Readings per trial | Success by order with new training |
|---|---:|---:|---:|---:|---:|---|
| Four labels, 3 orders | .715 | .880 | .660 | .973 | 2.08 | .222 .310 .348 |
| Eight labels, 6 orders | 1.436 | 1.554 | 1.392 | 2.340 | 14.48 | .206 .256 .287 .258 .268 .280 |

- **New rules minus frozen bank.** The total gains were .165 (±.022 across fits, ±.110 across draws) and .118 (±.048, ±.143). The second gain is uncertain across new trials.
- **Carrying memory versus erasure.** The gains were .219 (±.021, ±.101) and .161 (±.053, ±.128). Only the smaller task clears .05 per order. Both miss the .10 per order above blind target, with success per order of .293 and .259. The delivery-only reference updates beliefs after each attempt and beats both mean returns.
- **Training behavior.** Average sampled rewards in the first and last 500 updates were .831 to .965 and 1.516 to 1.734. The high training scores on reused full worlds have disappeared. Learning through delivery feedback alone could explain a rise over orders. M20 checks for reliance on the sensors.

Use redraw for experiments on generalization. It prevents a fixed association between a training layout and its answer. It retains a finite bank of layouts and order sequences. The margins are approximate paired 95% half-widths, t across fits and normal across draws after averaging fits. Wall time 93m25s on CPU, concurrent studies, peak process RSS 797 MiB, 248,569,021 training and 219,823 neural evaluation actions, no resets. Every evaluation replayed against the scalar environment.

[Training curves](../results/adaptation/redraw/curve.csv) · [Evaluation masks](../results/adaptation/redraw/rows.csv) · [Matched controls](../results/adaptation/redraw/controls.csv) · [Reproduction](../mechanism/panel/README.md#controlling-memorization-of-training-layouts).

## M20 · do the tree policies use relevant readings?

Supply the readings of an independent hidden system on the same wiring. Keep every delivery requirement unchanged. On the first order the agent has no delivery feedback before committing, so a score drop directly tests the benefit of relevant measurements. Compare the same 256 evaluation worlds for each of the 12 fitted GRUs per condition. In a separate intervention change only first-order readings and look at the second order.

| Training | Labels | First-order gain | Mean gain per order | Second-order gain from correct first-order readings |
|---|---:|---:|---:|---:|
| Frozen bank | 4 | 0.00 (0.00, 0.20) | −0.04 (0.19, 0.18) | −0.03 (0.20, 0.28) |
| Frozen bank | 8 | +0.16 (0.33, 0.33) | +0.08 (0.22, 0.21) | +0.03 (0.27, 0.26) |
| Redraw | 4 | −0.03 (0.07, 0.06) | −0.05 (0.25, 0.37) | −0.13 (0.56, 0.56) |
| Redraw | 8 | +0.13 (0.31, 0.16) | +0.04 (0.21, 0.26) | +0.10 (0.37, 0.33) |

All values in **percentage points** of success. Each entry gives intact minus substituted, with approximate 95% half-widths across fits and trials in parentheses. For mean gain we difference trial totals and divide by order count. No effect approaches the five-point target. The eight-label redraw GRUs took 14.48 measurements per trial. Substitution changed their total reward from 1.554/6 to 1.551/6. Counting measurements or comparing against memory erasure alone would miss this failure.

The test measures net benefit. Actions may still change, and different effects can cancel. After a delivery, the unrelated readings can contradict previous outcomes. The first-only intervention may also change the first delivery itself. All ordinary scores reproduced exactly. One core per run, 81s and 61s respectively, peak process RSS 553 MiB, 374,701 and 386,824 evaluation actions, no resets.

[Original bank masks](../results/adaptation/transfer/instruments.csv) · [Redraw masks](../results/adaptation/redraw/instruments.csv) · [Intervention and analysis](../mechanism/panel/banks.py) · [Commands](../mechanism/panel/README.md#restricting-observations).
