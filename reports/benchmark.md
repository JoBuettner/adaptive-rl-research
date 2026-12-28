# Mechanism Panel · when should an agent change its experiment?

**Needs revision before release.** Use the [15-action path](../configs/panel/path_6x15.toml) to measure whether a policy can change what it tests as it learns. Use the [clean four-label task](../mechanism/panel/README.md#try-the-four-label-reuse-test) to measure whether an earlier reading changes behavior on a new goal. Keep the scores separate. A single high return on the longer multi-order task can hide a surprisingly simple strategy.

[Try it](../mechanism/panel/README.md) · [Walk through two worlds](panel.md#an-example-where-the-next-instrument-changes) · [Public validation](panel-results.md) · [Earlier Relay report](relay.md)

## Matched learned baselines

[Phases 1–3](baselines.md) now cover 144 deadline and path conditions, matched fixed and adaptive planners, separate inference and selection controls, and a demonstration lookup test. The 15-action advantage persists across all 32 layouts. Holding out hidden configurations still permits reuse of familiar observation histories.

## Follow-up on deadline pressure

[Memory, experiment choice and memorization](pressure.md) compares matched deadlines, interventions on recurrent state and replacement of the training rules. At nine actions, an optimal controller gains 12.5 percentage points over a fixed list. None of the 20 GRUs tested gains from branching over its own best list with matched stopping and delivery. Keep redraw enabled for studies of generalization.

## The task in one minute

Two dials start at 00. Every label, A through F, secretly prefers zero or one. The instrument AB compares the first dial with A and the second with B. Its hidden gate lights for two matches (AND), at least one match (OR), or exactly one match (XOR). Adjacent instruments share a label. In the 15-action task two of the five instruments are AND or OR, and the rest are XOR. The order asks for **AF**, a pair with no instrument of its own.

To deliver AF, match dial X to A and dial Y to F. The agent can set a dial, read an instrument or deliver. Each choice costs one action. Correct delivery pays one point. All other rewards are zero. With retries disabled, a wrong delivery ends that order. With multiple orders, the equipment and deadline refresh and the goal changes. The hidden system and the agent's memory persist. Score total reward across the trial. A new world starts with a fresh agent. Optional retries are off because [enough retries let the agent try every answer](panel.md#m10--when-does-retrying-replace-probing).

**One reading changes the plan.** Take the all-forward layout. At 00 the readings for AB, BC, CD, DE and EF are 1, 1, 0, 0 and 0. Change X to one, read CD (lit), change Y to one and read EF. Six actions remain.

| EF at 11 | Best next experiment | Why it pays | Eventual delivery in the example |
|---|---|---|---|
| Dark | Read AB here | Wins 39 of 52 possible systems. Moving to 10 for DE wins 25. | 00 |
| Lit | Change Y to zero and read DE | Wins 16 of 16. Staying for AB wins 14. | 01 |

These counts allow optimal continuation. Both experiments cost time and yield no immediate reward. Run `python -m mechanism.panel.demo --long` to see both successful trajectories, including the hidden explanations after delivery.

## What the evidence supports

![Success at 8 to 20 actions. At 15, adaptive experimentation after a sweep reaches 85.62%, one revision 76.91%, optimal without the middle instrument 69.01%, and best fixed 67.81%.](panel-path.svg)

The chart covers every orientation and hidden assignment for the six-label path with two absolute instruments. Each fixed list specifies the sensor **and dial settings** in advance for that public layout. It can stop early and interpret every reading perfectly. The two methods labeled “after sweep” first read all five sensors at 00. One picks a new list once. The other can choose again after each reading. The deadline was selected during development. These exact finite counts have no sampling uncertainty. [Rebuild the figure](../tools/plot_panel.py).

| Research question | Evidence | Important limit |
|---|---|---|
| Must evidence travel beyond the goal? | Even **free** truth tables for all instruments except CD cap success at 70%. A paid full-panel strategy reaches 85.62%. [Reason and replay](panel.md#m19--can-the-task-be-solved-by-concentrating-on-the-two-ends) | Exceeding 70% in expectation requires using the middle in some cases. It cannot identify an internal reasoning process. |
| Does planning the order of experiments help? | At 15 actions greedy acquisition reaches 68.76%. Planning after a compulsory sweep reaches 85.62%. On the [tiny task](panel.md#when-is-a-measurement-worth-an-action), a reading after dark AB beats the best alternative by 2/32 with four actions left and loses by 6/32 with two. | The larger plans also change the first tests. Dial movement and remaining time constrain what can be done. |
| Does the next experiment depend on feedback? | The [15-action comparison](panel.md#m16--a-harder-test-of-experiment-selection) gains 17.81 percentage points over the best fixed list and 8.71 over a single revision after the same sweep. | A different first batch may allow a better single revision. At 20 actions with **one** absolute instrument, a single revision already wins 98.30%. |
| Does retained knowledge help on changed goals? | [V2](panel-results.md) finds 5.58/6 with memory and 3.54 after erasure, a paired gain of 2.03 [1.93, 2.13] across 1,024 worlds. | A fixed sweep already earns 5.29. The gain from sacrificing an immediate win for later knowledge is [under .014 per trial](panel.md#m13--is-it-worth-learning-something-for-a-later-order) on the small tasks checked. |
| Does a learned policy use earlier evidence? | In [V3](panel-results.md#v3--which-earlier-evidence-changes-behavior), changing earlier information about a newly needed label hurt the recurrent policy (GRU) on the clean task by 19.24 points [14.64, 23.84] relative to an irrelevant change. | On the harder path the effect was −0.21 [−2.62, 2.19]. The 16-fit replication tests use of evidence on familiar structures. It leaves the motivation for collecting it open. |
| Does the advantage hold on fresh layouts? | On [384 new eight-label trees](panel-results.md#v4--a-stronger-fixed-control-changes-the-interpretation), greedy scored 58.53%, the best fixed list 60.11%, and adaptive continuation 64.74%. | The 4.63-point advantage [4.50, 4.75] missed the planned five. These are analytical references. The [even-to-odd split](panel.md#m4--do-the-existing-learners-take-advantage-of-the-experiments) also exposed poor learned transfer. |

Intervals are approximate 95% paired intervals across worlds or fits as indicated. [V2 and V3](panel-validation.md) and [V4](fixed-validation.md) were specified before evaluation. The [development studies](panel.md) include exploratory diagnostics and failed comparisons. All these cases are public. The private test remains unused.

## Where the benchmark still fails

**A familiar layout can stand in for its answer.** On eight-label trees the GRU scored 3.65/6 on its training bank. Changing the private rules while keeping layouts fixed cut that to 1.48. Use [fresh hidden assignments](../mechanism/panel/README.md#controlling-memorization-of-training-layouts) on every exposure. Even then, [replacing all readings with unrelated ones](panel.md#m20--do-the-tree-policies-use-relevant-readings) changed the mean evaluation score only from 1.554 to 1.551. These agents can benefit from previous delivery outcomes without making useful measurements.

**The 15-action task is hard for the baseline.** The GRU averaged 26.89% with eight fits. An ideal decoder given its readings and free final dial changes could average only 31.76%. Six fits never touched CD in evaluation. [The trace check](panel.md#is-the-failure-in-collecting-or-using-information) locates much of the failure in the information gathered. It also shows why the analytical advantage cannot be reported as a learned advantage.

The most useful next check is to vary the **initial** experiments allowed before the single revision on the 15-action task. If that closes most of the gap, label this a test of one informed choice. Then check the chosen comparison on fresh layouts with independently drawn hidden rules. Keep the controls, reward and training budget fixed. No evidence yet establishes that a strong learned policy is necessary.

## Why another environment?

[Symbolic Alchemy](alchemy.md) offers richer resource planning and chemistry. In the earlier experiment, retaining experience helped and targeted probing had an inconclusive benefit. [CausalVerse](probes.md) is a useful direct comparison for interventions. [XLand-MiniGrid](https://github.com/dunnolab/xland-minigrid) adds spatial control and longer production chains. Panel isolates the decision to run a particular experiment, charges for physical preparation, and gives small cases with exact limits on what fixed experimentation can achieve. This also addresses the [local shortcut](diagnostics.md) in the original Mechanism stages. The code builds on this repository's simulator. No speed or novelty claim relative to those environments.

## Reproduce

From the repository root on Linux with uv, run the following. The quick evaluation's fixed sweep is a simple control. The stronger fixed optimum in the chart takes a separate [enumeration](../mechanism/panel/README.md#strong-controls-on-the-shorter-six-label-path).

```bash
./mechanism/setup.sh
source .venv/bin/activate
python -m mechanism.panel.demo --long
python -m mechanism.panel.evaluate
python -m mechanism.panel.viewer > lab.html
python -m pytest -q tests
```

[Measured CPU cost](panel-cost.md) for one training and evaluation process with four CPU equivalents was 72 seconds on the six-label task at 4,000 updates. On the six-order task it was 186 seconds at 2,000 updates and 374 seconds at 4,000. The simulator alone ran at 1.41–2.40 million legal actions per second across configurations. GPU support is unverified. Full repeated-seed evidence takes hours.

[Environment and agent interface](../mechanism/panel/README.md) · [Data index and checksums](../results/adaptation) · [Decisions](../DECISIONS.md) · [Journal](../RESEARCH_JOURNAL.md)
