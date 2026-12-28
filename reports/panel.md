# Mechanism Panel · can evidence guide the next experiment?

[Try the demonstration](../mechanism/panel/README.md) · [Data](../results/adaptation/panel) · [Why change the original setting?](diagnostics.md)

The earlier long tasks could be decomposed into independent calibration problems. On a panel the same hidden calibration appears in several instruments. The agent has to produce a combination it cannot read directly. Two dials and a small set of deterministic gates suffice. No navigation or reward for measuring.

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
