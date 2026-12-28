# Mechanism Panel

Two dials, several instruments and one public order at a time. The instruments measure combinations of unknown calibrations. The particular combination the order asks for has **no instrument**. Run `python -m mechanism.panel.demo` from the repository root after [setup](../README.md). [What the evidence shows](../../reports/panel.md).

## Rules

Each label has a hidden preferred bit for the entire world. The public edge AB means the instrument compares X with A and Y with B, in that order. The result is a single bit. In the clean family every instrument applies AND to those two comparisons. In mixed, each has its own fixed hidden AND, OR or XOR. XOR lights when exactly one match holds. The hardware starts at zero. An untouched dark sensor has not been measured.

To deliver AC, set X to A's bit and Y to C's bit, then trigger the production latch. A correct attempt finishes the episode and pays one. No other reward. Each legal action costs one step, even a redundant SET. With S sensors the hardware consists of two inputs, S gates and a final latch.

| Operation | Integer ID | Effect |
|---|---:|---|
| SET X to b | b | Change the first dial |
| SET Y to b | 3+b | Change the second dial |
| READ sensor j | 3(2+j)+2 | Trigger gate j, zero-based |
| PRODUCE | 3(2+S)+2 | Trigger the fragile output |
| RESET | 3(3+S) | If available, clear all hardware and spend a reset |

Only the public mask entries are legal. A failed production damages the latch. A reset restores it but consumes time and keeps the same order. With no reset left, an irreversible failure ends the episode immediately. Episode boundaries also occur on success and timeout. Agents receive the last action, its reading if any and reward, even when the last step triggered a new episode. A new episode refreshes time, resets and hardware and reveals a **different order**. The labels, graph, sensor operations and agent memory persist. At a new trial refresh all of them, including any adapted policy state. There is no transition noise.

Score the sum of rewards per trial, with a maximum equal to the number of episodes. Keep horizons, reset allowances and numbers of episodes separate. The one-order case measures within-episode adaptation. For multiple orders, also report each episode separately and intervene on memory. Physical reset is a retry within one episode.

## Python API

```python
from mechanism.panel.core import Config, generate, initialize, observe, step

trial = generate(Config(labels=6, horizon=9, episodes=4, mixed=True), seed=12)
state = initialize(trial)
while not state.done:
    public = observe(trial, state)
    action = next(i for i, ok in enumerate(public.machine.mask) if ok)  # legal smoke action
    state, reward, episode_end, done = step(trial, state, action)
```

Pass only the observation to the agent. Trial contains private rules, future orders and witnesses. Agents may know the family and distribution. The scalar simulator raises on invalid actions. `mechanism.panel.play.play` accepts a policy generator taking the first observation and receiving each following observation via send.

The generator shuffles label IDs, joins each later label to a uniformly chosen earlier label, then adds a configurable number of distinct extra edges. It draws orders without replacement from the remaining unordered pairs. Edges and orders have random orientations. This is a random recursive tree with optional chords. It is not uniform over graphs. The canonical diagnostic always has edges AB, BC and order AC.

Layout, calibration and operation use separate seeded streams. Bits are IID unless the optional even or odd split conditions the sum of bits. Any proper subset of the bits is uniform in both splits. Operations are uniform conditional on at least one non-XOR. Complete truth tables then identify all calibrations. A unique positive AND row or a unique negative OR row gives absolute settings, and each XOR edge reveals a relative setting. Connectivity propagates this knowledge. The generator also replays one private solution per order. A solution with perfect information need not fit the public information-gathering budget.

## Reproduce the tiny census

```bash
mkdir -p scratch/panel
python -m mechanism.panel.demo --case 8
python -m mechanism.panel.demo --case 2
python -m mechanism.panel.exact > scratch/panel/tiny.csv
python -m mechanism.panel.evidence scratch/panel
python -m pytest -q tests/mechanism/test_panel*.py
```

[Exact win counts and controls](../../results/adaptation/panel). In tiny.csv, script digits encode 4 × sensor + 2 × X + Y. The sensors column stores only the sensor indices. Read both as strings to preserve leading zeroes. The last seven columns force each first action before optimal continuation. In link.csv, case IDs enumerate bit tuples in lexicographic order, then operation pairs in AND, OR, XOR order excluding double XOR. In choice.csv, the first reading is always AB at 00. Every outcome is counted, with no sampling.
