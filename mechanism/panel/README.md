# Mechanism Panel

Two dials, several instruments and one public order at a time. The instruments measure combinations of unknown calibrations. The particular combination the order asks for has **no instrument**. Run `python -m mechanism.panel.demo` from the repository root after [setup](../README.md). [What the evidence shows](../../reports/panel.md).

## Try it yourself

Run `python -m mechanism.panel.viewer > lab.html` from the repository root and open lab.html locally. The file embeds all data and works offline. The game and diagnostic aids are for teaching. Policies have no access to the page, its hidden data, decision values, undo or replay buttons.

1. On the first system press **Read AB** and **Read BC**. The first reading lights and the second stays dark. Fourteen of 64 systems remain possible. The bars count how many of those require each delivery. Try to make all remaining systems agree before you produce.
2. Select **Adaptive plan** and step through the same system. Switch to **Fixed tests** to see which choices have been committed in advance. Even this strategy gets to interpret every reading. The bottom chart uses exact success counts for each budget.
3. For an example where a reading loses its value, select **Your actions**, try new systems until **Read AB** at 00 gives zero and open **Which action is worth taking next?** Keep the same reading and set the hypothetical time to four actions. Reading BC can solve 16 of 32 cases, two more than its closest alternative. With two actions left it can solve just five. Changing X to one and delivering solves eleven. This slider affects the analysis only.
4. Open **Transfer replay** and watch the third and fifth actions. Both histories include the same failed delivery, followed by a fresh order. A single earlier reading distinguishes them. This [selected example](../../results/adaptation/transfer/example.csv) illustrates a measured effect. It cannot establish how often it happens.

5. Open **Longer task**. At step nine, the same EF test gives different readings. Compare the number of cases each proposed next test can solve, including the cost of changing the dials. Run `python -m mechanism.panel.demo --long` to print the same pair.

The browser independently solves the small single-order problem by branching on primitive actions. If Node.js is available, the optional test in test_panel_viewer.py checks its optimal counts against the Python solver for all compatible sets, dials and deadlines. Node.js is unnecessary for normal use.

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

## Run a paired experiment

After setup, these commands take seconds on CPU. Add `--out scratch/paired.csv` to save a new file with each world's score, per-order outcomes, readings, resets and physical steps. Set `--trials`, `--start` and `--split iid|even|odd` for a different public sample. The defaults use 128 development worlds starting at 500000. Keep private evaluation seeds separate.

```bash
python -m mechanism.panel.evaluate
python -m mechanism.panel.evaluate --config configs/panel/transfer.toml
```

The first command runs the six-label, 15-action task. The second runs six different requests in each eight-label world. Columns give the total score per world, resources consumed, the paired difference from a simple fixed sweep with an approximate 95% normal margin across independent worlds, and success by order.

- **none** learns only from deliveries. **fixed** runs one standard sweep, choosing when to stop. It is weaker than the exact fixed-list ceiling used in the studies.
- **skip** skips predictable measurements. **greedy** targets information using expected delivery improvement per action. **fresh** is the same controller with no carryover from earlier orders.
- The controls use a public IID prior, including when evaluated on a parity subset. These exact-inference controls assume zero retries. Custom policies may use other configurations.

Use the same runner with your own policy. Create a fresh generator for each world. The argument to the generator and every value returned by `yield` are public observations. Give stochastic policies their own random stream. Clear all private policy state on each new invocation.

```python
from mechanism.panel.core import Config
from mechanism.panel.evaluate import evaluate, references, summary
from mechanism.types import trigger

def always_deliver(obs):
    while True:
        obs = yield trigger(2 + len(obs.edges))

config = Config(8, 12, 6, mixed=True, anchors=1)
policies = {**references(config), "immediate": always_deliver}
rows = list(evaluate(config, range(500000, 500128), policies))
for item in summary(rows, baseline="fixed"):
    print(item["policy"], item["score"], item["per_order"])
```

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

## Timing

[CPU results, costs and GPU setup](../../reports/panel-cost.md).
Run `python -m mechanism.panel.benchmark` for synchronized generation, packing, compilation and sustained simulation measurements. For the full learning loop use `python -m mechanism.panel.benchmark --fits scratch/measure` with an empty destination. This launches four separate training processes in sequence and includes startup, compilation, saving and evaluation. Use `--smoke` on either command for wiring checks. The optional `--device gpu` requires a compatible JAX installation. No GPU timings have been measured.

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

## Batched simulation and baseline training

Use the existing [JAX setup](../README.md) and activate the environment. The following commands run a short CPU training experiment, evaluate a saved checkpoint and continue training with the optimizer and random state restored. Use fresh output directories.

```bash
python -m mechanism.panel.run --config configs/panel/path.toml --updates 500 --out scratch/path
python -m mechanism.panel.run --resume scratch/path --updates 0 --memory erase --out scratch/path-erased
python -m mechanism.panel.run --resume scratch/path --updates 500 --out scratch/path-continued
python -m mechanism.panel.run --config configs/panel/orders.toml --updates 100 --batch 32 --out scratch/orders
```

Use `--agent mlp` for the feedforward comparison. Defaults are the original 32-unit GRU, 128 trials per batch, seed 101. The policy samples from legal actions and observes dial and gate states, damage, previous action, last reading, reward, remaining steps and resets, episode counts and one-hot public pairs. It receives no future orders. Every trial starts at zero recurrent state. Training carries memory through physical resets and episode changes and uses undiscounted return to go across all remaining episodes. No auxiliary objectives or shaping. Evaluation uses greedy actions. `--memory episode` clears recurrent state and boundary feedback for a new order. `reset` clears recurrent state after a physical reset. `erase` clears it at every step, preserving public observations. Select the same memory setting for a matched evaluation from a checkpoint. Only evaluation changes.

For zero-reset canonical paths the training and evaluation banks cover all settings, subject to `--split even` and `--eval-split odd` when requested. Other configurations sample 512 training trials (80000–80511) and evaluate on fresh development seeds starting at 81000 (128 by default). These ranges concern layouts as well as mechanisms. They do not guarantee disjoint latent assignments. Inspect settings.json for the training configuration and report.json for timing, transitions and per-episode returns. traces.json preserves actions and scores. The runner checks each trajectory against the scalar implementation.

Use `--device gpu` with a compatible installation to require GPU execution. The batched simulator in device.py exposes pack, init_batch, observe_batch and step_batch. Keep sensor and episode counts fixed per batch. Invalid or completed lanes freeze for JIT padding. Check masks before acting. The scalar simulator remains authoritative.

### Compare fixed and adaptive experiment selection

[Study report](../../reports/baselines.md) · [Data, estimators and complete rebuild](../../results/baselines/README.md)

Render the offline comparison, inspect the contrasts and run a matched pair from the repository root.

```bash
python -m mechanism.panel.baseline_view > selection-lab.html
python -m mechanism.panel.baseline_results
python -m mechanism.panel.fit_matched --out scratch/pair --arms fixed adaptive --seeds 501
```

Try a fitted controller on the scalar hardware. Both use the same observation interface and count every dial change, read and delivery. A fresh policy generator starts each trial.

```python
from pathlib import Path
from mechanism.panel.core import Config, generate
from mechanism.panel.fit_matched import actor
from mechanism.panel.play import describe, play

c = Config(6, 15, mixed=True, anchors=2, topology="path")
trial = generate(c, 314159)
for name in ("fixed", "adaptive"):
    policy = actor(Path("scratch/pair") / f"{name}-501")
    for e in play(trial, policy):
        print(name, e.steps_left, describe(trial.edges, e.action), e.reading, e.reward)
```

The matched controls specialize in this path preset. Keep training and evaluation splits separate when reporting generalization. The example seed above only illustrates usage. The complete comparison withholds the same 512 hidden assignments across all 32 layouts. Use `lessons.partition()` and `lessons.trial()` for those exact indices.

### Vary the deadline and inspect a policy

Run paired deadlines without training, or score one or more trained Panel checkpoints. Use an empty output directory per invocation. Both suites use one order, zero resets and the usual binary delivery reward. See [results and interpretation](../../reports/pressure.md).

```bash
python -m mechanism.panel.pressure --out scratch/tiny-reference
python -m mechanism.panel.run --config configs/panel/path.toml \
    --deadlines 5 7 9 14 --seed 401 --updates 4000 --out scratch/401
python -m mechanism.panel.pressure --checkpoint scratch/401 --out scratch/tiny-check
python -m mechanism.panel.run --config configs/panel/path_6x15.toml \
    --deadlines 10 15 24 --split redraw --updates 100 --out scratch/path-example
python -m mechanism.panel.pressure --suite path --checkpoint scratch/path-example \
    --start 81000 --samples 128 --out scratch/path-check
```

Training samples uniformly from the cross product of the usual bank and the supplied deadlines. Each order in a trial has the sampled horizon. Short trials finish normally and the remaining scan is masked. Omitting `--deadlines` preserves the old training protocol. The regular training report evaluates at the preset horizon. Resume restores the saved distribution. The evaluator always uses greedy actions and carries memory within a trial. Checkpoint directories must have distinct names (for `carry`, the parent folder supplies the name).

- **tiny** uses the same 64 mixed three-label systems at 5, 7, 9 and 14 actions. **path** uses paired six-label draws at 10, 15 and 24. The path sample count and starting seed affect ordinary evaluation only. The bank check always uses 512 matched public layouts at 15 actions.
- **trials.csv** gives the action sequence and observed score. After the last read, `free` is the success probability of the best answer with free delivery, `feasible` respects remaining time and dial costs, and `chosen` evaluates the actual answer under the public prior. Timeout scores zero. **summary.csv** averages per policy and deadline. Tiny adds an exact audit of action choices and the comparison between each policy's experiment tree and its best individual list.
- With checkpoints, **checkpoints.csv** records identity and training conditions. Tiny adds **interventions.csv** for the forced first reading and overwritten evidence tests. Path adds **familiarity.csv** with win masks for the original bank, fresh hidden rules and unrelated instrument readings. All oracle calculations and memory interventions are confined to evaluation.

To audit a new deterministic public controller, pass a generator like the ones accepted by `play`. For example, this controller always delivers at the default dials.

```python
from mechanism.panel.pressure import evaluate, summarize
from mechanism.types import trigger

def no_tests(o):
    yield trigger(2 + len(o.edges))

for row in summarize(evaluate("tiny", policies={"default": no_tests})):
    if row["policy"] == "default":
        print(row["budget"], row["win"], row["selection_gain"])
```

### Reproduce M4

```bash
python -m mechanism.panel.learning --smoke --root scratch/m4-wiring
python -m mechanism.panel.learning --root scratch/m4 --out scratch/m4-eval
```

The full run fits 128 policies. Each uses 4,000 updates with a nine-step padded scan. The mixed and clean arms train at fixed budgets. The varied arm samples 3/5/7/9 uniformly and the even arm sees only even parity in mixed training. Both fixed and varying horizons are evaluated at 3/5/7/9 on mixed. Each row gives the bit masks for greedy wins and for wins after memory erasure, least significant bit first in census order. The first action is natural. The two following actions are recorded after forcing a first AB measurement, once per possible observation. Model files stay under scratch. To reproduce a single clean fit use the tiny config and pass its seed and update count to panel.run.

## Scaling beyond the local sensors

The optional `anchors` count in mixed mode fixes how many hidden gates provide an absolute reference (AND or OR, equiprobable). Their positions are sampled uniformly without replacement. All other gates are XOR. A policy may know the count. It must discover which instruments they are. Leaving this setting out preserves the original mixed distribution. `configs/panel/bridge.toml` is an eight-label single-order example.

Run `python -m mechanism.panel.locality scratch/structure` for ceilings on observers limited to the sensors touching the requested labels or their wider neighborhoods. The raw layout rows record the number of observable edges in each target component, separated by a space when the two targets are disconnected. The ceilings assume unlimited free readings on those edges.

Recompute the [reported M4 effects](../../reports/panel.md) from the committed data with `python -m mechanism.panel.analyze results/adaptation/learning`. Reported triplets are mean, lower and upper approximate 95% t limits over training seeds. The complete census has no sampling error conditional on a fitted policy.

## Finite paths and new orders

```bash
python -m mechanism.panel.bounds --out scratch/path-bounds
python -m mechanism.panel.continuation --out scratch/path-plans --combine scratch/path-bounds
python -m mechanism.panel.orders scratch/order-study
```

The first two commands exhaust all orientations of the 4–6 label path at each deadline. They can resume by completed orientation. Use new output folders after code changes. Compare scratch/path-plans/paths.csv with [the recorded paths](../../results/adaptation/structure/paths.csv). The orientation string has one character per edge, 0 for forward and 1 for reverse. The order always connects the first and last labels. The optimal fixed script lists 4 × instrument index + 2 × X + Y, in execution order. To replay a public script pass `mode="fixed", anchors=1, order=script` to `prior.controller` via `play.play`. The post-sweep controller is `continuation.controller`. Both require the matching family.

The order study compares eight strategies on the same six orders in the same worlds. A file name identifies the number of labels, number of absolute references (0 denotes the unrestricted mixed prior), deadline per order and number of orders. Read the six reward bits as strings. Each trial counts once in the paired comparison. The public finite-prior reference limits explicit enumeration to two million hypotheses. The simulator and baseline neural policies do not enumerate hidden systems.

To audit every stored path count through the scalar environment, run `python -m mechanism.panel.verify results/adaptation/structure/paths.csv scratch/replay-paths`. This is a long check. Use `python -m pytest -q tests/mechanism/test_panel_bounds.py` for the short independent cross-checks.

## Changed-order learner diagnostic

```bash
python -m mechanism.panel.transfer --smoke --root scratch/transfer-check
python -m mechanism.panel.transfer --root scratch/transfer --out scratch/transfer-results
```

The second command is a long CPU study. It resumes by completed fit. The small path uses three orders in every possible sequence on AB, BC, CD. Clean uses AND, anchor uses one hidden absolute reference. Reversal of label IDs is a paired observation intervention. The tree and large conditions sample random layouts and evaluate on fresh development seeds. Each masks entry in rows.csv is one hexadecimal integer per order, low bit for trial zero. For a single eight-label run use `python -m mechanism.panel.run --config configs/panel/transfer.toml --updates 100 --out scratch/transfer-quick`.

### Try the four-label reuse test

To study reuse on the **same wiring** for all trials, try this smaller comparison from Python at the repository root. Orders AC, AD and BD arrive in random order on the directed path AB, BC, CD. Only the current request is visible. The clean condition uses AND throughout. The harder condition hides one AND or OR among two XOR gates. Each delivery gets six actions. These tiny comparisons cover all 96 and 576 trials, respectively. Their complete training and evaluation support overlaps by design.

```python
from pathlib import Path
from mechanism.panel import history, transfer

root = Path("scratch/reuse")
for task in ("clean", "anchor"):
    transfer.run(root, task, "gru", seeds=(201,))
history.study(root, root / "checks", seeds=(201,), agents=("gru",))
```

This trains two ordinary GRUs, then changes one label's earlier readings and measures the effect on a later order. Read `scratch/reuse/checks/example.csv` for the worked trajectory and `history.csv` for the two comparisons. One seed illustrates the method. [V3](../../reports/panel-results.md#v3--which-earlier-evidence-changes-behavior) reports the 16-seed replication. For your own generator policy, loop over `transfer.trials("clean")` and call `play.play` on each trial. The generic four-label random tree generator uses different wiring and goals.

## Matching which evidence the agent receives

After the M8 fits, run `python -m mechanism.panel.history --root scratch/transfer --out scratch/history`. To inspect the recorded results without loading models, run `python -m mechanism.panel.history --out results/adaptation/transfer`. The masks list trial outcomes on the **second** order, with histories in the order same, novel, irrelevant, shared. Use the census generated by `history.variants` in the same order. Only the predecessor changes. These are counterfactual diagnostics and should never be mixed into ordinary scores.

## Longer paths and physical retries

Use `configs/panel/long_path.toml` for six labels, twenty actions and one hidden absolute reference. Each edge has a random direction. The public goal is always the two endpoints. This is the same distribution as the six-label path census in expectation. Run `python -m mechanism.panel.run --config configs/panel/long_path.toml --updates 100 --out scratch/six-label`. The training and evaluation banks sample this distribution, with possible repeats. Use `topology = "path"` only for a single endpoint order without chords. The default tree mode samples orders from unused pairs.

Run `python -m mechanism.panel.retry > scratch/retry.csv` for a 120-condition reset census. A physical reset consumes one action and one retry. It never advances to a new order. For experiments, add `resets = 1` to a copy of a configuration. The exact reference in retry.py applies to the canonical single-order diagnostic. The multi-order public controls in prior.py assume zero resets.

## Locked validation

See the [sampling plan](../../reports/panel-validation.md). Run V2 with fresh output directories. The command evaluates the full first-order prior for each sampled graph. This is intentionally expensive.

```bash
python -m mechanism.panel.validation --smoke --root scratch/v2smoke --out scratch/v2check
python -m mechanism.panel.validation --root scratch/v2blocks --out scratch/v2
python -m mechanism.panel.results scratch/v2
python -m mechanism.panel.history --replicate --root scratch/v3fits --out scratch/v3
```

The V3 switch invokes exactly the M8 training and M9 history routines with fresh GRU seeds 301–316 and saves a separate history.csv. Without `--replicate`, passing only `--out` reads an existing history file. Run `python -m mechanism.panel.results scratch/transfer-results` after the M8 learner command to compute paired seed effects, and paired world effects where worlds were sampled. The two sources of variation are reported separately.

To audit duplicate trials under label and instrument permutations and a global dial swap, run `python -m mechanism.panel.overlap`. This reconstructs the tree banks from seeds. [Interpretation and limitations](../../reports/panel.md#what-is-fresh-about-a-new-seed).

## Does planning for a future request require a sacrifice?

Run `python -m mechanism.panel.invest --root scratch/invest-parts --out scratch/invest` for the [M13 diagnostic](../../reports/panel.md#m13--is-it-worth-learning-something-for-a-later-order). Use empty directories on changed code. Each row fixes the first order (0 AC, 1 AD, 2 BD). The remaining requests are revealed one at a time. In each episode mask, bits from least significant to most significant follow permutations of the remaining orders, then settings in lexicographic order, then prior.assignments. The first macro in initial_test is 4 × instrument + 2 × X + Y, with instrument 3 for production. The solver runs only on the four-label path with no retries.

Reproduce the M14 two-stage control with `python -m mechanism.panel.twostage --root scratch/stages --out scratch/stages-eval`. The first sensor is the low bit of each readings code in lists.csv. For each orientation supply the mapping from integer codes to tuples of queries to `twostage.policy` using the scripts keyword in `play.play`. The list encoding is the same as M6. The command also runs the scalar replay at six labels and twenty actions.

For the M15 gate-count comparison use `python -m mechanism.panel.depth --root scratch/depth --out scratch/depth-data`. This is a long CPU calculation. The run resumes at the next missing orientation. In depth.csv, 0 in the anchors column means the default mixed prior. In the actual configuration omit the anchors field to select it.

## Strong controls on the shorter six-label path

M16 uses two absolute references, six labels, an end-to-end order and 15 actions. Launch a short baseline with `python -m mechanism.panel.run --config configs/panel/path_6x15.toml --split redraw --updates 100 --out scratch/shorter-path`. Calculate the optimal fixed list for each deadline, then compare the three methods at 15 actions with the scalar simulator. Both commands can resume from completed orientations in the same folders. For a changed revision start fresh.

```bash
python -m mechanism.panel.bounds --sizes 6 --anchors 2 --out scratch/two-references
python -m mechanism.panel.frontier --bounds scratch/two-references --root scratch/two-replays --out scratch/two-results
```

The masks in replay.csv put trial zero in the low bit, using settings in lexicographic order then prior.assignments. The default comparison uses the committed M15 depth.csv.

See [V4](../../reports/fixed-validation.md) for the optional larger fixed-list audit on fresh eight-label trees. Its counting helper needs a C++17 compiler. The environment and learners do not depend on it.

## Controlling memorization of training layouts

The original training protocol samples 512 **complete trials** with replacement on the random trees. A policy could learn a mapping from a distinctive public layout to the hidden bits in that particular bank. Use `--split redraw` to sample a **new hidden system each time a trial is drawn**. The layout, including the unrevealed order sequence, still comes from the same public structure bank. Draws are IID with respect to the hidden factors, so a hidden system can naturally recur. Calibrations and sensor operations stay fixed for the duration of a trial. The resampling happens on device. It uses a separate random stream and preserves the layout selection and policy sampling streams. Evaluation uses the same fixed paired trials as before. The split is recorded in the checkpoint.

```bash
python -m mechanism.panel.run --config configs/panel/transfer.toml --split redraw --updates 100 --out scratch/new-systems
python -m mechanism.panel.run --resume scratch/new-systems --updates 0 --memory episode --out scratch/new-systems-erased
```

For the M17 replay use the original M8 checkpoints. The M18 study draws fresh hidden rules on each exposure to the layout bank. It repeats just the GRU tree conditions. Keep the two training roots separate.

```bash
python -m mechanism.panel.banks --root scratch/transfer --out scratch/bank-replay.csv
python -m mechanism.panel.transfer --redraw --smoke --root scratch/redraw-smoke
python -m mechanism.panel.transfer --redraw --root scratch/redraw-fits --out scratch/redraw-results
python -m mechanism.panel.results scratch/redraw-results
```

The M17 masks are in training-bank order except for eval, which uses the M8 evaluation order. The new_rules arm pairs the training layouts with new private draws at seeds 400000–400511. The flipped arm complements every calibration without changing the types or positions of the gates. Call banks with just `--out` to read a saved file. Each printed row gives the task, model, intervention, training and intervention means, then interval half-widths on the difference across seeds and across trials.

## Restricting observations

M19 computes the best possible result without measuring the central instrument in path_6x15. Every other choice remains adaptive. M20 uses the M8 and M18 tree checkpoints. It keeps delivery requirements intact but supplies unrelated readings from another hidden system, either throughout the trial or in the first order only. These interventions are diagnostics. They deliberately break the shared-calibration assumption.

```bash
python -m mechanism.panel.middle --root scratch/middle --out scratch/middle.csv
python -m mechanism.panel.banks --instruments --root scratch/transfer --out scratch/m8-readings.csv
python -m mechanism.panel.banks --instruments --root scratch/redraw-fits --out scratch/m18-readings.csv
```

Rows in middle.csv use x for the inaccessible edge's direction. Each h column counts attainable successes at that deadline. For the instrument intervention the final two columns printed by banks give paired 95% margins across fits and evaluation trials. Rows ending in order-1 or order-2 refer only to that request. Other rows compare trial totals.

## Learning check on the 15-action preset

Run `python -m mechanism.panel.fit_path --root scratch/path-fits --out scratch/path-learning.csv` for the eight-seed M21 study or pass only `--out results/adaptation/frontier/learning.csv` to summarize a completed study. These are standard panel.run calls at 4,000 updates with redraw. Success masks are in order of seeds 81000–82023. The three matched analytical controls come from the complete M16 replay.

### Did the readings contain enough information?

For any completed single-order trial with IID calibrations, a known gate prior and no retries, pass its initial observation and public events to `mechanism.panel.readout.audit`. For example, after setup run this from the repository root in Python.

```python
from mechanism.panel.core import Config, generate, initialize, observe
from mechanism.panel.play import play
from mechanism.panel.prior import controller
from mechanism.panel.readout import audit

config = Config(6, 15, mixed=True, anchors=2, topology="path")
trial = generate(config, 81000)
initial = observe(trial, initialize(trial))
events = play(trial, controller, mode="greedy", anchors=2)
print(audit(initial, events, anchors=2))
```

Pass `mixed=False` for clean gates. The diagnostic ignores production feedback. Divide each of the last three counts by `compatible`, the number of systems consistent with the readings. The result gives the probability of success for the delivered answer (`chosen`, zero on timeout), the best answer reachable from the instant of the final measurement (`feasible`), and the best answer given unlimited time for final dial changes (`free`). With no measurements, use time zero. Only the original trial score counts as reward. Use this to distinguish lack of evidence, running out of time, and mistakes when using the evidence. A predictable reading is one for which all remaining hypotheses already agree.

Run `python -m mechanism.panel.readout --root scratch/path-fits --out scratch/readout.csv` after the M21 fits. Pass just `--out results/adaptation/frontier/readout.csv` to summarize the archived counts. In this preset sensor bit 2 (value 4) denotes the middle instrument. Draw zero is seed 81000.
