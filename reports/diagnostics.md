# Does a longer Mechanism task require more inference?

**Long clean and mixed chains are useful controls for scaling.** They can be solved by repeating short local experiments. An agent has to use evidence to decide what to test at intermediate budgets. The current wiring allows it to do that with a small lookup table and a clock, however. A stronger setting should force the agent to combine evidence across different parts of the system.

[Original task](mechanism.md) · [Reproduction](../mechanism/README.md) · [Protocol and study log](../RESEARCH_JOURNAL.md)

## M2 · how strong is the fixed control?

The earlier 3F experiment compared two controllers that minimize mean time to a guaranteed answer. They always finish collecting evidence even when there will be too little time left to use it. A better control can stop measuring early and take a calculated risk. We changed both controllers to optimize the chance of finishing by the deadline.

| Mixed stages | Steps | Earlier fixed | Earlier adaptive | Deadline fixed | Deadline adaptive |
|---:|---:|---:|---:|---:|---:|
| 1 | 7 | 58.3% | 75.0% | 83.3% | 91.7% |
| 2 | 14 | 53.5% | 78.5% | 77.8% | 93.1% |
| 4 | 28 | 49.0% | 84.3% | 74.8% | 94.9% |
| 8 | 48 | 6.5% | 31.2% | 37.1% | 59.6% |
| **8** | **56** | **44.8%** | **90.8%** | **70.0%** | **97.3%** |
| 8 | 64 | 88.7% | 100% | 94.4% | 100% |
| 8 | 88 | 100% | 100% | 100% | 100% |
| 12 | 84 | 42.1% | 94.4% | 66.3% | 98.4% |

Exact proportions under the uniform IID prior, including for the earlier scripts. The original paper-style table in [3F](mechanism.md) instead used 128 sampled worlds. At 56 steps the gap drops from 46.0 to 27.3 percentage points with the new objective. The new comparison still clears ten points. In the clean task, the corresponding advantage at five actions per stage shrinks from 25 points for one stage to just 4.1 for eight and 2.0 for twelve. Spare time can be carried to the next pair. A longer task can become easier for the control.

### Why the graph comes apart

Each X input has a unary sensor. The binary sensor connects it to one Y, possibly from another stage. Every Y appears in exactly one such pair. The output needs its own X and Y and any predecessor output. No sensor needs a predecessor. Set all the inputs pair by pair, then trigger outputs in topological order. Each mixed pair has just twelve possible hidden settings, four polarities times three operations. No experiment on one pair tells the agent anything about any other pair under independent draws. The crossed layout changes bookkeeping, while leaving those twelve possibilities unchanged.

Both audited controllers finalize a pair before starting the next. Reserve one action per pair to trigger its output at the end. For the remaining budget, each controller can keep experimenting or commit to the target setting with the highest chance of completing **the entire task**. All writes and measurements count. Guessing a nearer but less likely setting may leave more time for later work.

- **Fixed within a pair.** Choose the best common order of the unary measurement and the four possible binary measurements, with an evidence-dependent stop and final setting after any prefix. Repeating a test adds no information. A unary test is possible in place since the chosen X is known. A shortest sequence of writes between readings weakly dominates any detour. The next pair can use a new script based on remaining time.
- **Adaptive within a pair.** Choose the next informative measurement freely after each outcome. Guessing uses the same rule and the same prior as the fixed control.

For each number of remaining pairs, store a vector indexed by available actions. At zero pairs every entry is one. At a guess, multiply the count of compatible settings by the previous vector shifted by the required writes and one output action. At a test, add the two outcome vectors and charge writes plus one reading. Take maxima over available choices. For fixed scripts the measurement order is maximized only at the root of each pair. The earlier comparators use convolutions of their exact one-pair cost distributions. All arithmetic on win counts is integral. This calculation covers all 429,981,696 equally likely hidden assignments at eight pairs without sampling or enumerating that many worlds.

**Limits.** The optimum is restricted to this serial class. A controller that switches back and forth between unfinished pairs might do better. No claim about the strongest possible global fixed policy follows. The public controller knows the generator family and the prior. It never sees a particular latent assignment. The analytic calculation excludes resets, destructive probes and parity-conditioned priors.

[Full budget curves](../results/adaptation/deadline.csv) · [Calculation and public controller](../mechanism/research/deadline.py) · [Tests](../tests/mechanism/test_deadline.py). Checks cover 144 crossed two-pair assignments at every deadline from 6 to 22 for both methods, shuffled component IDs, the earlier cost totals and the independent tiny solver's values.

## M1 · what the training failures tell us

Train the original GRU and the shared entity model separately on each task for 1,500 PPO updates. Use eight independent fits each, seeds 31–38, with replacement from the full uniform census and 128 trials per update. No resets or shaping. Evaluate greedily on every code vector. As a shortcut control, record what the one-stage GRU does on public observation histories. Start that same table from scratch on each stage in an order determined by visible prerequisites. Allow five actions per stage.

| Clean layout | Actions | Joint GRU | Entity model | Repeat one-stage GRU |
|---|---:|---:|---:|---:|
| One | 5 | 87.5% | 75.0% | 87.5% |
| Two linked | 10 | 37.5% | 49.2% | 78.1% |
| Two parallel | 10 | 43.0% | 70.3% | 78.1% |
| Four linked | 20 | 0% | 0% | 65.8% |

At two linked stages, repeating the small policy gains 40.6 points over joint training. The approximate paired 95% t interval over eight seed differences is +14.7 to +66.5 points. This comparison includes a programmed scheduler and a different training task. Four of the eight one-stage policies solve all settings. The other four solve three of four each. Their predicted four-stage success rates are therefore 100% and (3/4)⁴, respectively. All predictions match the scalar replay with shuffled IDs.

**Two different failure modes emerged.** On two linked stages almost every 128-trial batch already contained a reward over the first 250 updates (98.7% GRU and 99.3% entity). Every final greedy failure first broke a latch with the wrong dial settings, with the prerequisite already met. Removing prerequisites improved the entity model in particular. This does not isolate a causal effect of order errors.

At four stages **five GRU training trials and eighteen entity trials succeeded out of 1,536,000 attempts each**. Almost no batches contained a success. The greedy GRU repeated an already satisfied SET on average 16.75 times per 20 actions. For an example, entity seed 38 writes Y=1 at the first three stages, then alternates redundant writes until timeout. This task offers little training signal to these policies even though it admits the local shortcut. That motivates changing what the experiments tell the agent.

[Curves](../results/adaptation/diagnosis/fit.csv) · [Final histories](../results/adaptation/diagnosis/trace.csv) · [Replay and analysis](../mechanism/research/locality.py). The development run took 1,704 s including setup, with 129,691,645 training actions, no resets and 910 MiB peak process RSS. One process used the CPU with compilation reuse. Some tests ran concurrently. The final actions were checked against the scalar simulator. All assignments were available during training.
