# When does the next experiment need to change?

**Phases 1 and 2 complete. Benchmark verdict — needs revision.** Of the three upstream tasks tested, CausalVerse is the best reference for scientific experiment selection. Its information-seeking policy reacts to new evidence. Much of the gain comes from intervening at all. None of the tested configurations establishes all four goals together — structured inference, costly adaptive experimentation, ordered control and transfer to changing objectives.

There is a clean way to test whether feedback matters. Give a competitor the best possible experiment list and let it reason perfectly from the results. If an agent reliably beats that ceiling under identical rules, it must be using the results to change its experiments. We found two useful settings for this test. **The switch task** measures prediction on combinations the agent could never try. **The path task** measures when it is worth paying to learn before acting. A small decision tree can pass either test. Success alone cannot establish that an agent represents causal laws internally.

[Run the study or generate the interactive explanation](../probes/README.md) · [Raw evidence](../results/probes) · [Tests](../tests/test_probes.py) · [Research journal](../RESEARCH_JOURNAL.md)

## Phase 1 · What the existing tasks measure

| Task tested | What works | Shortcut or missing evidence |
|---|---|---|
| OpenLock CC3, CE3, CC4, CE4 | Sequences and alternative solutions | Public fixed sweep completed 22/22 layouts |
| CausalVerse, four variables | Causal discovery, sequential interventions, explicit beliefs | A fixed cycle recovered most graphs. No downstream changing control goals in this score |
| BoxingGym, location finding | Design experiments and predict new measurements | Simple constant beat both tested adaptive and fixed random predictors on mean squared error. No ordered control |
| [Earlier Symbolic Alchemy study](alchemy.md) | Retention and planning across inventories | Remembered outcomes captured much of the gain. Targeted opening probes missed the practical threshold |

### OpenLock

The [upstream finite-state simulator](https://github.com/mjedmonds/OpenLock/tree/9fcc831aab91c877cb9563c7c6dfc3801b96deeb) implements common-cause and common-effect lever sequences. In position mode the initial seven public activity flags identify the usable levers. The script commits to all ordered pairs of distinct active positions. Each attempt pushes the two levers, pushes the door, then resets. It ignores rewards, intermediate states, role names and solution identities. The evaluator stops on full completion. The default role interface can expose the special lever through its name, so it was excluded.

| Active levers | Layouts × families | Mean attempts | Worst | Allowed |
|---|---:|---:|---:|---:|
| 3 | 6 × 2 | 4.5 | 6 | 30 |
| 4 | 5 × 2 | 9.3 | 12 | 30 |

[Every opened door matched the credited sequence](../results/probes/OpenLock.csv). This matters because the upstream logger compares action strings. The sweep earns 100 or 150 basic reward respectively. A faster solver could save attempts. Completion alone leaves no headroom here. This census covers the listed deterministic configurations only. The package uses legacy Gym, and its own test harness imports the separate OpenLockAgents project. We used the original environment with a local controller. No top-level license was found at this revision. Recheck permissions before redistributing its source.

### CausalVerse

We used [baselines_d4](https://github.com/Apostal322/causalverse/blob/1363d900927ccf1144c46d1cc8ba7ff38b083214/configs/baselines_d4.toml) with 96 validation worlds, indices 1100–1195, master seed 301 and episode 0. Each arm saw the same 20 initial samples and five more per round. Interventions set one variable to −2 or +2. Passive draws use the same sample count. Every arm updates the same exact posterior over 543 directed acyclic graphs under the upstream statistical model. The expected information gain policy (EIG) approximates its lookahead with 16 draws and fitted parameters. The exact enumerator supports up to five variables. Cost-aware and learned baselines also exist upstream. This study used the equal-cost task and no training.

**Mean edge errors in the highest-posterior graph.** Missing, extra and reversed arrows each count once. Lower is better. All arms started at 1.635.

| Policy | Round 1 | Round 3 | Round 10 | Entire graph correct at 10 |
|---|---:|---:|---:|---:|
| Passive samples | 1.594 | 1.594 | 1.406 | 36/96 |
| Random interventions | 1.094 | 0.458 | 0.146 | 82/96 |
| Shuffled round robin | 1.031 | 0.365 | 0.115 | 85/96 |
| EIG first, then cycle | 0.823 | 0.365 | 0.115 | 85/96 |
| Undirected degree | 0.990 | 0.396 | 0.208 | 81/96 |
| Uncertainty | 1.156 | 0.552 | 0.323 | 71/96 |
| EIG every round | 0.823 | 0.240 | 0.073 | 90/96 |

- **Does it use new evidence?** Yes. In a separate [response check](../results/probes/response.csv) we held the graph, initial data, first action and policy randomness fixed. Replacing just the first intervention's five responses with another draw from the same world changed EIG's second action in **56/96** cases. The target variable changed in **33/96**. In world 1106, after setting variable 0 to −2, the second choice switched from variable 1 to 2. Round robin changed in 0/96. This shows sensitivity, which could include sensitivity to noise.
- **How much did it help?** At three rounds EIG saved 1.354 errors over passive sampling (95% interval 1.073 to 1.646), 0.125 over round robin (−0.021 to 0.281), and 0.125 over matching its first experiment then cycling (0.010 to 0.250). At ten rounds it saved 0.042 over either cycle (−0.042 to 0.125). Both primary comparisons missed the planned 0.25-error threshold. In world 1160 EIG went from zero errors at three rounds to two at ten. More evidence need not improve a particular estimate.
- **How strong is the control?** The first-then-cycle policy uses the same initial inference, first action and outcome as EIG, then visits the other variables in shuffled order and repeats the cycle with random signs. This controls for the benefit of choosing a good first test. Neither cycle is a proof of the best possible fixed design.

[Per-world scores and experiments](../results/probes/causalverse.csv) · [Intervals](../results/probes/summary.json) · [MIT-licensed upstream code](https://github.com/Apostal322/causalverse/tree/1363d900927ccf1144c46d1cc8ba7ff38b083214)

### BoxingGym

The [MIT-licensed location task](https://github.com/kanishkg/boxing-gym/blob/b43e38cb03d09c13efa9cf4d9bae740d51157bfd/src/boxing_gym/envs/location_finding.py) hides three sources in two dimensions. Intensity grows sharply near a source. Each observation consumes one measurement and returns a rounded, noisy reading. For seeds 2000–2255 we evaluated ten fresh noiseless target locations per world with the upstream direct score. All locations follow the task's standard normal evaluation distribution. The numeric controls use the same worlds, noise stream, questions and nearest-neighbor decoder. The constant simply predicts one everywhere. The adaptive control shares eight random probes with random sampling, then takes eight measurements around the strongest reading using Gaussian offsets of standard deviation 0.3. The grid uses four points along each axis from −1.5 to 1.5.

| Method | Measurements | Mean squared error | Median world MSE | Mean absolute error |
|---|---:|---:|---:|---:|
| Constant | 0 | 1,791 | 21.1 | 6.09 |
| Random | 16 | 19,331 | 21.4 | 11.60 |
| Grid | 16 | 1,859 | 27.1 | 6.78 |
| Refine near peak | 16 | 7,300 | 24.2 | 10.02 |

The mean improvement over random exceeded the 10% screening threshold. The paired difference of 12,031 had a wide 95% interval from −10,472 to 50,582. Refinement won only 117/256 worlds. **One random-arm world contributed 87.6% of its total squared error.** On seed 2180 the predictor extrapolated a reading of 4,662 to a target set whose maximum was 26.3. The predictor and the loss make this comparison unstable. These controls say little about a strong model-based agent.

BoxingGym also supports language agents, source estimation and explanation. No model calls, posterior sampling or language-agent scores were included. The direct goal's [posterior likelihood](https://github.com/kanishkg/boxing-gym/blob/b43e38cb03d09c13efa9cf4d9bae740d51157bfd/src/boxing_gym/envs/location_finding.py#L91-L96) loops over dimension (2), while the simulator sums over sources (3). The likelihood also sums squared distances across the whole batch. Audit that implementation before using its EIG as an oracle. [Raw predictions summary by world](../results/probes/boxing-gym.csv)

### Measurement limits

The comparisons above use numerical controllers on one Linux CPU worker with numerical threads capped at one. The machine exposed four CPU equivalents and 32 GiB of RAM. Paired 95% percentile intervals use 5,000 world resamples with seed 301, without multiplicity adjustment. One trajectory per arm per sampled world. These are exploratory development results. No final evaluation split was used. The screens have different objectives and workloads, so their times answer feasibility questions only.

| Original measurement | Import s | Loop s | Peak MiB | Simulator measurements |
|---|---:|---:|---:|---|
| [OpenLock](../results/probes/OpenLock.json) | 0.38 | 0.33 | 66 | 147 resets in 0.046 s, 441 steps in 0.207 s |
| [CausalVerse](../results/probes/causalverse.json) | 0.27 | 74.81 | 58 | 672 episodes, 11 batches each. Separate 5,000 five-row interventions in 0.156 s |
| [Response check](../results/probes/response.json) | 0.31 | 20.08 | 58 | 384 shortened episodes of two interventions each |
| [BoxingGym](../results/probes/boxing-gym.json) | 1.48 | 0.51 | 184 | 1,024 initializations, 12,288 public measurements in 0.202 s |

EIG alone took 61.68 s for 96 full episodes, versus 1.38 s for round robin with the same inference. The full run from a clean source archive took 94.49 s and reproduced all four CSVs and the bootstrap summary byte for byte. Setup with cached packages took 4.97 s and the separate smoke test took 10.31 s. All 28 repository tests and 82 upstream CausalVerse unit and statistical tests passed. Training, larger graphs and language agents remain unmeasured.

## Phase 2 · What can be guaranteed?

All three diagnostics have a uniform prior over the stated worlds and deterministic observations. Each new world clears the history. The agent knows the hypothesis family and the public instructions. A fixed strategy can use every observation to choose its final answer. An adaptive strategy can also use observations to choose later tests. The bounds cover randomized policies because randomizing averages the returns of deterministic trees.

### 1 · An abstract lock exposes a scoring shortcut

This is a simplified identification problem inspired by OpenLock. Three levers A, B and C have six possible mechanisms. A special lever must come either first or last in a pair of different levers. A test returns just success or failure, then the lock resets. The final submission receives no further feedback. Testing differs from the original simulator, which exposes intermediate state and credits solutions during search.

| Number of tests | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Submit one working pair, best fixed or adaptive, out of 6 | 2 | 4 | 6 | 6 | 6 |
| Submit both distinct working pairs, best fixed | 1 | 2 | 4 | 5 | 6 |
| Submit both, best adaptive | 1 | 2 | 4 | 6 | 6 |

For one opening, test AB and BC. Use a success or choose CA if both fail. For both openings, test AB. On success, AC distinguishes A-first from B-last. On failure, test BA. A success there makes BC informative about B-first versus A-last. Otherwise CA distinguishes the two C rules. The [solver](../probes/exact.py) checks every fixed subset and every useful branch. The gap exists for one budget and one objective.

### 2 · Pair experiments, unseen triple predictions

Five binary switches have a hidden rule of the form **A OR (B AND C)** or **A AND (B OR C)**. Choose the distinguished switch in five ways, its unordered pair from the remaining four in six ways, and the gate arrangement in two ways. The other two switches are irrelevant. A probe turns on exactly two switches, reads the lamp and resets. After probing, predict all ten three-switch inputs without further feedback. The [60 worlds](../probes/gates.py) have distinct vectors of pair outcomes and distinct vectors of triple outcomes. No target can be queried directly.

| Pair budget | Best fixed, all triples correct | Best one-step entropy policy | Best adaptive |
|---|---:|---:|---:|
| 4 | 16/60 | 16/60 | 16/60 |
| 5 | 26/60 | 29/60 | 30/60 |
| 6 | 36/60 | 42/60 | 42/60 |
| 7 | 46/60 | 53/60 | 53/60 |
| 8 | 55/60 | 60/60 | 60/60 |
| 9 | 60/60 | 60/60 | 60/60 |

**An example.** Suppose the first three tests AB, AC and AD all light up. Six rules remain. They all predict that AE lights up, so the adaptive tree skips AE. It tests BC, BD, BE and CD. If all are dark, the last two possibilities are A OR (C AND E) and A OR (D AND E). Testing CE separates them. They disagree on the unseen triple BCE. One optimal fixed schedule spends a slot on AE and misses CE and DE. That schedule leaves five such ambiguous pairs across the census.

**Proof and limits.** For any fixed list, group worlds by their complete response vectors. Each distinct vector allows one correct joint submission. Enumerating all subsets bounds every fixed schedule, since repeated tests give no further information. For adaptive tests, at each node maximize the sum of the two successor values over informative pairs. With no tests left, the joint value is one per nonempty leaf. For average accuracy the leaf value sums the majority count separately for each triple. This exhausts the possible actions by induction. A decoder retaining only the last pair and bit after exactly eight tests has at most 20 possible inputs, even if the pair itself encodes earlier information. It can get at most 20/60 joint submissions correct without any other information channel.

At eight probes even one-step information gain can solve every world. **Use five probes and score each prediction separately to test longer lookahead.** The optimum is 539/600 predictions versus 525 for one-step entropy with optimal tie-breaking and 515 for the best fixed set. With zero observations, triple-wise majority already gives 390/600. The benchmarks for joint and individual success optimize their respective scores independently. [All budgets and witnesses](../results/probes/gates.json)

### 3 · Paid probes before ordered control

**Physical rule.** A line has sites 0 through (7 + H). One hidden root R, uniform on 1 through 7, drives signals outward in both directions. Each site has an independent fair bit denoting its dark voltage. A passive calibration frame shows the dark voltages once before the jobs. Every job starts dark. Writing a site's opposite voltage lights it and all its descendants. Writing its dark voltage clears the same region. A paid diagnostic pulse on a temporary copy shows only which lamps lit. It leaves the working line untouched. At most two pulses are available across H jobs.

**Objective.** In job j, light exactly sites 0 through (7 + j − 1). Starting costs 1/60. Submit two ordered writes with no intermediate observation. Success pays one and failure pays zero. A skip pays zero. The outcome arrives after each job. The root and voltages persist. The required cut moves one site right at each job. The agent can probe before any job, learn from completed jobs, or stop probing. All costs count in undiscounted return.

**Why the answer is unique.** The root must light, and only a write to the root can do this. That lights the entire line. The final write must clear the tail at site 7 + j. Reversing the commands leaves the tail lit. Replaying a previous solution clears too much. A one-step reward maximizer that can skip avoids the fee and scores zero even knowing the world. The informed planner earns 59/60 per job.

**Separate memory, passive evidence and intervention.** For one job with no probes, forgetting the calibration means guessing the root and two independent raw bits. Success probability is 1/28. Retaining the observed voltages raises it to 1/7. Repeating the dark observation indefinitely gives no root information. With the root known but calibration forgotten, success is 1/4. The value of memory depends on what evidence it preserves. These are probabilities before the common start fee.

**Why the second experiment matters.** A pulse at 4 lights the whole line if R = 4, only the right part if R < 4 and only the left part if R > 4. In the latter two cases probe 2 or 6 respectively. For instance, R = 2 and R = 6 can have identical calibration frames but require different first writes. This policy distinguishes all seven roots. With n possible roots, k fixed sites separate at most k individual points and k + 1 intervening regions. Balanced adaptive queries isolate one point plus two smaller search problems. Thus the exact numbers identifiable are min(n, 2k + 1) and min(n, 2<sup>k+1</sup> − 1). Both are achievable. With two tests and five roots both approaches solve all five. At seven roots the fixed approach solves five and the adaptive approach solves seven. At fifteen roots those same counts give success rates of 5/15 and 7/15.

**Net return with online feedback.** The middle competitor preselects up to two sites and can subsequently choose their order, timing and early stopping. It can change its control decisions after every outcome. This is stronger than committing to a fixed sequence. The last column also lets the agent change which sites to test.

| Jobs | Probe price | No probes | Best two-site menu | Fully adaptive | Optimal first move |
|---:|---:|---:|---:|---:|---|
| 1 | 0.10 | 0.126 | 0.555 | **0.798** | Probe 4 |
| 1 | 0.50 | 0.126 | 0.126 | 0.126 | Start job |
| 4 | 0.10 | 1.362 | 3.490 | **3.748** | Probe 4 |
| 4 | 0.50 | 1.362 | 2.862 | **3.005** | Probe 4 |

For one cheap-probe job, the optimal tree pays for one pulse in every world and a second in six of seven. Its return is 59/60 − 0.10 × 13/7 = 67/84. At price 0.50 the same strategy earns only 0.055. Guessing immediately earns 1/7 − 1/60 = 0.126. A perfectly informative first pulse ends exploration, even at the low price.

**Optimality check.** The remaining roots are uniform after any transcript. The [dynamic program](../probes/exact.py) compares every possible guess with every informative probe. Each guess either identifies the root or eliminates that candidate. Skipping is dominated because even 1/7 exceeds the start fee. A probe partitions the candidates and subtracts its cost. Each branch reduces either the remaining job count or pulse budget. We also optimize over all site menus. [Per-root traces and exact fractions](../results/probes/exact.json) replay the resulting choices on the lamp simulator. The calibration can be factored out after observation since flipping a site's raw encoding only swaps the two commands.

## Recommendation

Keep CausalVerse as an external reference. Use the five-probe switch task to check prediction beyond direct recall, eight probes to check perfect identification and the priced path to check purposeful exploration. Include the cheap controls. The exact results provide acceptance tests for a future benchmark.

**The scientific limitation is still important.** A memorized decision tree, a binary search routine or a table of possible mechanisms can pass these finite checks. The switches have no ordered deployment stage. The path has a simple search structure. All examples are exposed development cases. A future benchmark would need independent unseen rule combinations and evidence that adaptive choices improve control there. No general benchmark release, algorithm search or final test was attempted in these phases.
