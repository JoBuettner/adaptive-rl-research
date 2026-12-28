# Mechanism · what did the agents learn?

**3A–3F complete. Needs revision before freezing a benchmark.** The tiny experiment gives an exact, reproducible test of feedback-dependent behavior. PPO learned it in four of five recurrent runs. The same training recipe failed to transfer to unseen combinations. At larger sizes an explicitly programmed experiment designer still outperforms a strong fixed order, while the learned policies struggle to earn even one point.

[Run it](../mechanism/README.md) · [Measurements](../results/mechanism) · [Earlier environment comparisons](probes.md) · [Study log](../RESEARCH_JOURNAL.md)

## 3A and 3B · A test with a known answer

Every world has one public objective. SET changes one input. TRIGGER samples a mechanism. A failed fragile output stays locked until RESET. An agent gets one point on first success. Every action consumes time. There is no shaping. Physical reset restores the hardware, retaining the task, hidden laws and agent memory. The next world clears the memory. The public interface shows wiring, component states, damage, target and budgets. It hides the required inputs, operators and witness.

In one stage, X and Y start at zero. The output requires an unknown pair (u, v). The unary monitor tests X=u. The second monitor tests both inputs. With five actions an ideal policy reads the first monitor, changes X if needed, reads the second monitor, changes Y if needed and triggers the output. When X does not match, the second sensor alone cannot distinguish the two possible Y settings. Changing X makes that experiment informative.

| Monitor condition | Actions | Resets | Blind | Best fixed script | Best adaptive |
|---|---:|---:|---:|---:|---:|
| Clean | 3 | 0 | 1 | 2 | 2 |
| Clean | 4 | 0 | 1 | 3 | 3 |
| Clean | 5 | 0 | 1 | 3 | **4** |
| Clean | 6 | 0 | 1 | 4 | 4 |
| Destructive | 5 | 0 | 1 | 1 | 1 |
| Destructive | 5 | 1 | 2 | 3 | 3 |
| Destructive | 7 | 1 | 2 | 3 | **4** |

Each entry counts successes over all four equally likely codes. The [exact solver](../mechanism/reference/exact.py) uses the real transitions. Blind commits to a list. Fixed can stop its common list at any prefix based on the full history and select an optimal remaining open-loop plan. Adaptive can branch throughout. At a fixed-script node the solver enumerates each common next action, groups by resulting observations, and preserves every undominated vector of attainable wins across histories. Each history can instead commit immediately. Random mixtures cannot exceed the pure policy maximum. These bounds apply to these policy classes and priors only.

**The gap closes with one extra step.** It also disappears without recovery when monitors are destructive. A destructive monitor either latches on or locks. The goal requires it to remain undamaged and off. Spending the only reset first at horizon seven yields at most 1/4. Saving it for after the diagnostic readings permits 4/4. [First-action values](../results/mechanism/exact.json)

The generator constructs a private solution and replays it on every world. A dependency must be satisfied before its child output fires. The action order and irreversible failures matter. [Public sweeps and retry scripts](../results/mechanism/reference.csv) perform poorly at scale. But a simple rule-aware algorithm solves all the original clean stages given five steps per stage. That is a genuine shortcut for the compositional task.

## 3C and 3D · Training and reproducibility

The JAX simulator batches independent worlds and freezes completed lanes. The scalar simulator remains the reference. Tests compare public observations, physical state, rewards and termination along legal trajectories. The PPO loss excludes padding. A single terminal reward gives the undiscounted Monte Carlo target. The trainer uses 128 worlds per batch by default, three full-batch passes, Adam and either an MLP or a gated recurrent unit (GRU). There are no evaluation-time gradient updates. The public wiring is used to align stage roles. Consequently these experiments do not establish learned invariance to arbitrary object identities.

Seed 0 reached 3/4 with both networks on tiny, 4/16 with both on two stages, and 2/4 with the GRU on destructive probes. [Training curves](../results/mechanism/learning) can be higher than census scores because a 512-world bank repeats codes at unequal frequencies. Evaluation uses the uniform code census.

## 3E · Evidence use and transfer

Five new training seeds (11–15), 1,000 updates per fit, 25 fits in total. The CPU run took 142 seconds, reusing compiled functions. It included 17,676,864 actual training actions and 928,203 physical resets. We evaluated greedy actions on every latent assignment in each condition. Each fitted network saw the same assignment census across interventions. Counting permutations as independent evidence would overstate the sample size.

| Task | MLP | GRU | GRU cleared at reset | GRU cleared every step | Exact fixed ceiling |
|---|---:|---:|---:|---:|---:|
| Clean, 5 steps | 70% | **95%** | 95% | 25% | 75% |
| Destructive, 7 steps | 50% | 50% | 25% | 15% | 75% |

- **Clean.** GRU scores were 100%, 100%, 100%, 100% and 75%. The mean advantage over fixed was 20 percentage points. The approximate 95% t interval across five independent training seeds was +6.1 to +33.9 points. The point estimate clears the planned 15-point target, with uncertainty spanning smaller effects. Replaying a script drawn from an independent uniform code achieved 25%.
- **Did a new observation change behavior?** In all 29 eligible GRU world pairs the very next action differed after the first differing monitor response. These pairs overlap. A feedforward agent also changed actions in all 24 of its eligible pairs. Reaction alone does not establish effective experimental design. For seed 11, code 11 in binary, the GRU chose unary, set X to 1, binary, set Y to 1, output. For code 01 it omitted the X write. Both succeeded. The replay viewer includes all runs.
- **Destructive.** All five recurrent fits scored 50%. The drop on clearing memory is real for these policies, but the MLP can reach the same return. There were no eligible divergent probe responses. A policy can simply try one code, reset after failure and guess another.
- **Horizon and reset sensitivity.** Shortening the clean horizon from five to three reduced GRU success from 95% to 10%. Extending it to eight left success at 95%. Removing the destructive reset reduced the GRU from 50% to 25%. Scores moving with budget do not by themselves prove strategic use of that budget.
- **Held-out combinations.** Two-stage GRUs trained only on codes with even combined bit parity. All four settings of each stage appeared on both sides. All five fits solved just 1/8 familiar combinations and 0/8 withheld combinations. The training distribution itself was poorly learned, so this does not isolate a pure generalization deficit.

[Greedy traces](../results/mechanism/adaptation.csv) · [Paired effects and seed intervals](../results/mechanism/adaptation.json) · [Runtime](../results/mechanism/runs.csv)

## 3F · Scaling, more varied mechanisms and compute

The harder generator permutes which Y feeds each binary sensor. The sensor applies a hidden AND, OR or XOR to its two match indicators. The outputs still require their own inputs, plus an active predecessor where wired. All generated cases remain solvable. The graph and gate changes form a stronger structural shift than parity withholding.

Two hand-written controllers infer the same six possibilities for each routed Y value and operator after measuring X. Both can stop when Y is identified. The fixed control picks the best common order of the four physical input configurations for expected local step count. The adaptive control uses a small decision tree to minimize the same cost as observations arrive. Both count every SET and TRIGGER, including final setup. They need 7.17 and 6.33 actions per stage on average respectively. Neither optimizes success probability under the global deadline. The comparison is empirical, with no claim to a global fixed-policy ceiling.

| Components | Actions | Fixed | Adaptive | Shared neural policy |
|---|---:|---:|---:|---:|
| 5 | 7 | 70 | 97 | 28 |
| 10 | 14 | 71 | 102 | 6 |
| 20 | 28 | 70 | 112 | 0 |
| 40 | 56 | 54 | **114** | 0 |
| 60 | 84 | 55 | **125** | 0 |

Counts over 128 paired draws (40000–40127) per condition. At 40 components the gain was 46.9 percentage points, paired normal 95% interval 38.2–55.6. Tightening to 48 actions reduced the counts to 7 and 34. Relaxing to 88 made both perfect. The earlier clean controller solved 0/128 at 40 components and 56 actions. These worlds still factor into small local problems. A strong hand-coded method can exploit that structure.

The shared entity model was trained on two clean stages for 1,000 updates, seed 20. It also failed on four or more clean stages. Direct mixed training speed checks gave zero successes over 3,200 lifetimes at each larger size. A single exploratory 1→2→4 stage clean curriculum failed to change greedy transfer scores. These runs show a sparse learning signal and a weak baseline. They do not prove that more compute, a new architecture or any specific algorithm is necessary.

| Components | Simulator steps/s, batch 128 | Mixed PPO actions | PPO time including startup | Actions/s |
|---|---:|---:|---:|---:|
| 20 | 1,584,972 | 89,600 | 9.88 s | 9,070 |
| 40 | 953,240 | 179,200 | 15.14 s | 11,836 |
| 60 | 644,653 | 422,400 | 37.15 s | 11,370 |

Linux, four CPU equivalents, 32 GiB available. The long-policy probe peaked at 615 MiB RSS. Simulator timings use cleanly separated warmup, sampling of legal actions and lane restarts on destructive configurations. The training column uses 100 updates at batch 32 on mixed worlds. Timings answer different workload questions. No GPU was available. JAX device selection and a conditional GPU replay test are included. No RTX 5090 speed or compatibility claim is validated.

[Scale results](../results/mechanism/scale.json) · [Raw trials](../results/mechanism/scale.csv) · [CPU measurements](../results/mechanism/scale_cpu.jsonl) · [Curriculum](../results/mechanism/curriculum.csv)

## Decision

Keep the clean five-step case as an exact diagnostic, the destructive case as a failure test, and the 40-component mixed case as a challenge with a measured experimental-design gap. The next research issue is bridging the sharp learning drop between one and two stages while holding the sparse objective fixed. No phase 3G release, final test evaluation or algorithm search was performed.
