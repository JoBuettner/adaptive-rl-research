# Does Symbolic Alchemy reward adaptive experimentation?

**Keep Symbolic Alchemy as the research environment for now.** Standard play gives a demanding test of using recent experience. For the narrower claim that an agent chooses experiments because of what it could learn for later, add controlled trials and score them separately. The current evidence leaves that claim open.

## 1 · What a small recurrent agent learned

One episode contains ten trials with the same hidden chemistry. Each trial brings three new stones and twelve single-use potions. A potion can move a stone along one of three axes, or do nothing. Some paths are blocked. The agent sees the stone change and can cash it in. A perfect stone pays 15. Every trial counts, including the first.

I trained three recurrent PPO policies from game reward alone on the rotated random-bottleneck distribution. Each saw 96,000 worlds. The table gives mean points on the **same 1,024 fresh draws**. The hand-coded agents know the pairing of opposite colors. The neural agent had to learn how to use it.

| Policy | Mean points | What the agent can use |
|:--|--:|:--|
| Bank positives | 66.7 | Current stone values |
| Recurrent PPO | 144.3 | Full history through its recurrent state |
| Reactive heuristic | 158.1 | Current inventory and stone values |
| Within-trial heuristic | 192.6 | Direction and outcome tables cleared each trial |
| Carry heuristic | 245.1 | Same tables retained across all ten trials |

**Memory was valuable, but the PPO agents made little use of it.** Clearing the heuristic's tables cost 52.49 ±1.88 points. Clearing PPO's memory increased its mean by 0.71 ±0.52. Replacing it with another world's memory cost just 0.38 ±0.37. The last two effects are small relative to the five-point threshold chosen before evaluation.

What did that look like in play? On trials 2–10, the first potion PPO used pointed in the positive direction 50.1% of the time. The same rate with unrelated memory was 50.0%. This measure ignores whether the path is open or a negative step is useful. Scores still rose from 13.90 on the first trial to 15.10 on the last. The reset version reached 15.19. **An improving score curve alone would have given the wrong impression.**

The three fits scored 144.2, 143.4 and 145.4. By constraint count from zero to three, the combined scores were 167.7, 148.3, 135.4 and 123.1. The learner also fell short of the reactive heuristic. Basic game skill and learning to experiment remain confounded at this training budget.

## 2 · Did the agents choose useful experiments?

Imagine two agents looking at identical initial inventories. The first potion changes a stone for one of them but leaves it unchanged for the other. Should they now pick different actions? If so, is it because they can earn points immediately or because different tests would teach them more?

I replayed the first four decisions from a second world with the same visible starting inventory but independently sampled potion mapping and graph. The recipient always saw its own actual outcomes. After four decisions it resumed control. All resources are replaced at the trial boundary, so later differences have to pass through the agent's memory. The opening can include banking, so this measures the value of reacting during play as well as experiment selection.

| Normal opening minus borrowed opening | PPO | Carry heuristic |
|:--|--:|--:|
| Openings that differed | 68.4% | 80.0% |
| Trial 1 points | +1.16 ±0.25 | +1.97 ±0.46 |
| Trials 2–10 combined | +0.15 ±0.14 | +0.38 ±0.54 |

The PPO later gain across seeds was −0.03, +0.16 and +0.31. The pooled estimate is slightly positive but well below the two-point target. The agent discovered only 0.005 ±0.021 extra potion-pair directions in four decisions. The heuristic retained a large memory advantage even though the value of choosing its own opening for later trials was small. Either policy could learn incidentally or catch up later in trial 1.

### A decision that really does pay for information

I ran a small constructed example in DeepMind's simulator. Two equally likely chemistries differ over whether a potion pair affects X or Y. Other rules and the next inventory are known. With one trial left, bank the stone worth 1. Testing the negative potion on this stone either reduces its value below zero or does nothing. That costs **0.5 expected points**, and the outcome identifies the axis.

Now add a second trial. Two stones are each worth 1. One lacks X and one lacks Y. The sole potion is the positive counterpart of the previous one. Applying it to the correct stone earns 15 plus 1. Applying it to the wrong one leaves two ordinary stones worth 2 together.

| First choice | Trial 1 | Trial 2 | Both trials |
|:--|--:|--:|--:|
| Bank immediately | 1 | 9 | 10 |
| Test and use the result | 0.5 | 16 | 16.5 |

The best first choice changes with the horizon. This demonstrates a real incentive for information. The example uses a custom inventory and a single possible test. A fixed rule to always test in the longer version would solve it. It cannot certify adaptive experiment selection on its own.

## 3 · How often does looking ahead matter?

I kept the ordinary inventory distribution and simplified the agent's uncertainty. An exact planner knows everything except which of two equally likely potion maps applies, or which of two graphs with the same constraint count applies. The open graph has no alternative. These are **separate diagnostic problems**. The planner starts much better informed than an ordinary player.

One planner maximizes this trial's expected points, learning whenever that breaks a tie. It can experiment, adapt within the trial and use all discoveries later. Its competitor also sees future inventories, while still having to discover the hidden rule. This gives an upper bound on the extra benefit of sacrificing points now to learn for later under this limited uncertainty.

| Hidden distinction | Current trial planner | Future preview | Worlds improved |
|:--|--:|--:|--:|
| Potion mapping | 288.559 | 288.559 | 0 / 1,024 |
| Blocked paths | 289.987 | 290.000 | 2 / 1,024 |

For the mapping, 9,871 of 10,240 individual inventories rewarded distinguishing the worlds immediately. Another 312 allowed it at no loss. Only 42 required a sacrifice, and 15 could not distinguish the worlds. A lack of extra foresight value is compatible with a great deal of useful experimentation **inside** a trial.

One exception is graph seed 881418. The first trial pays 2 without a test or 1.5 with one. Knowing the graph in trial 2 raises its expected score from 31 to 38. Both routes can identify the graph by then. The early test earns 6.5 more overall, the same difference as the small example on the previous page.

### What changes under time pressure?

I then capped potion uses per trial while keeping all twelve vials available to choose from. This exploratory comparison reuses the same cases. A second, feasible rule pays up to one expected point to learn whenever another trial remains. It has no preview. Entries give mean gains over the current-trial planner at each cap.

| Uses | Map preview | Map pay ≤1 | Graph preview | Graph pay ≤1 |
|--:|--:|--:|--:|--:|
| 1 | +0.754 | +0.701 | +0.019 | −0.137 |
| 2 | +0.121 | +0.095 | +0.113 | −0.002 |
| 4 | 0.000 | −0.001 | +0.013 | −0.036 |
| 12 | 0.000 | −0.001 | +0.013 | −0.010 |

Time pressure helped expose some decisions. Even the preview advantage stayed below two points on average. A tighter cap alone gives little reason to adopt this binary diagnostic as the benchmark. Full chemistry uncertainty and choosing among several useful experiments remain open.

## 4 · How this fits the research

**DeepMind's Alchemy.** [Wang et al.](https://arxiv.org/abs/2102.02926) introduced a structured meta-RL benchmark. The released [ideal observer](https://github.com/google-deepmind/dm_alchemy/blob/68a26254b5c0f15e84fa0c15d66bf0c626ede8e0/dm_alchemy/ideal_observer/ideal_observer.py#L853-L1005) searches over possible outcomes. It can maximize current-trial score or reduce the number of possible chemistries. A separate [microprobe notebook](https://github.com/google-deepmind/dm_alchemy/blob/68a26254b5c0f15e84fa0c15d66bf0c626ede8e0/examples/SymbolicAlchemyMicroprobes.ipynb) tests skills including one-shot transfer, deduction of opposite colors and planning around a bottleneck. Those are useful diagnostics for deciding whether a policy can interpret evidence at all.

**Agents with explicit episodic memory.** [AlKhamissi et al.](https://github.com/BKHMSI/alchemist/tree/30807c25c0a6f2cfee94afaa1607b8ccdbebcc1c) report 272.85 ±1.78 with modified representations and 236.06 ±2.18 for a model trained without extra shaping. Their [evaluation script](https://github.com/BKHMSI/alchemist/blob/30807c25c0a6f2cfee94afaa1607b8ccdbebcc1c/test.py#L24-L115) runs greedy 15-step trials, logs game reward and writes penalties into the agent's feedback. These scores show that considerably stronger learned play is possible. They do not measure the effect of shaping in isolation or identify a benefit from choosing informative actions.

**Other meta-RL work.** [DIVA](https://github.com/robbycostales/diva/tree/1f1f4b46b0abd952f8089f86e085be191200e8c5) supports RL² and VariBAD on an adapted Alchemy distribution. The [AMAGO authors](https://github.com/UT-Austin-RPL/amago#6-meta-rl-symbolic-deepmind-alchemy) describe their example as expensive to tune and outside their published results. I checked released repositories and source. Direct access to the primary paper PDFs was blocked, so this is a targeted code review. I did not reproduce those agents or verify a literature-wide absence of acquisition tests.

### The experiment worth doing next

Keep the standard distribution as the main task. First require a learned reference that uses cross-trial evidence and reliably beats reactive play. A published episodic-memory agent is a good candidate. If the policy cannot use supplied evidence, failure to seek it tells us little.

Add a small family of matched Alchemy trials with two available tests. Reverse which test matters by changing prior evidence. Independently vary whether a later inventory can benefit. Keep immediate stakes equal. Compare with the best fixed test and the same agent given the answer for free. Report how often comparable choices arise in full games. Only expand the environment if useful contingent testing remains rare in full play.

**Verdict · Needs revision for a claim about adaptive information acquisition.** The current environment already supports research on memory, rule inference and planning. There is enough evidence to continue using it while we validate the more specific measurement.

## 5 · Methods and checks

**Training.** The policy sees three public stone slots with visible coordinates and one-hot values, six potion counts, trial and step counters, previous action and observed change in value. A 48-unit gated recurrent network produces shared stone-action scores and a stop score. There are 21 stone choices and stop. Unavailable actions are masked. Each useful action consumes one vial or deposits one stone. At most 15 are possible. Stopping pads out the 20-step budget with waits. The training objective uses only the game payout scaled by 15, with discount 0.995 per active decision. Evaluation uses the undiscounted score. No hidden rules go to the network.

Each fit used 1,500 batches of 64 episodes, three PPO passes per batch, Adam at 0.001, GAE 0.95 and entropy coefficient 0.01. No tuning sweep or checkpoint selection. The three concurrent single-core CPU fits took 265–268 seconds each with compilation, excluding installation, table generation and evaluation. They made 30,851,897 decisions in total. The paired PPO evaluation took 11.6 seconds in the recorded run. These figures describe a small baseline, with no projection to convergence or GPU training.

**Sampling.** Training used fresh random draws. Audit seeds 871000–872023 produced 993 distinct raw chemistries. Of 1,024 evaluation draws, 608, 579 and 590 respectively repeated a rule tuple from each fit's training stream. All open graphs in this sample were familiar. On unfamiliar tuples the intact minus reset differences were +0.61, −2.32 and −0.43. These subsets differ in difficulty. Raw rule identity does not account for equivalent encodings. This is development evidence, with no deliberately held-out combination test.

**Exact comparison.** On seeds 881000–882023, swap the first two color pairs' axes, or draw an alternative graph uniformly within its constraint count. Solve the best score S while preserving ambiguity, best score I after distinguishing, and average informed score O for each trial. A distinguishing move reveals the bit. Until then the observed state is identical. Deposit at the end and enumerate useful transitions with remaining vial counts. The preview recurrence is max(S + future preview, I + future informed score), dropping the second option when impossible. The current-trial policy chooses I whenever I ≥ S. No assumption of omniscience enters the latter policy.

**Uncertainty and verification.** The ± figures for our runs are approximate 95% half-widths across paired world draws, averaging fits within each world first. They condition on these fits. The two rare preview wins are descriptive. No final sample was used. Seven tests passed, including 150 exhaustive small comparisons. I checked 4,000 random steps and 7,200 learned-policy steps against DeepMind's implementation. A fresh replay from the saved weights reproduced all four principal CSV files byte for byte.

[Study plan](../alchemy/learning-plan.md) · [Data and reproduction](../results/alchemy-learning/README.md) · [Earlier heuristic study](alchemy.md)
