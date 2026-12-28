# Which experiments should an agent run next?

**Research decision • development evidence • 28 December 2026**

Keep Mechanism Panel as a control. Compare with an existing decision-aware task and pilot one extension, **Load Test**. The pilot rewards adaptive choices, but simpler strategies often come close. It needs revision before release.

## 1. What should the method demonstrate?

> Can an agent trained with only a final success signal learn to spend a limited test budget on the measurements that matter for its current decision, then do so on unfamiliar systems and new combinations of familiar conditions?

Reset the agent between systems. Both selectors know the goal, menu, budget and initial context. The fixed selector commits to a list. Only the adaptive selector can use new readings to revise it. Both can use every reading to answer. Compare on identical fresh systems.

**Main effect.** Compare end-to-end success, then give both selectors the same strong answer rule. Gains only in the second comparison point to interpretation as a bottleneck. Use an optimized fixed plan or a ceiling.

**Stronger question.** Do repeated revisions help beyond one evidence-dependent change of plan? One revision already demonstrates adaptive acquisition. These tests cannot establish internal scientific reasoning.

## 2. Requirements derived from the claim

| Requirement | Acceptance check |
|---|---|
| A task makes some information more valuable than other information | Change only the announced goal on paired worlds. Test if goal-specific acquisition wins with the same final interpreter. |
| Unseen systems require online evidence | Redraw hidden rules each trial. Compare to a public-only policy and a dictionary on exact and coarse histories. |
| Measurements constrain other, untried outcomes | Prevent observing the target directly. Verify predictive transfer to held-out combinations. |
| Time creates consequential choices | Compare short, intermediate and generous budgets. Keep the same worlds. A hump is informative, not universal. |
| A fixed program cannot explain high scores | Benchmark against optimized outcome-blind test lists with unrestricted interpretation. Ten points of headroom is a proposed practical screen, not a law. |
| Evidence changes the experiment itself | Replace only the selector's outcomes with independent readings from a matched world. Keep actual results for the answer. Measure return as well as action changes. Control for implausible histories. |
| Function approximation is useful | Hold out public structures and compositions. Compare exact lookup, quantized lookup, simple heuristics and learning curves. Continuous inputs alone prove little. |
| Failures can be attributed | Semantic numeric interface, no movement, one final choice, no information bonuses. Measure both planner and decoder. Include model-based references separately. |
| Training remains practical | Require a timed CPU training and evaluation run before release. Preserve batchable operations for later GPU training. |

Start with one episode per fresh world. Test transfer separately by changing goals within a world and comparing retained versus reset memory.

## 3. What can we reuse?

This was a targeted search of public repositories, primary implementations, accessible proceedings metadata and previous in-project measurements. Search terms included active feature acquisition, adaptive experimental design, decision-aware Bayesian design, causal meta-RL, adaptive information acquisition, Mouselab and benchmark variants. OpenAlex, DBLP and arXiv search endpoints were inaccessible. The review does not establish priority or exclude other suitable tasks.

| Candidate and primary material | What it offers and what still needs testing |
|---|---|
| [Deep Adaptive Design](https://github.com/ae-foster/dad/tree/4b1008174e1531d1f14601d83cef481c0f586f36) and [Blau et al.](https://proceedings.mlr.press/v162/blau22a.html) | Strong references for adaptive design. DAD optimizes information about latents. A final decision and a matched fixed comparison can be added. RL for experiment selection is established work. |
| [Huang et al., Amortized Bayesian Experimental Design for Decision-Making](https://github.com/huangdaolang/amortized-decision-aware-bed/tree/a580e2ae233354a92c4105a05d9741b83e45fc35) | Closest task formulation. A public target, candidate measurements and a best-of-four decision. The trainer uses target likelihood and clipped improvements in sampled accuracy. Replace training feedback for our test. The default geometry allows a strong fixed shortcut below. |
| [bedrl sequential probes](https://github.com/PlayerPlanet/bedrl/blob/8093704cb4d2e5817a50eefd43facd231eff961c/src/bedrl/specs/sequential_probes.yaml) | Four hidden faults, noisy tests, exact posterior scoring. Excellent two-step control. Its proper distribution score differs from our proposed terminal choice. Other specs warrant separate screening. |
| [BoxingGym item response](https://github.com/kanishkg/boxing-gym/blob/b43e38cb03d09c13efa9cf4d9bae740d51157bfd/src/boxing_gym/envs/irt.py) | Numerical student–item queries, prediction and identification. BestStudent actually grades the largest sampled row total with first-index tie breaking. Audit tie bias and fixed sampling before use. The earlier location-finding study did not evaluate this task. |
| [GO-CBED](https://github.com/HowIII/gocbed/tree/db4e81000a2a40c0f8f53ac77deeafc8cf68813a) and [CausalVerse](https://github.com/Apostal322/causalverse/tree/1363d900927ccf1144c46d1cc8ba7ff38b083214) | Strong candidates for causal interventions. GO-CBED includes goal-oriented queries and uses precomputed posterior artifacts in its goal example. The local CausalVerse graph-recovery screen found a strong fixed cycle. This leaves other goals open. |
| [SEFA synthetic feature acquisition](https://github.com/a-norcliffe/SEFA/blob/3af8da2c9212c294fc7fedad27bc31045db7607a/datasets/create_synthetic.py) and [DistAFA](https://github.com/lupalab/DistAFA) | Budgeted observations followed by prediction. In the inspected synthetic generator a sign bit selects one of two feature groups. Useful test of a single adaptive branch. |
| [Mouselab-MDP](https://github.com/RationalityEnhancementGroup/mouselab-mdp-tools/blob/cd831c2cf8de0dbd2902b174866c40dad8845b60/mouselab/mouselab.py) and [MetaBO](https://github.com/boschresearch/MetaBO) | Closely related decisions about paying to inspect values or querying an objective. Mouselab supports exact planning and terminal path values. MetaBO targets optimization. An unseen operating condition and explicit task-specific final decision would require a chosen variant. |
| [Symbolic Alchemy](https://github.com/google-deepmind/dm_alchemy) and Mechanism Panel | The local Alchemy study showed retention more clearly than strategic selection. Panel gives an exact fixed ceiling of 67.81% versus an attainable 85.62% at 15 actions. A demonstration dictionary achieved 77.61% on held-out assignments and recognized 87.78% of entire histories. That motivates a stronger generalization test. |

**Reuse decision.** Existing environments suffice for research on adaptive design generally. I found no inspected configuration with demonstrated coverage of the full protocol, including generalization and quantitative fixed controls. Most untested alternatives remain open. Reuse the decision problem, add the minimum constraints needed to measure it and keep independent controls. Related local studies are in reports/probes.md, reports/alchemy.md and reports/baselines.md in the repository.

## 4. Two checks of existing formulations

### Can a fixed list solve the decision-aware task?

In the [published generator](https://github.com/huangdaolang/amortized-decision-aware-bed/blob/a580e2ae233354a92c4105a05d9741b83e45fc35/preprocess/tal_synth.py), each option has a smooth random response curve. At a public position the agent must predict which of four responses wins. The [default settings](https://github.com/huangdaolang/amortized-decision-aware-bed/blob/a580e2ae233354a92c4105a05d9741b83e45fc35/configs/dataset/tal_synth.yaml) give 300 candidate tests and ten queries. The [training code](https://github.com/huangdaolang/amortized-decision-aware-bed/blob/a580e2ae233354a92c4105a05d9741b83e45fc35/train_tal.py) is distinct from this screen.

Pick the closest available test to the target **for each option before seeing any test results**. Choose the option with the highest of these four readings. Ignore unused budget. If an option is absent, use its closest initial context reading.

| Query pool | Context only | Fixed nearest | 95% Wilson interval for fixed |
|---|---:|---:|---:|
| 300 | 80.44% | 98.53% | 98.35–98.69% |
| 24 | 80.57% | 89.44% | 89.01–89.86% |

Each row uses 20,000 independent draws. This is a distributional reimplementation under the stated model, not a reproduction of trained networks. We sampled the exact Gaussian marginal over the selected inputs and target, with the supplied random scales, 0.01 diagonal noise standard deviation and zero additional noise. Each option has a guaranteed initial example. After removing these, remaining option labels are exchangeable independent uniform draws. We sampled the published context-size marginal independently per world. No target response was used in query selection. The small pool missed an option 92 times.

At the default, even perfect decisions would add only 1.47 points at the point estimate. That excludes our proposed ten-point screen for this setting with considerable margin. Reducing the pool restores possible headroom. It does not show adaptivity can exploit it. Results refer to terminal top-one accuracy, not all objectives in the paper.

### Can a single contingent measurement matter?

Using the bedrl four-fault probabilities, enumerate 64 trees, each choosing a first test and two possible second tests. Grade one terminal fault label with zero-one accuracy. For each outcome pair take the largest joint probability over faults and sum over pairs. The best precommitted pair scores **71.295%**. Probe 2, followed by 3 on zero and 1 on one, scores **82.6925%**. These are exact under the adapted reward. The same tree gives 0.91416 nats versus 0.78014 for the best fixed pair under information gain. A comparison to greedy alone would answer a different question.

## 5. A new task family built around deployment decisions

**Load Test.** Four candidate controllers must serve a future workload. Each controller has unknown performance under several operating conditions. A test rig can only measure specified blends of conditions. The agent sees the workload, test definitions, remaining budget, readings and legal actions. Each test reveals one numerical score, with no reward. After the budget, choose one controller. Reward is one if the chosen controller performs best on the workload, zero otherwise. The deployment blend cannot be run directly. No movement, textual reasoning, motor precision or retries are required.

For example, the workload might spend four parts in condition 0, three in 1, two in 2 and one each in 3 and 4. A high score on test 0 could be due to good performance in either 0 or 1. Test 1 mixes 1 and 2, helping disentangle the two. The agent can test a different blend of the same controller or investigate a competitor. Different goals change the value of those alternatives.

### Calibration with two conditions

For each of four controllers, draw two independent standard normal ratings. One test reveals one rating. The winner has the highest average. Measure each first rating, then measure the second ratings of the leading controllers until time runs out. Use the same probability-of-winning rule for the answer in both groups.

| Tests | Strongest fixed estimate | Rank once | Difference |
|---|---:|---:|---:|
| 1 | 35.19% | 35.19% | 0.00 pp |
| 4 | 58.72% | 58.40% | −0.32 pp |
| 5 | 67.01% | 69.13% | +2.12 pp |
| 6 | 77.97% | 85.30% | +7.33 pp |
| 7 | 85.07% | 95.63% | +10.57 pp |
| 8 | 100% | 100% | 0.00 pp |

**Exact seven-test ceiling.** Every fixed plan can observe three complete controllers and one partial controller. Extra readings are free to ignore. Let the best complete sum be M. The partial controller has observed rating X and unknown rating Y. It wins the Bayes decision if X exceeds M. Consider the actual sum X + Y and its reflection X − Y. These are independent normal variables with variance two and the same distribution as each complete sum. If they straddle M, the decision is wrong half the time by symmetry. Thus error conditional on M is F(M)(1 − F(M)), with F the complete-sum CDF. F(M) is the maximum of three independent uniforms. Integrating gives 3/20 error, exactly **85% success**. Randomizing fixed lists cannot improve this.

The simple ranking policy won 47,816 of 50,000 systems. Its one-sided lower confidence limit is 95.39% using a binomial bound adjusted for nine budgets. That clears the proposed ten-point screen relative to the exact fixed ceiling. A single revision solves most cases. This is a useful diagnostic and a poor flagship for deeper adaptation.

### Five mixed conditions

For each controller draw five independent standard normal gains z. Test j returns (z[j] + 0.6 z[j+1]) / 1.6 with cyclic indices. The deployment score is a weighted average of all five gains. The public weights are either (4,3,2,1,1) or equal. We use 20 discrete tests and four submission actions. No test can repeat. The pilot has 10,000 fresh systems shared across conditions. No network is trained here.

| Goal | Tests | Fixed estimate | Stronger single revision | Sequential | Sequential − fixed |
|---|---:|---:|---:|---:|---:|
| Unequal | 4 | 73.14% | — | 74.12% | +0.98 pp |
| Unequal | 8 | 88.11% | — | 90.54% | +2.43 pp |
| Unequal | 12 | 92.43% | 93.82% | 98.36% | +5.93 pp |
| Unequal | 16 | 98.81% | 99.82% | 99.96% | +1.15 pp |
| Equal | 4 | 51.97% | — | 55.66% | +3.69 pp |
| Equal | 8 | 71.96% | — | 76.32% | +4.36 pp |
| Equal | 12 | 82.10% | 84.88% | 87.29% | +5.19 pp |
| Equal | 16 | 88.40% | 96.88% | 97.72% | +9.32 pp |
| Both | 20 | 100% | — | 100% | 0.00 pp |

The single-revision column is the highest of the post hoc rules tried at that budget. They first test each controller equally, rank by posterior mean, then spend the remaining tests completing the leaders. The original round-based control and all switching times are in the results. At 16 equal-weight tests, the sequential gain over the best of these rules is 0.84 points (descriptive paired 95% interval 0.56–1.12). At 12 unequal-weight tests it is 4.54 points (4.05–5.03). These intervals ignore selection of switch time. The best possible single revision may be stronger.

**How strong is the fixed comparison?** With the known Gaussian prior and linear tests, posterior means are projections onto the observed test rows. Posterior variance depends only on the chosen subset. For a fixed number of tests on one controller, choose the subset with least residual variance. Its scalar Gaussian estimate can simulate a weaker one by adding noise and rescaling. Other controllers are independent. Thus only partitions of the budget across four controllers remain, up to permutations. We enumerate these and report the highest simulated success, subject to sampling error. Ties in short budgets can differ slightly by label in finite samples.

**How strong is the adaptive comparison?** The sequential reference chooses the next test with the highest one-step expected increase in the largest posterior mean. It recomputes after every observation. It is an implementable model-based heuristic with access to the prior and the public readings. It has no access to the true gains. Both selectors use a common approximate Bayes decision for final accuracy. The selector optimizes a proxy and does not establish optimal adaptive performance.

**Uncertainty.** For each candidate controller, integrate the product of competing score CDFs over its own posterior percentiles. The integrand is monotone and bounded by zero and one. The 64 equal-interval midpoint approximation has absolute error at most 1/128. We upper-bound the best fixed conditional accuracy with the largest approximate win probability plus this allowance. Simultaneous one-sided Hoeffding bounds use a union bound over the two goals, tested budgets and fixed allocation shapes. On this prespecified grid the conservative 95% lower bounds on the advantage over any fixed plan are **5.01 points** at equal weights and 16 tests, and **1.98 points** at unequal weights and 12 tests. These bounds cover simulation uncertainty under the pilot assumptions. They do not address generator misspecification, alternative designs or training variability.

## 6. Decision and next falsification test

The larger pilot establishes an opportunity to use feedback but misses the proposed ten-point target on point estimates for the tested reference. Equal weights at 16 tests mainly measure a first revision. Unequal weights at 12 show more separation from the tested single-revision controls but little total headroom. **Do not freeze either as a generalization benchmark.** The current known linear model admits compact inference. A strong hand-designed solution is a valuable reference and weak evidence for the need for a sophisticated learner.

1. Keep the two-test fault problem and seven-test midpoint as sanity checks. Retain the existing Panel experiment for independent discrete evidence. Use the external targeted active-learning task with nearest-neighbor controls.
2. Before adding mechanisms, evaluate the same Load Test design over unseen public workloads, permutations, and held-out combinations of test blends. Require the policy to read the test matrix when it varies. Pair goals on the same hidden gains. Test swapping goals at the selector only while preserving the correct answer goal.
3. If a single revision keeps closing the gap, try one additional hidden factor, such as a persistent unknown calibration shared across instruments. Require a second distinct observation to disambiguate its effect. Recheck identifiability and fixed baselines from scratch. The present Gaussian bounds need not apply after that change.
4. Only then compare matched reward-only policies, history lookup, simple ranking, and posterior references on separate development worlds with multiple training seeds. Measure full CPU training plus evaluation. Test whether standard RL succeeds or fails without requiring failure as an acceptance criterion. No final test or novel method was used in this review.

## Reproduction

The accompanying archive contains this report and the directory **results/selection-screen**. From that directory run the following in a Python environment with NumPy and SciPy. The recorded environment used Python 3.12.14, NumPy 2.5.5 and SciPy 1.18.1. No network calls, checkpoints or GPU are needed for the scripts.

```bash
export OPENBLAS_NUM_THREADS=1
python env.py
python screen.py
python midpoint.py
python loads.py
python check.py
```

The text files contain the outputs. The two compressed trace files include the gold decisions, all 20 adaptive probes in order, and predictions for each scored budget and fixed allocation. Suffix 4 denotes the unequal profile and 1 denotes uniform. check.py replays 160 traces in the separate scalar interface, checks posterior projection and quadrature, and evaluates the additional single-revision rules. The small screens regenerate draws from seeds recorded in plan.md. No third-party implementation is bundled.
