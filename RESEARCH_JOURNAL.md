# Research journal

No experiments have been run in this repository. Append entries in time order. Reuse the identifier in the corresponding results directory. Group related runs when they answer one question.

## Entry template

- Identifier, UTC time and source revision
- Question, prediction and a result that would challenge it
- Design change, comparison and controls
- Command, configuration, seed scheme and split
- Resources, elapsed time and number of independent worlds
- Measurements, uncertainty and links to raw evidence
- Unexpected outcomes, failures and alternative explanations
- Decision and next test

## P0 · 2026-12-27 22:19–22:20 UTC · results/pilot

Prototype in the commit adding this entry (parent 91fcf86). Single process, CPython 3.12.14. Inspected upstream symbolic Alchemy, XLand-MiniGrid, bsuite and Tiger code/docs. arXiv abstract and PDF returned 403. No upstream performance comparison. Exact solver found a fee-5 reversal (one vs two repeated orders, uniform target). Ran python -m relay.run and seven unit tests, all passed. Exploratory 160 even worlds per size then 500 per size (overlapping first 160), horizon 12, keys dev/{n}/{i}, no training. Reproduce the larger attack from this revision with python -m relay.pilot. Fixed and timed have constant fee 4, others have ordinary fees. Pilot is exploratory, no precision target or formal timing.

Expected cheap coverage to be vulnerable to wasted scans. In fact rush (scan any previously unread endpoint, source first) got 72.10 vs active 73.08 at n=4 and 63.11 vs 64.89 at n=6. Both use posterior route planning. Fixed vs timed gave 59.45 vs 60.75 and 49.52 vs 51.40. A near-tie with such simple acquisition weakens the exploration test. Next constrain scans and attack again. All these draws remain development only.

## P1 · 2026-12-27 22:21 UTC · results/capped

From 056fb38 added two public tickets, one consumed per scan. Reused the P0 development tapes with python -m relay.pilot and the same nine policies. Seven tests passed. Means at n=4/6 were 67.09/55.58 active, 65.76/52.76 rush, 67.08/54.80 script and 65.55/55.01 cheap. The cap did weaken rush but adaptive inspection remained close to simple price rules. This did not resolve the problem. Keep the cap and test variation in public order value, including an explicit high-value script as a challenge.

## P2 · 2026-12-27 22:22–22:27 UTC · candidate development

From bcf0503 added variable stakes and public price/value attacks. Same 500 development tapes per size. Active vs tariff 68.53 vs 66.67 at four, 56.90 vs 54.71 at six. Timed vs fixed 61.37 vs 58.72 and 53.30 vs 49.59. No held-out performance inspected. Chose this configuration for validation. Added a more stringent premium timing control, no-scan edge table, miss ablation, frozen empirical shortcut, triangle and horizon interventions. The direct posterior checks, smoke and 17 tests pass. First quick timing attempt was rejected for an invalid third inspection in raw mode. Corrected the synthetic action tape, then reran successfully. All timings to be remeasured on a clean revision.

## V1 · 2026-12-27 22:27:48–22:28:54 UTC · results/v1

Clean revision 36ed190, plan reports/plan.md, CPython 3.12.14, one worker. python -m unittest, python -m relay.study --validation --out scratch/v1, python -m relay.analyze scratch/v1, python -m relay.timing --out scratch/v1/timing.json. Process wall times in wall.json (perf_counter around each invocation). 10,240 paired tapes on 4,352 labeled worlds, no exclusions. Study plus analysis took 60.15 s. Both n=6 splits passed the practical memory, composition, timing, script and order checks. Active vs reset +19.16/+19.55 and timed vs fixed +2.99/+3.01. Exact expensive repeat reversal is rare. Although active changed its decision as predicted, forcing the expensive read vs skipping on a 12-order tape lost 1.43/1.55 on average. No candidate revisions from these data. Next use independent tapes to separate information from ticket depletion. No algorithm search.

## T1 · 2026-12-27 22:30–22:31 UTC · results/ticket

Clean d04967b. Follow-up specified in reports/followup.md after V1, independent tapes, no reference or benchmark change. python -m relay.ticket. 4,352 labeled worlds, 16 repetitions per rule at four and four at six. One CPU worker, 27.19 s. At six the depot reading's equal-quota benefit was 3.02/3.17 but losing a ticket cost 4.61/4.75. In contrast the cheap non-depot reading lost exactly one initially and eventually gained 0.61/0.41 net. Intervals and limitations in reports/benchmark.md. No further settings selected.

## R1 · 2026-12-27 22:31–22:33 UTC · reproduction

Fresh local clone of d04967b, empty venv without pip. Ran 18 unit tests, smoke with analysis, full V1 with analysis and T1. Both compressed result tables and V1 summary matched byte-for-byte, 90.73 s including clone and setup. No untracked checkout changes. SVG rendering check used Inkscape after ImageMagick lacked its delegate and CairoSVG and the GI Rsvg binding were unavailable. Figure generation needs only Python. Ready for review. No external files required.

## A0 · 2026-12-27 23:13 UTC · installation

Official google-deepmind/dm_alchemy revision 68a26254b5c0f15e84fa0c15d66bf0c626ede8e0. Use the source and build its protobufs directly because legacy setup.py imports imp. Initial environment lacked dm-tree, then dm-env-rpc generated messages required a newer protobuf. Pinned compatible dependencies. CPython 3.12 with NumPy 1.26 ran the ordinary simulator but gave ten upstream test errors (np.stack on generators in observer code). Moved to isolated CPython 3.11 and NumPy 1.23.5 without modifying upstream. Initial timings suggest graph sampling dominates the cost of random bottleneck resets. Check reference comparisons and measured throughput before choosing a primary task.

## A1 smoke · 23:17–23:19 UTC

All 88 official symbolic simulator tests passed on CPython 3.11.18, NumPy 1.23.5, with upstream deprecation warnings. Nine unmodified smoke episodes per policy (three per condition), 14,400 total steps. Initial results suggest substantial memory effects but uncertain probe effects. Locked plan in alchemy/plan.md. No changes to the earlier Relay study.

## A1 · 2026-12-27 23:18–23:23 UTC · results/alchemy

214928b, official 68a26254, alchemy/python.sh -m alchemy.study --study --out scratch/alchemy-a1. 128 seeds per condition as recorded in alchemy/plan.md. Two workers, 156.24 s, 614,400 transitions. Carry minus reset +53.96 and +51.91 on the two standard conditions. Direction alone recovered less than the 75% prediction. Targeted opening probes identified more pairs but missed the five-point threshold on both levels. Timing and descriptive constraint analysis at 3f36aef. A 128-world single-worker rotated carry run took 17.97 s. Clean source archive installed in 7.47 s and reproduced the nine-seed smoke CSV. Full study run once. See reports/alchemy.md for intervals, caveats, commands and an observed detour. No pending runs.

## P12 · 2026-12-27 23:42 UTC · development plan

Use unmodified upstream simulators with local adapters. Census OpenLock CC/CE layouts for fixed coverage within 30 attempts. CausalVerse d4 baseline config, paired validation indices 1100–1195 (seed 301, replicate 0), compare EIG with round robin and passive sampling on MAP structural Hamming distance after 3 and 10 interventions. A reduction of 0.25 edge errors over round robin would warrant deeper study. BoxingGym location finding, 256 simulated worlds from 2000, ten fresh queries per world, compare constant and fixed vs intensity-directed sampling at 16 measurements with shared nearest-neighbor prediction. Look for at least 10% lower mean squared error over fixed random probes, inspect heavy tails. Report paired uncertainty, no sequential selection. These are exploratory screens. Smoke examples outside samples. No claim to evaluate the best policy. Separately solve finite locks and a causal chain under uniform priors by exhaustive enumeration and verify analytic bounds. Require strict advantage over optimal fixed designs, including adaptive decoding, and a switch in optimal behavior as information value changes.

## P12 · 23:46 UTC · upstream screen

Adapters at 9631559 (CausalVerse) and a11b999 (others). CausalVerse 58 upstream unit tests passed. OpenLock needed Gym 0.10.5, legacy setuptools, headless pyglet and initialize_for_scenario. Modern Gym failed on reraise. BoxingGym needed a compatible Matplotlib for ArviZ. No simulator edits. OpenLock fixed sweep solved 22/22. CausalVerse EIG missed both practical thresholds vs round robin. BoxingGym mean beat random but lost to a constant and a grid, one seed dominated random MSE. All are development results. No test split used.

Next solve six abstract locks with two goals and an oriented path with raw bit calibration, up to two priced experiments and changing targets. Include optional timing, early stopping and immediate feedback after each two-command operation for the path. Quantify whether a fixed experiment order with feedback-dependent deployment closes the gap. These are formal diagnostics only.

## P12 · 23:49 UTC · finite diagnostics

Two fixed probes already solve open-once in the six abstract locks. The optimum changes with the objective. Exact path values replayed with switching cut positions, immediate success feedback, free stopping, and the same write costs. Added an exploratory gate family to separate goal-directed prediction from searching an ordered line. Four-switch triple labels had only five distinct answer vectors. Five switches produced 60 distinct answer vectors. A naive exploratory sweep through six switches timed out, so use bitset enumeration on the five-switch census. This is a designed example with all budgets exposed. Greedy entropy ties are resolved optimally to strengthen the control. 27 repository tests and 82 CausalVerse unit and statistical tests passed.

## P12 · 23:52 UTC · response diagnostic plan

After seeing the aggregate results, check feedback use directly on the same 96 development worlds. Rerun the first two choices, replacing only the five new samples after the first experiment by independent episode-1 noise in the same world. Count changes to the second target and to the full action vs the original. Expect round robin to be invariant. EIG can change the next experiment even if aggregate performance gains are small. This is a sensitivity test, with no new score selection.

## P12 · 23:55 UTC · reproduction and disposition

At 5d336a4 the three original CSVs and summary reproduced from a clean archive in 70.24 seconds after setup. At 9c09a73 the additional response diagnostic changed 56 actions including 33 targets across the 96 EIG replays. Round robin was invariant. At 228cb28 another clean source archive fetched all upstream revisions and recreated environments with a shared uv cache (4.97 s), passed 28 repository tests, ran smoke (10.31 s), then reproduced all four CSVs and summary byte for byte (94.49 s). The original two-action prefixes matched the ten-round study. Checked the offline walkthrough using Chromium with the rendered document supplied in memory, all 60 rules, alternate score, step slider, price and horizon controls. No upstream source changes. The evidence supports a diagnostic suite. It cannot certify internal reasoning or generalization to held-out rule families.

## 3A · 2026-12-28 01:14 UTC

Local branch codex/mechanism. Scalar implementation, three hand-built worlds and inspector. All 31 unittest cases passed. Recovery replay succeeded on the last step after an initial lockout and one reset. The user-selected single objective and optional resets supersede the earlier multiple-order protocol. No exposed gate polarities.

## 3B · 01:17 UTC · development

The four-world exact frontier gives 1/3/4 wins for blind/fixed/adaptive at five actions, versus 1/4/4 at six. Destructive seven-step one-reset gives 2/3/4. Sampled seeds 0–127, uniform policy stream 9000+i, one/two/four stages both variants. Adaptive and entropy won all. Fixed 97/75/38 per 128. Sweep 31/5/1 in clean and 8/0/0 in destructive. There are repeated equivalent tasks, especially four latent assignments for one stage. No confidence claims on repeated layouts. Use richer structural controls in 3F. Rule hypotheses are deliberately known to public reference agents.

## 3C · 01:18 UTC · accelerated simulator

CPU only. Differential tests covered 96 mixed worlds over 30 ticks plus example replays. Three device checks passed. On two stages, batch 32/128/512 delivered 0.58/3.19/3.73 million transitions per second including uniform legal-action sampling. Timings and peak RSS in results/mechanism/cpu.jsonl. Compilation and generation excluded from sustained rates. No NVIDIA device exposed.

## 3D · 01:21 UTC · PPO development runs

From b37e491. Seed 0, no curriculum. Five runs in results/mechanism/learning. At 600 updates both MLP and GRU solved 3/4 tiny. At 1200 both solved 4/16 small, above sweep and chance, below fixed. GRU recovery 2/4, using production retries. Empirical training distribution overweights some codes, so the tiny training mean near 80% differs from uniform census accuracy. Some training commands overlapped. Timings are descriptive. Resume test compared a further optimization chunk byte-equivalently. No learned advantage over the best fixed control established.

## 3E · plan before evaluation

Run five fresh training seeds (11–15), 1000 updates each. Compare greedy GRU and MLP, carry vs recurrent erasure at reset and every step, exact fixed ceiling on tiny, and monitor responses. Primary conditions are one clean stage at five actions and one destructive stage at seven actions with one reset. Run GRU on even parity two-stage training, evaluate both even and unseen odd combinations. All code assignments, no optional stopping. The finite code census replaces redundant draws. New layouts alone do not constitute holdout. Vary horizon and reset availability at inference. Seek a 15 percentage point gain over fixed and 15 points from memory. Report independent seed spread, all nulls and exposure. Keep final tests untouched.

## 3E · 01:24 UTC · from 6058050

25 independent fits on CPU took 142.1 s total with compilation reuse. 17,676,864 actual training actions and 928,203 physical resets. Tiny GRU mean .95, .20 above exact fixed ceiling, MLP .70. Every first divergent GRU monitor response with a subsequent action changed that action (29/29 paired opportunities across five fits). Destructive GRU .50, falling to .25 under reset erasure, with zero differing monitor pairs leading to a next action. The identical .50 MLP score and repeatable guess strategies preclude crediting this drop to scientific experimentation. Transfer failure on odd parity (0 vs .125 even) for GRU. All greedy traces replay in the scalar model. Intervals describe seed variability only. No final evaluation.

## 3F · development plan

The four-world policy can be hard-coded. Measure scale separately from mechanism transfer. Evaluate a shared per-stage recurrent policy with visible prerequisites at 1, 2, 4 and 8 stages after training on two. Add a structural shift using existing AND, OR and XOR gates with crossed signal wiring, while preserving the three operations, terminal reward and deterministic transitions. Compare uncertainty-driven vs fixed observations with the same decoder under limited and generous budgets. Use seeds 40000–40127 for scale screens. Report all results, including failure. Measure CPU throughput and compilation at larger shapes. GPU execution depends on hardware availability.

## 3F · 01:26 UTC · scale settings

Dev seeds 0–249 on mixed gates, full information-gathering scripts all solved with generous 16 actions per stage. Expected local steps including deployment 6.33 adaptive and 7.17 fixed. Keep all 6, 7 and 11 action-per-stage conditions on 40000–40127. Primary contrast 7 at eight stages. Both probes plan solely from public evidence and use exact elimination. Fixed picks one order minimizing mean steps and allows early stopping. This does not optimize the probability of winning by a deadline. Test the shared recurrent agent trained on clean two-stage calibration (one exploratory seed 20, 1,000 updates) at 1, 2, 4, 8 and 12 stages. No hyperparameter search. Measure short training and pure simulation performance separately.

## 3F · 01:29 UTC · after direct training

Entity policy trained on two ordinary stages failed at 4+ stages. Direct mixed training speed checks gave zero successes in 3,200 lifetimes at each of 4/8/12. Run one bounded curriculum check, seed 20, unchanged sparse objective and shared network. Train 1,000 clean single-stage updates, then 1,000 on two clean stages, then 200 on four. Reset Adam statistics at size changes. Measure the same model on the fixed 128 development worlds at 1/2/4/8 stages after each block. This is exploratory. No additional tuning.

## 3F · 01:32 UTC · outcome and recovery

From 70aa957. At 40 components, 56 actions, adaptive mixed inference solved 114/128 against 54/128 for fixed order. Both perfect at 88 actions. Shared entity policy 0 at four or more stages. The single curriculum run also left greedy transfer unchanged. CPU only. See reports/mechanism.md. Clean checkout of the staged source installed from cache in 2.58 s. 47 tests passed, one GPU-only test skipped. Matched exact and reference studies, viewer HTML and the seed-11 greedy replay byte for byte after retraining in 9.8 s. The multi-seed study and scale training were run once. Chromium checked all 96 traces and controls in memory including a 360-pixel viewport. Local Git history and source archive provided. No background runs pending.

## M0 · 2026-12-28 01:50:08 UTC

Baseline fd942f4, current GitHub branch matched local. Four CPU equivalents, 32 GiB available, JAX CPU 0.8.3, Flax 0.12.6, Python 3.12. The objective now explicitly includes learning experiments. Use existing diagnostics and the single-goal protocol. Avoid adding new actions, shaping the return or exposing privileged features. Prespecify each comparison in the journal and separate structural policy priors from evidence that a learned policy adapted. Last half hour reserved for handoff.

## M1 design · 2026-12-28 01:52 UTC

From c24d0f9. Reproduce the onset of failure with balanced coverage of every calibration code vector. No shaping, no extra observations, no reset, 5 actions per stage. Train 1, 2 and 4 linked stages, both original GRU and shared entity model, eight independent seeds 31–38, 1,500 PPO updates per fit at batch 128, only the terminal score. Compare a two-stage parallel layout removing the order requirement with the same code draws. Measure terminal success, per-stage completions, first damaging transition by cause, and how frequently a training batch has any positive examples. A large drop in positive batches and improved parallel results would implicate both exploration and ordering. Use a simple structural control that applies the one-stage GRU separately to the first unsolved stage in public topological order, no new training. This controller hard-codes scheduling. A 15-point improvement over the joint GRU on two stages would warrant a factorized learning experiment. Keep intermediate and final measurements, no selection over seeds. Development census only.

## Scope update · 01:55 UTC

The user clarified that the research product is the environment. Keep M1 as an instrument for measuring where the benchmark loses its learning signal. Its structural control is a shortcut audit. Retire the proposed follow-up on factorized learning irrespective of the result. Test what a simple fixed experimenter can actually achieve, and whether larger graphs create new demands on inference. Prioritize a minimal task revision if the shortcut generalizes. Use existing learners to measure difficulty, no algorithm development or search.

For the M1 shortcut audit, compile each greedy one-stage GRU's observable histories into a lookup table. Use the same table with fresh local state on each public stage, at most five actions each. Check the exact product prediction on all code vectors in the four study arms with new ID permutations (seeds starting 71000). Estimate uncertainty across training seeds only. No independence claims for different orderings of the same rules.

## M2 design · 01:56 UTC

The original 3F mixed control minimizes expected duration while guaranteeing eventual success. Replace that objective in the audit with maximizing the chance of beating the deadline. The physical sensors partition into independent (X, routed Y) pairs. Reserve the final output actions, handle pairs serially, never revisit one after deciding its setting. For each pair permit a common script of measurements with history-dependent stopping and an optimal final guess, or fully adaptive measurement choice. Both can replan the next pair from remaining time. Compute exact win probabilities under IID draws, including AND-only controls, with one to twelve pairs and all feasible deadlines through eleven actions per pair. Compare to the old scripts under the same uniform prior. Primary comparison at 8 pairs, 56 actions. Test the prediction that allowing informed guesses reduces the old gap, and flag gaps below ten points. This is a restricted policy class. Use exact tiny enumeration and replay as cross-checks. The key environment question is whether adding stages forces joint inference.

## M2 development result · 01:59 UTC

From c24d0f9 plus the paired audit changes. Deadline objective at eight mixed pairs and 56 steps improves fixed from 44.8% to 70.0%, adaptive from 90.8% to 97.3%. Remaining gap 27.3 points. One clean pair at five steps has a 25 point gap, twelve at sixty steps just 2 points. The existing graph yields independent latent subproblems. The public controller and DP counts agree over all two-pair crossed assignments for 17 deadlines. 54 tests passed, one conditional skip. Scratch prototype initially used an unavailable external time executable, reran with shell timing. M1 training continues.

## M3 prototype plan · 02:01 UTC

Keep the existing hardware, step costs and public target. Put shared calibration factors on a panel of two-input sensors. Each label has an unknown preferred bit. An edge (i,j) tests the two dials against those labels using AND in the small case, a hidden AND/OR/XOR in the harder case. The production latch requires both values for a target pair absent from the sensor graph. No direct answer sensor. Use a connected graph with at least one absolute reference (AND or OR) to exclude globally unidentifiable systems. Every target has a private witness. Try one order per world and several different orders in succession. A successful order earns one point. No other reward. No navigation or extra actions.

First test a three-label path AB, BC with target AC. Uniform over the eight settings and, for mixed, eight valid operator assignments. Enumerate all remaining budgets from 3 to 17. Compare blind, fixed tests with optimal posterior decoding and stopping, and adaptive test choice. Quantify how much each family depends on feedback, tightening the deadline, joint evidence on an absent edge and the choice of a first test. Look for an intermediate gap of at least ten percentage points. Check whether a stronger control preselecting just the sensor sequence closes that gap. Test bigger layouts for cases where first observations transfer to a different target without solving the same task twice. Use original policies as diagnostic instruments only. All such runs are development.

## M3 follow-up controls · 02:05 UTC

Tiny path mixed, nine interactions. Initial census shows 53/64 adaptive against 45/64 fixed, 49/64 with only sensor order fixed. Known AND at eight steps 8/8 vs 7/8, also 8/8 when only sensor order is fixed. Before building a larger panel, test whether evidence about the intervening label B matters. Compare the same exact planner under a misspecified prior with two independent copies of B on AB and BC, retaining the gate prior. Score both on all real assignments. Also evaluate a posterior trained on the same histories but decoding with the broken link after acquisition. Report the full 3–17 sweep. Check how a costly probe changes in value with time and evidence. These are development diagnostics, including all previous census results.

## M3 development result · 02:18 UTC

From 2f03303 plus the panel prototype. Mixed nine-step exact counts 16 blind, 45 fixed tests, 49 fixed sensor order, 53 fully adaptive out of 64. Expanded the initial balanced sensor-order search to all sequences via an adaptive suffix bound. The counts did not change. The original justification for restricting to four occurrences per sensor was insufficient because different histories may save writes in different places. The public plans replay across all 30 deadline and family conditions. Controller with unshared B wins 43. Using its decoder on the real adaptive measurements wins 40. Two actions after a negative initial AB result favor SET X over reading BC by 6/32. Four favor BC by 2/32. At six actions the preferred action depends on the reading. No adaptive advantage at very short or generous budgets. The current example is still small enough to script. Full tests 61 passed, one GPU skip.

## M4 trainability plan · 02:20 UTC

From 698a459 and the batched panel adapter. Test existing PPO as a diagnostic, with the original 32-unit MLP and GRU, 128 trials per batch, 4,000 updates per fit, seeds 101–116, 128 fits. Four balanced training conditions on the canonical path. Clean eight actions, mixed nine, mixed with uniform budget among 3/5/7/9, and mixed nine with only even calibration parity. Zero resets, one episode, terminal 0/1 reward. Reuse compiled functions within each shape. No architecture changes or tuning. Store 500-update learning curves. Evaluate all seeds at the last update, including failures. The same 64 mixed or 8 clean assignments recur. This is coverage of a small support, not independent validation.

Compare greedy returns to exact blind and fixed bounds, and to erasing recurrent memory. Report even vs odd scores separately for parity training. Check whether fixed-horizon training transfers to varied budgets. Under mixed training force the first AB measurement at 00 and record the next greedy action on each outcome across horizons 3, 5, 7, 9. Count policies that switch to BC after a dark AB between 3 and 5, and switch away after a bright AB at 7 compared with a dark one. Also measure first actions on normal trajectories. Distinguish exposure in natural play from forced interventions. A model that solves over 45 of 64 at nine actions exceeds the fixed control. A ten-point gain over blind is a useful foothold for a harder task even if the exact fixed controller is stronger. Keep raw paired wins and use training seed intervals. New worlds for any later validation.

## M1 final result · 02:24 UTC

64 fits finished in 1,704 s including setup, 129,691,645 training actions. On two linked stages, almost all early batches saw rewards, with setting errors in every greedy failure. On four linked stages only 23 training trials out of 3,072,000 succeeded, greedy success zero for both models. Repeating the one-stage GRU achieved 65.8% with a programmed scheduler across eight fits. Pair result 78.1% against 37.5% for joint GRU. Scalar analysis replayed 4,672 final trajectories and verified the scheduler product law under new ID permutations. No algorithm follow-up.

## M5 design · 02:41 UTC

Audit whether a larger graph forces inference beyond sensors touching the requested labels. For a single order, give a local observer the **complete** truth tables for free on every incident edge. Compare ceilings after one, two and three rounds of adding adjacent edges. Under IID calibration, any connected component containing only XOR sensors leaves a global flip ambiguous. Average the exact ceiling over hidden operators for each public layout. Pair 512 development layouts per size using seeds 90000–90511, sizes 3/4/6/8/12/16/24, tree and up to n−1 additional chords with at least one uninstrumented edge. Analyze the existing mixed prior and compare conditioning on exactly one or two absolute sensors (AND or OR). Record component edge counts as sufficient statistics for each layout.

If the incident-only ceiling exceeds 80% in the ordinary eight-label task, and conditioning on one absolute sensor lowers it by at least 20 percentage points, add that option to the same generator for a structural stress test. It should not add any actions or change the reward. A low local ceiling alone does not establish that extending the search pays under a finite deadline. Next test actual public strategies. Keep tasks with different priors separate.

## M5 result · 02:44 UTC

From 3e6971d. Eight-label tree ceiling 85.49% under the original mixed prior vs 52.49% under one anchor. Drop 33.0 points, paired half width 0.91. Both prespecified criteria met. Added optional anchors to the existing generator and kept the default distribution. Enumeration verifies the calculation on a five-label chain. One-hop ceilings fall as size grows, but two-hop coverage remains high. Information availability alone puts no lower bound on finite-budget performance.

## M6 design · 02:45 UTC

Use a targeted long-range diagnostic on each directed orientation of an undirected path with 4, 5 and 6 labels. First-to-last order, exactly one absolute reference, no resets, one episode. Analyze all IID hidden assignments, both gate types and all positions of that reference for every layout. These constructed panels are a stress test, not the distribution of random recursive trees. Can a public feedback strategy beat every fixed measurement list at some finite budget, even with generous treatment of the latter? Audit the entire deadline curve from 3 to 4 × sensors + 6, without selecting cases. A positive gap would be a certificate. A null result need not mean fixed suffices since the bound is relaxed.

Upper-bound every fixed sensor-and-dial schedule, allowing adaptive stopping and optimal deployment. Enumerate each subset of distinct tests, count one action per reading plus the minimum movement to visit those dial settings and a single production trigger. Let the observer see every planned answer even if it would have stopped early, and move freely to its final guess. Compare to a legal complete-panel sweep, the same sweep skipping predictable readings and a one-step controller choosing readings by expected improvement in production accuracy with balanced-outcome tie breaking. Force all budgets to pay for actual production writes on these lower bounds. Test the method on small cases by direct simulation.

## M6 follow-up · 02:47 UTC

Initial development paths show a null for the simple baselines against the relaxed upper bound. On the first six-label layout at 14 actions, 418 greedy, 382 skip, 270 fixed, upper bound 462/640. Check whether a stronger fully specified diagnostic can certify a gap. Force a common first pass reading every sensor once at 00, then use the same exact finite-belief recursion as the three-label diagnostic. Count all writes and the final trigger. This is a lower bound on adaptive performance and comparable to the optimistic fixed upper. Apply on all three registered path sizes and orientations. No tuning. A positive gap would prove feedback-dependent experimentation is valuable despite granting the fixed comparator free final movement. Report the full curve, the value at three actions per sensor and whether any budget shows a ten-point gap across all orientations.

## M6 initial results and retrospective check · 03:08 UTC

From 21fe2b5 plus the path checks. At three actions per sensor, sweep plus exact continuation exceeds the relaxed bound by 1.09 points on six labels. At 20 actions the lower bound is 98.45% and the fixed upper is 90.63%. The original ten-point screen did not pass. A retrospective observation strengthens the bound. A final reading leaving just one step cannot improve a fixed plan, because the only remaining chance to collect reward is to produce at the current position. Skipping that reading and producing there weakly dominates it. Thus the original upper at h−1 is already valid at h. This gives minimum gaps across orientations of 10.94 points for five labels and 17 actions, and 10.63 for six and 20. This analysis was added after the initial results and is development evidence.

Cross-check by computing exact fixed values. With three or more actions remaining any target can be produced, so earlier stopping is weakly dominated by observing up to this point. Only a final reading leaving exactly two steps could require a stopping decision. Enumerate measurement subsets and shortest routes as before. If unrestricted decoding cannot improve the best preceding fully affordable subset, prune the candidate. Otherwise try every possible last reading that attains the minimal travel distance and optimize stopping immediately before it. Compare to the independent tiny solver and replay selected scripts. This checks an environment diagnostic, without selecting learners or changing the task.

## M4 final results · 03:11 UTC

128 existing PPO fits completed in 49m05s, 268,496,097 actions. The GRU scored 74.2% clean and 45.9% mixed, exceeding blind in both, clearing neither fixed ceiling. Across all arms no fit exceeded the fixed bound on the main evaluation. Mixed success fell by 27.6 points on erasure but the MLP scored 42.3%. Under varied budgets the GRU solved 34.4% at three actions and 34.7% at nine. Only one fixed-horizon GRU showed the optimal forced dark-AB response switch from three to five actions. No varied-budget GRU showed it. No clear evidence of learned strategic acquisition. Training parity gap 57.8% even vs 26.6% odd at nine steps, compared with 51.2% vs 40.6% under full-support training.

## M7 pilot design · 03:12 UTC

Test genuine changes of order and carryover in sampled panels. Development seeds 100000–100127. Six distinct successive orders in each trial, no retries. Vary horizon among 5/8/12/16/20/24 while preserving all else. Compare ordinary mixed six-label trees, six and eight labels with one reference. Use the same public prior and decoder throughout, without knowledge of future orders. Compare a fixed sweep carrying its cursor across episodes, that sweep skipping predictable readings, target-based greedy acquisition, the latter with no carried knowledge, local greedy and delivery feedback alone. Include a random legal policy and a private witness. Monitor episode indices, time, sensor readings and successes. No adaptation claim on score alone. A strong script matching adaptive performance over a full trial is a potential shortcut even if the first order benefits from choosing tests. Pilot only. Keep all conditions.

## M7 pilot result · 03:13 UTC

128 layouts per condition. In the 8-label, 12-step, 6-order screen a greedy experimenter scored 5.58/6, a per-order fresh copy 3.45, fixed sweep 5.31, skip 5.40, local 5.16 and delivery-only inference 2.50. At 20 steps skip actually exceeds greedy. Large memory effect, small acquisition effect, ceiling on later orders. Keep this as a test of transfer, not by itself a test of deliberate experimentation. Plan a speed check on this eight-label condition using 100 baseline PPO updates, seed 200, batch 128. Use timings to set the budget for a separate learner diagnostic without selecting runs by their scores.

## M8 prespecification · 03:15 UTC

The 100-update eight-label CPU check took 19.4 s including startup and evaluation, 255,831 training actions, score 1.28/6 at seed 200. Diagnostic training study, no tuning. Use fixed 4,000 PPO updates per fit at batch 128, seeds 201–212, original GRU and MLP, 96 fits. Save curves every 500 updates. No shaping. Complete all 12 paired seeds per arm. If measured runtime threatens 07:50 UTC, defer remaining unstarted fits and report any incomplete arm as exploratory. Reserve 09:20–09:50 for final verification.

Compare four-label directed path AB, BC, CD with three orders AC, AD and BD in random sequence, six actions per order, first with known AND and then a single unknown absolute sensor. Train and evaluate the full uniform census of bits, operations and order permutations. Evaluate the identical greedy policy on the same path with reversed public label IDs, leaving the wiring roles and action IDs unchanged. This tests a representation shortcut. Also measure randomized trees with one absolute reference, at four labels (same budgets) and eight labels (six orders, twelve actions each). The random four-label comparison also changes public wiring and orientation. Training seeds 80000–80511 for random trees, fresh evaluation 82000–82255. Shared banks and test layouts across training seeds. Overlap in latent settings is expected. These are development results.

Measure per-trial carried score vs clearing memory and last transition at each order change, and versus a public controller learning only from delivery outcomes. Report score by episode. A ten-point gain per episode over blind guessing and a five-point gain per episode from carrying memory indicate a useful learning signal. A memory effect alone could reflect disrupted behavior. Avoid any claim about learned active inference solely from these scores. Use paired intervals across fits, and separately across fresh evaluation draws after averaging fits. No cross-condition pooling.

## M6 exact check and replay plan · 03:16 UTC

The exact fixed-script calculation agrees with the independent tiny solver on all shared deadlines. It gives 87.40% on the 20-action six-label path averaged over orientations, leaving a gap of at least 11.04 points to the attainable post-sweep policy, minimum 10.625 points over orientations. At 15 actions it gives 70.78% against 77.34%. Reproduced all 1,216 original rows before adding the new columns. Follow with scalar replay of every stored fixed script and post-sweep plan for all budgets and orientations. Memoization is of values conditional on public histories only. Validate without intermediate policy optimization.

## M6 full audit and M9 design · 03:44 UTC

From a39d2d3. Full path audit passed, 1,171,456 scalar replays, 14,247,735 steps. M8 canonical clean runs are already exposed. GRU averages 2.19/3, dropping to 1.66 on memory and transition erasure and 1.41 on relabeling. A memory effect does not establish that the agent transferred scientific observations.

M9 is a retrospective causal diagnostic on all 12 fitted GRUs and MLPs from each small path condition, using the fixed M8 checkpoints. Compare only the second order, and only sequences with exactly one label shared across the first two orders. The other requested label is novel and the fourth is irrelevant. In separate counterfactuals change one hidden calibration in the first episode only. Flip the novel label, the irrelevant label, or the shared label. The actual second order and machine remain identical across conditions. Both the novel and irrelevant bits are absent from the first production request. The only possible route from either earlier flip to later behavior is through instrument feedback and its consequences. Contrast the second-order score following the irrelevant flip minus the score following the novel flip. A positive effect of five points with a seed interval above zero would warrant further study. Compare against original carry and episode erasure, and condition descriptively on an unchanged last action and delivery result between the two flips. No retraining. These counterfactuals violate stationarity deliberately and are diagnostics, not ordinary benchmark scores.

M9 additional diagnostic before replay. Group the first-episode public histories of each deterministic agent on the complete unmodified census, conditional on the first two public orders. For the novel bit, report what fraction an optimal decoder could predict from this evidence. Compute the same ceiling restricted to the final transition and upcoming order visible to a policy without memory. These are information available to the policy, not measurements of its own hidden belief or an out-of-sample predictor.

## M10 design · 04:01 UTC

Audit the optional physical RESET action as a possible shortcut in a one-order trial. Same canonical AB–BC panel, all 8 clean or 64 mixed systems, every budget 3–17, reset counts 0–3. Compare optimal adaptive experiments to optimal retry-only behavior. Include informative failed production attempts, measurements after damaging the latch, and resets before any failure to restore the dials. Report best first actions, especially immediate production vs measurement. Check whether a 25-point probe advantage survives a single reset at nine actions. Cross-check the zero-reset case against the earlier exact values and small budgets with the independent primitive solver. No tuning.

## M9 results and descriptive matched pairs · 04:04 UTC

From a39d2d3 and the history intervention. Matched 48 unmodified and erased score subsets to the original fits. Clean GRU 72.7% after irrelevant vs 48.6% after novel flip, difference 24.1 points, approximate seed interval 15.9–32.3. In the single-reference task the difference was 0.9 points with uncertainty spanning zero. MLP nearly unaffected on both. This contrasts the effect of using the information, not whether an experiment was selected for its later use.

For an illustration inspected seed 201 on the clean census. The first matching trajectory with equal-length histories, unchanged final feedback and a different first action on the next order was local index 38. Document it as selected. Also count all natural vs novel-flip pairs with identical first-episode actions and final transition but at least one differing sensor reading. Compare the next action and second-order score. Conditioning on trajectories makes this additional contrast descriptive.

## M9–M10 check · 04:06 UTC

Second M9 replay reproduced all 48 original rows exactly. Among 76 matched-action clean GRU pairs, 12 changed the immediate next decision and the same-world condition solved 39 more orders. See the example and denominator caveat in reports/panel.md. Mixed nine-step retry census with one reset 59 adaptive vs 32 retry-only out of 64. With two resets 59 vs 48, and three resets at eleven actions 64 vs 64. Keep no-retry default. Added the path-graph configuration for the long-range diagnostic so the runner can sample the same orientation family. 77 tests passed and two conditional GPU tests skipped.

## M11 comparator development · 04:07 UTC

The original sweep treats public sensor indices as a meaningful order. Before fresh validation, test a stronger control. For each visible graph and current goal compare fixed physical lists ranked by index, distance to either endpoint, or distance to the path linking the endpoints. Try interleaving and blocking tests and both directions around the four dial settings. The controller may use the prior and previous orders to pick its best list by exact expected immediate success, then stop based on observations. Compare on development timings first, using 120000–120007 only. Reserve 300000 and above for a locked validation plan. The main question is how much information acquisition a fixed strategy can explain under the same decoder, not how to improve a learner.

## Validation lock · 04:10 UTC

The comparator smoke and runtime checks used seeds 120000–120003. Two twelve-label twenty-action pilot layouts took 6.3 and 9.6 seconds to score the library. One-step greedy won on those two, with no inferential claim. Eight focused tests including brute force on all 96 systems of a small graph passed. Lock V2 graphs and V3 training-seed replication in reports/panel-validation.md before running. Keep all earlier evidence as development.

## V2 start · 04:10:17 UTC

Candidate 7d1e04285a12a4c5f5f0f9fe6099312a78d5819e verified on origin. Full validation begins on its first fresh layout. Use the same candidate for V3. V2 one process and existing M8 one process share this CPU.

## 04:37 UTC · replication and analysis entry points

M8 and V2 continue on CPU. Added a CLI switch invoking the same transfer.run and history.study functions with the previously specified V3 seeds and agent. The only history-study change is accepting the seed and agent loops as parameters. Wrote the M8 paired analysis and V2 sensitivity to counting each distinct directed shape once. No study population or objective changed. V3 starts after M8 to keep one JAX trainer on the machine.

## M12 · 05:11 UTC · interactive decision check

Generated an offline lab from the scalar census and the selected M9 replay. The teaching tools can reveal the system or change hypothetical time. They never enter the policy interface. Independently checked the browser's primitive-action planner against the exact Python solver on 1,733 compatible sets × 4 dial positions × 18 deadlines including zero. The test runs if Node.js is available. Local Chromium also reproduced all 2,880 fixed, sensor-order and adaptive traces across budgets, all published initial and post-AB action values, the manual case 8 example and the changed-order replay. Checked the layout down to 320 CSS pixels. CPU suite 82 passed and two accelerator skips. V2 and M8 still running.

## 05:12 UTC · M8 overlap and M13 development plan

The four-label tree reuses most request-marked layouts (251/256) under renaming and global dial reversal. The eight-label M8 and V2 samples had no equivalent complete six-order layouts in the 512 training trials. Brute force over 384 four-label instances agreed with recursive canonicalization. Retain the full original populations. This is a descriptive check.

M13 asks whether multiple orders reward a genuine investment in future information. Use the existing four-label path and the clean and single-absolute-reference priors. Keep order identities unknown until the boundary. Compare an optimal trial-score controller with the best possible controller constrained to maximize the current order's success at each episode, granting it the best possible future among all immediate ties. Count the last-step reading even when forfeiting the current order. Separate two and three orders. Target horizons 3–9, with six actions and three orders matching M8. Include all tractable conditions within a 4 GiB working-memory target for this process. Report first-order cost and total advantage even if zero. A gain of 0.05 trial points would be interesting for task design. This is exact development analysis on exposed supports, independent of V2 and V3, with no learner search.

## 05:21 UTC · M13 result and M14 plan

M13 enumerated both families at every planned horizon and episode count. Accepting lower immediate success helps on 5/28 settings. Largest gain 8/576 with three orders, three actions each and one hidden absolute reference. No advantage at either M8 setting. Both scalar policy replay and direct primitive-action recursion on short cases agree. The unpruned comparison on three orders and six actions took 203 seconds with bounded caching. Bounding by immediate success plus perfect future success gave identical totals in about 2.4 seconds. Full optimized study 23.2 seconds, 340 MiB peak RSS.

M14 development challenge for the six-label endpoint path. Does the 11-point advantage at twenty actions really require repeated feedback-dependent test design? Force exactly the same sweep at 00 as M6 continuation, then let one decision select the entire remaining list of tests. Stopping and final answer can use every reading. Enumerate optimal such lists separately per public sweep result, direction and deadline, no changes to hardware or reward. Compare to the attainable post-sweep adaptive reference with the same prefix. A further five points at twenty actions would warrant a closer look. Report all four to six label curves from the shortest sweep plus three actions onward. This is a restricted two-stage control. A positive gap would leave open better strategies with other first batches.

## 05:24 UTC · M14 and M15

A single revision of the test list captured 2,232 of the 2,262 additional successes at six labels and twenty actions. The remaining 0.15 points miss the M14 criterion. Checked the conditional-list optimizer against all permutations on a small case. The full primary scalar replay agreed for each of the 1,024 orientation and response pairs. One CPU process, 25.5 seconds for the curves and 6.7 seconds for collection and primary replay while training and validation continued.

M15 development sensitivity. Does changing only the number of absolute instruments improve this? Retain the same 00 sweep, endpoints, full prior and scoring semantics. Check every possible direction with 4 and 5 labels for each count from 2 through all sensors, plus the default unrestricted mixture. Add a six-label condition with two absolute instruments, the smallest change from M14, all 32 orientations. Compare at the M6 deadlines (14, 17, 20 respectively) and report the full curves. Seek at least five points of additional benefit over one revision. Time pilots looked only at the number of cached states and seconds on one all-zero branch. Budget up to two CPU hours. This is a sensitivity check on exposed tasks.

## 05:25 UTC · M15 implementation

M15 started at 05:24:55 UTC with one process concurrent with V2 and M8. Both post-sweep references now take an optional number of absolute instruments. Their default remains one. Tested all latent systems under each additional four-label gate prior on orientation 100 at twelve actions against the scalar simulator. All eight path tests passed.

## 06:06 UTC · M15 result and M16 check

M15 finished in 40m38s. No five-point effect at any of the intended longer deadlines. Across the already exposed grid there is a band of larger effects at 13–17 actions on the six-label path with two absolute references. M16 will compute the unrestricted fixed-test optimum for this prior over the full deadline grid. Replay at 15 actions, the observed maximum of the post-sweep contrast, to check all three strategies in the public simulator. This is a retrospective development check. No validation threshold or population changes.

## V2 completed 06:07:40 UTC

All 336 blocks, scalar checks, paired counts and graph shape checks passed. First-order greedy beats the library by 7.76 percentage points and the local ceiling by 8.23. Retaining knowledge gains 2.03 points out of six relative to erasing it, and 3.18 over delivery feedback alone. The six-order 0.29-point margin over the library fails the half-point target. Keep the missed threshold. [All results](reports/panel-results.md). A library comparison leaves open better fixed designs.

## M16 started 06:06:32 UTC

Used a spare process for the fixed ceiling. Added the three-way scalar replay at 06:07:48 UTC as each orientation becomes available. The smaller scalar comparison and all nine path tests passed. M8 is finishing on the other two CPU equivalents. Next check the feasibility of an exact fixed ceiling on random eight-label trees as a stronger independent challenge to the V2 result.

## 06:14 UTC · V4 lock

After the library comparison, check an unrestricted fixed ceiling on independent layouts and ask separately if a flexible continuation and the V2 greedy policy can beat it. The optional native helper agrees with the existing solver at every deadline from 3–12 on four small cases. The count of 2,091,199 subsets agrees with an independent sum of binomial coefficients. One development smoke on the V2 pilot seeds took 43 seconds while other jobs ran. [Locked protocol](reports/fixed-validation.md). Full run queued after the M16 fixed-list worker to limit simultaneous CPU use.

## 06:26 UTC · M8 complete, V3 started

All 96 M8 fits completed in 190m29s. Both path GRUs pass both practical thresholds. Neither learner meets both on either random tree task. Eight-label MLP averaged 3.95/6 in the last training block but 1.47/6 in greedy evaluation on fresh worlds. A confound is the pairing of each public training layout with one hidden assignment. V3 began at 06:25:56 UTC using the recorded seed range and prior routines. M16 continues, then V4 candidate 63f674d44fe6f716c5709497f83e762e452b3ffa.

## M17 and M18 development plan

M17. Replay all 48 M8 tree fits greedily on the original 512 training trials, the same public layouts with independently drawn hidden bits and gates (seeds 400000–400511) and a diagnostic where every preferred bit flips with gate types unchanged. Also check that original fresh evaluation masks match. If performance falls by over .10 per order when redrawing the hidden system while holding layout constant, fixed world banks are a material shortcut. Retain all outcomes. These are exposed training instances.

M18. Offer fresh private settings and instrument types per training trial with unchanged public layout bank. Keep those rules constant within a trial. Evaluate the environmental intervention by repeating the M8 random tree GRUs on both sizes and all twelve seeds with only the training sampling protocol changed. Compare the same 256 evaluation draws, costs, early and late episode scores, erasure and readings. Keep the M8 thresholds. A failure to learn would still leave a useful protocol for avoiding training-bank leakage. No changes to network, loss, hyperparameters or reward. Reserve the last hour for verification and costs. Stop new runs by 08:50 UTC if necessary and disclose any incomplete arms.

## 06:30 UTC · M17/M18 sampling control ready

Added paired frozen-checkpoint replays and a training split that resamples private fields after each layout draw. The default paths remain unchanged. The environment sampler changes no policy input, reward or update rule. Compared resampled batches with 256 reconstructed scalar systems, including clean, mixed, single-reference, two-reference and multi-order cases. Initial public observations unchanged. Redraw two-update training and checkpoint evaluation succeeded on CPU. V3 was already loaded before these changes. M16 fixed worker is still running. V4 starts on its completion.

## 06:39–06:50 UTC · V4 start, M16 verification and M17 replay

V4 began 06:38:54 UTC after the M16 fixed worker finished. Checked that all V4 computation sources matched 63f674d. M16 scalar verification finished 06:45:50. Exact fixed 55,552, one revision 63,008, adaptive continuation 70,140 per 81,920. All 245,760 replays matched. Added the path_6x15 preset. The selected pair at step nine of the worked example was found by searching for distinct optimal next instruments among reachable histories on the all-forward path. All cases retain the same analysis weights. Rechecked the interactive lab including the new tab in local Chromium.

M17 ran 06:47:18–06:49:39 using a spare CPU core during V3 training. All four models show a material shortcut on fixed training trials. Greedy original versus same-layout new-rule losses 0.856 to 2.481 points. Repeated original evaluation masks matched. This motivates a direct comparison using the resampling split.

## 07:04 UTC · V3 replication

All 32 fresh GRU fits completed in 38m19s. The clean-path primary effect replicated at 19.24 points (14.64 to 23.84), with a 15.02-point contrast on matched final transitions. Single-reference effect −0.21 points (−2.62 to 2.19). All 16 seeds per condition reported. No new hidden population. M18 began at 07:04:21 UTC. V4 still running with 163/384 completed around the start of M18.

## 07:09 UTC · experiment entry points

Added a small paired evaluator that passes only public observations to a fresh policy generator per trial. Its control traces agree with the order study. The default 128-trial quick checks for six labels and eight labels ran in about two seconds combined, using development seeds 500000–500127 only. These convenience runs should not replace exact contrasts. Verified timing entry points with three simulator smoke runs and four two-update subprocesses. Final timing will follow the training study to avoid contention.

## 07:40 UTC · V4 complete

Finished all 384 layouts at 07:38:18 UTC, wall time 59m24s. All deterministic support and script checks passed. Greedy minus exact fixed −1.58 points. Flexible continuation minus exact fixed +4.63 points, below the prespecified five even though positive on every layout. Both five-point tests miss. Additional independent cross-check of the native executable on M6/M16 six-label counts agreed with NumPy on all 64 orientation and gate-count pairs at twelve actions. Rechecked V4 script scores from saved rows. A local clean clone of 3b13e74 started recomputing M6, M14 and M13 while M18 runs.

## 07:41 UTC · M19 development check

The free local ceiling from M5 concerns only instruments touching either target. For M16 a stronger challenge removes just the central CD instrument on the six-label endpoint path, allowing arbitrary adaptive play on the remaining four instruments. No 00 sweep required, all fifteen actions available. Keep the same full one-trial prior with two absolute instruments, including the possibility of one at the inaccessible position. Use the existing exact Bellman calculation on the restricted query set. Solve all 16 remaining orientation combinations and verify the fifteen-action scores through public scalar replay. The omitted instrument's orientation cannot influence any allowed result. Report all deadlines 3–20 and the primary comparison at 15. If M16 exceeds this upper bound by five points we can give a concrete, stronger conclusion about nonlocal evidence. A miss would leave open better approaches. No new mechanics, validation seeds or policy fitting. Time and memory pilot counted intermediate posterior sets without scoring. Use one process and a 45-minute initial CPU budget.

## 07:43 UTC · M20 development check

Training curves for M18 suggest modest gains over blind guessing. Before evaluating the full run, plan one last diagnostic for what the gain measures. At the final checkpoints of both GRU tree studies, keep each of the 256 evaluation trials' delivery requirements and public layout fixed. Replace just the instruments with a fresh independent legal assignment from 410000–410255 applied to the same wiring. Compare the effect on first-order reward, then on trial total. Before the first delivery the difference isolates the use of task-relevant readings. Later interventions may introduce inconsistent histories. Also swap the instruments on order one only and measure second-order reward. This is diagnostic and may change earlier delivery outcomes. Look for an intact gain of .05 per order on the first-order and overall comparisons as a practical signal. Include every fit. These are exploratory reused evaluation worlds. No further fitting.

## 08:14 UTC · clean-clone reproduction and final preset check

Clean local clone at 3b13e74 used a fresh virtual environment and the cached, offline dependency set (2.98 s setup). At 08:11:55 UTC the recomputed M6 paths.csv, M14 lists.csv and M13 trial outcomes matched byte for byte. All M14 comparison rows also matched after excluding timing and memory. Rebuilding the fixed bounds and adaptive continuations took 7m01s and 24m37s. M14 and M13 took 36.8 and 27.5 seconds. The clone remained clean. M20 fixed-bank half completed 08:13:24 UTC in 81 seconds on one CPU core. The first-order and total effects of unrelated readings were tiny.

M21 checks whether the existing GRU uses the task signal in the retrospective M16 preset. Run the unmodified panel.run on path_6x15 with fresh-rule sampling, 4,000 updates of batch 128, seeds 101–108. Compare greedy success with the exact reference masks indexed at the same 1,024 IID draws (81000–82023) and success with memory erased at each step. These draws concern exposed support. Use .10 over blind .25 and .05 over erasure as practical indicators. Report first to last training block, sensor count, paired intervals across fits and draws. No search. Reserve the closing half hour. If the full run cannot finish before 09:20 UTC, record partial evidence and the recovery command.

## 08:16 UTC · M19 and M21

M19 completed in 34m49s. Best without CD 69.01% against 85.62% with the sweep and free choice thereafter. The unrestricted-time analytical ceiling of 70% without CD agrees with the exact result from 17 actions onward. Public replay verified all restricted trajectories at 15. M21 began at 08:14:24 on a single spare CPU core. Checked that every sampled fixed-reference outcome matches scalar replay and checked both adaptive controls at four sample indices spanning the bank.

## 08:21 UTC · M21 follow-up on acquisition versus use

The first of eight fits achieved about .25 on evaluation. A single success rate cannot say whether the policy measured anything informative. Add an exploratory public-trace diagnostic to the existing check, without more training. For each greedy trajectory count readings, readings whose outcome was already certain and use of the middle instrument. Under the public IID prior measure the posterior mass on the agent's delivered answer, on the most likely answer reachable immediately after the final reading, and on the most likely answer with unlimited final dial moves. If there are no readings use the initial state. Include timeouts as zero for actual delivery. Contrast with the same diagnostic for the simple greedy information control. These are measurements of the available evidence and the cost of executing a final answer. They do not measure intent. Use all 1,024 development draws, preserve exact per-draw counts and cross-check on a full tiny census.

## 08:29 UTC · M21 complete

From the 2e0f37b fit wrapper, training and paired evaluations finished at 08:28:25 UTC in 840 seconds. All eight fits and every requested draw recorded. 26.89% mean success, 10.05% after erasure, 25% blind. Even with free final dial moves the public histories support only 31.76% for an optimal decoder. Six fits never read the middle. Confirmed every saved reading total and win mask against the public-trace audit. The tiny exhaustive test checks the conditional probabilities against actual wins. Added a deadline chart derived directly from M15, M16 and M19. M18 has two fits remaining.

## 08:39 UTC · M18 and M20

All 24 M18 fits complete at 08:37:45 UTC in 93m25s. M18 uses the 9717034 sampling control. The change improves four-label transfer by .165 per trial and eight-label transfer by .118, with separate trial margins of .110 and .143. Both score below .35 per order. The M20 reading intervention at 85e91e7 completed for redraw at 08:38:49 UTC. All carry masks and analytical controls match their original runs. Benefits of intact readings under .2 percentage points on all four first-order and overall comparisons. Failing to exploit the sensors is compatible with high measurement counts and useful memory. At 08:38:55 UTC began the isolated CPU simulator and end-to-end timing protocol from 3b13e74. Training diagnostics complete. No new fits except timing and reproduction.

## 08:52 UTC · CPU measurements and reproduction plan

Ended timings at 08:50:27 UTC. Four sequential end-to-end fits took 11m16s including Python startup, training, scalar checks and checkpoint writes. The transfer task at 4,000 updates exceeded the five-minute target, and 2,000 updates fit at 186 seconds. The 15-action preset took 72 seconds. Its model file matched M21 trial seed 101 byte for byte. Raw synchronized scans took 15.8 seconds. Report timings separately from the concurrent development runs.

Clean local checkout at 8235ee1 with offline uv cache installed all 77 packages in 3.0s. The comparison helper initially assumed scratch existed. Created the missing parent in the helper. At 08:50:42 UTC started independent calculations of the two-reference fixed bounds, public replay of the archived scripts and adaptive comparisons, and the middle restriction. Replay uses per-orientation files split from committed bounds.csv while the first calculation independently rebuilds them. Allow through 09:41 UTC. The fourth worker runs clean tests, CLI examples, baseline restoration and checkpoint comparisons. The earlier Relay text moved unchanged to reports/relay.md to keep the current report concise.

## 09:14 UTC · clean CPU checks and data index

From 8235ee1 the clean clone passed Ruff, 102 tests with two GPU skips under pytest, and the same suite under unittest. Both demos, both quick evaluations, the V4 native smoke command and the saved analytical summaries passed. The lab and chart matched byte for byte. Training seed 201 on both small paths using the short example from 8545e08 regenerated the example and both history rows exactly in 3m35s.

The optional checkpoint download includes all 288 final Panel fits from M4, M8, V3, M18 and M21, plus per-file digests. Verified all 888 payload files and replayed the commands in the archive. M9 and V3 histories, M21 readout and both M20 instrument substitutions matched the CSVs byte for byte in 7m43s. Training M21 seed 101 in two fresh 2,000-update invocations produced the identical final model and evaluation traces as uninterrupted training. The data index checks 65 committed result files against both their Git archive revisions and SHA-256 digests. PDF and standalone lab are generated downloads. Sources, tables and commands are in Git.

The 8545e08 checkpoint is remote verified. The M16, M19 and M18 clean reproduction processes are still running. All times retain the 09:50:08 UTC deadline.

## 09:33 UTC · clean results and recovery

Ordinary CLI retraining of M18 large seed 201 matched the original model bytes. The paired lab and mobile checks passed on the actual download, including all 2,880 small-policy recordings. The archived model check restored all 288 Panel checkpoints from the optional ZIP and compared M4 evaluations, M8, V3 and M18 ordinary carry masks and step counts, and both M21 action and score histories. The included check ran in 58 seconds on CPU. The model archive contains 888 run files plus instructions, the verification script and checksums. Downloaded models are optional for convenience.

Clean checkout at 8235ee1, three independent single-core processes. All 32 files of fixed bounds and scripts matched after 36m00s. For M19, all 16 groups matched after excluding wall time and memory, in 36m46s. The M16 public scalar replay regenerated all 96 rows including outcome masks, steps and reads byte for byte in 42m40s. Results cover 245,760 trajectories on the main path. No private test sample was drawn. No algorithm search. Final packaging follows the last previously verified remote revision f852479. Use the remaining window through 09:50:08 UTC to check the archive, bundle and commands from the recovered files.

## 2026-12-28 10:11 UTC · deadline and policy diagnostics

Development only. Reuse the full mixed three-label census at 5, 7, 9 and 14 actions (tight, crossover, intermediate, generous), and the previous two-reference six-label cases at 10, 15 and 24. Investigate every greedy trajectory against exact primitive decisions on the tiny task. Check retained evidence with matched overwritten readings and recurrent-state interventions. Reuse all 16 M4 variable-budget GRU fits, with feedforward controls. The 7 versus 9 contrast has already been seen. For a usability check train four ordinary GRUs at uniformly mixed 5, 7, 9, 14 steps, seeds 401–404, unchanged 4,000 updates with batch 128. No search. These are familiar systems and exploratory comparisons. Record failures. No changes to private evaluation.

## 10:15 UTC · intervention details

Before aggregation, fix the forced history test to one sensor (AB or BC), one change (X or Y set to one), then the same sensor. At the fourth action, swap incoming recurrent state with a valid history whose first result differs and whose public observation, prefix actions and last result match. Score the remainder in the original system. Decode the old bit using linear ridge with penalty .001 on unique balanced histories at the other three budgets. Compare greedy decisions, probability changes and rewards. Pilot checked on GRU and MLP seed 101. For memorization, compare M21 fits on the 512 training layouts against new rules and unrelated instruments at fixed layout (development seeds 420000–420511). These fits used redraw, so the original rule bank is a negative control. Also quantify divergence from a single experiment list allowing arbitrary early stopping on tiny. No selection using outcomes.

## 10:17 UTC · initial observations and follow-up control

The four mixed fits ran sequentially in 225s total. Initial checks of the older varied GRUs at nine actions show that the overwritten bit is easy to decode. Swapping changes next actions but gives only a small score difference. Add a matched-information control. Average the policy's continuation over compatible old readings conditional on the prefix actions and current display, independent of the true bit. This yields the outcome of a conditional randomization without forcing the wrong bit. Compare to the optimal continuation with that same information removed. Separate within-class mistakes on SET and delivery. Keep all original scores and the opposite-reading intervention.

## 10:19 UTC · bank control and continuation

The M21 redraw fits scored 29.98% on the original bank and 27.32% with fresh rules on the same layouts. They never trained against that fixed pairing. Add the missing positive control by training on the fixed 512 path systems, matching the first four M21 seeds 101–104, 4,000 updates with all other settings unchanged. Estimate original minus fresh and fresh minus unrelated for each group. There are only 32 path orientations, so expect a weaker shortcut than on the previous tree tasks. No tuning. A six-update mixed path redraw run and three updates plus three resumed updates produced byte-identical weights, settings and traces.

## 10:21 UTC · isolating the value of the experiment sequence

The fixed-list coverage deficit alone cannot distinguish useful branches from wasted ones. Add an exact tiny comparison. Extract each deterministic policy's full tree of (instrument, dial position) queries. Keep this tree or commit in advance to the best single root-to-leaf list it actually used, selected across all 64 systems. Give both the shortest dial movements and the same exact stopping and delivery routine. This measures the potential of its contingent queries, separate from the actual score and from the best fixed list anywhere. Check against the globally fixed and adaptive references and retain negative differences.

## 10:24 UTC · diagnostic validation

All 110 tests passed on CPU in 93.92s, two GPU skips. Regeneration after the tree audit reproduced every tiny trial and intervention row. The three overlapping M4 deadlines match every archived win mask and forced first-reading action. Across 16 earlier and four pilot GRUs, none changes its greedy response to the first AB result between seven and nine actions. At nine, no GRU test tree outperforms its own best single list when both get the same optimal stop and delivery. The exact adaptive tree gains eight of 64. The linear probe is strong on GRUs and at chance on the MLPs. The conditional memory advantage is small and uncertain. This is diagnostic work on exposed systems.

## 10:27 UTC · paired bank results and handoff

The four fixed-bank path fits finished. At 15 actions, the original minus fresh effect was 19.09 points. The four matched redraw seeds gave 2.93, a paired difference of 16.16 ± 6.60 points over fits. Relevant readings helped by 4.32 ± 1.08 points in the full eight redraw group. This supports retaining redraw. The pilots and four path fits cost 22,997,130 actual training transitions. Checked every ordinary 15-step learned path trace against the corresponding archived fit. The full eight evaluation files from the packaged 48 checkpoints matched byte for byte in a clean extraction of 371ce3f. The offline interactive supplement was checked in Chromium, including all deadline and policy selectors. All work remains local after the previous eight-hour assignment. No final sample or GPU evaluation.

## 2026-12-28 10:55 UTC · phases 1–3 plan

Development. CPU only, four CPU equivalents with 32 GiB cgroup memory, target below 16 GiB. Keep previous exposed results. Compare exact fixed lists to greedy and certified post-sweep policies across all public orientations and deadlines with 3–6 labels. Vary one vs two absolute references, inspect individual hypothesis wins and layout sensitivity. Add exact unconstrained small cases and short-budget checks so negative controls do not rely on weak adaptive references. Use the existing six-label, two-reference path as primary learned task, H=15 and controls H=5/24. Test the proposal of at least 15 percentage points of opportunity in the middle and below three at the ends. The learned comparison is separate. Pair initializations, training budgets, worlds, decoder capacity and physical costs. Fixed planning sees the public design and its own query list only. Allow both policies to use evidence for interpretation. Preserve both the pure sparse-return results and diagnostic results with supplied information or supervision. No novelty or algorithm search.

## 10:57 UTC · learning design

Six labels, two references. All 32 layouts have zero gap at five and 24, and at least 16.60 points at 15. Use the same three budgets for training/evaluation. Physical actions remain unchanged. Let both learned controllers choose from sensor × position queries, with shortest dial movements and a stop/answer decision. Store observed tests explicitly. Fixed query choice sees no result bits, both stopping and delivery see all observed evidence. Use the same two MLP heads in each pair. No reward for evidence. Include PPO on terminal rewards, fixed optimal list with learned interpretation, learned experiment selection with an ideal public decoder, and supervised imitation of successful reference policies as a diagnostic of representability. Imitation uses teacher actions including failures and will be reported separately. Use the same exact fixed teacher at the ends, where it is optimal for both. At 15, compare globally fixed with optimal continuation after five reads. Both begin with those reads. Development only. Check disjoint held-out assignments separately.

## 10:59 UTC · split and measurements

Freeze a seeded split (6012026) of the 2,560 complete latent assignments into 2,048 training and 512 withheld, same across orientations. The complete response vectors are unique for every orientation. Use every held-out assignment under all 32 layouts (16,384 systems) at each budget. Report seed variation separately from paired variation clustered by latent assignment. This is generalization to latent combinations in development. The public prior controllers know the full generator, never the currently sampled assignment. Prespecify four seeds 501 through 504 for all main fits, 2,000 updates with 128 freshly sampled trials per update, no selection. Use an explicit memory of queried sensor/dial pairs and their outcomes. Matched PPO arms with learned stopping and delivery, matched PPO planners with optimal decoding at the agent's stop, reward-trained answer head on the optimal fixed teacher's acquisition and stopping, plus paired behavioral cloning. Uniform H=5/15/24. Use logit masking for physically feasible answers and new queries leaving at least two actions (one is insufficient to benefit from the result). Pilot only for wiring and timing. A practical learned advantage is at least 3 pp at 15 with a positive lower paired limit and at most 3 pp in magnitude at the ends. Preserve all final fits. Check fixed vs adaptive effects on exactly the same systems.

## 11:02 UTC · evaluator plan

Predeclare full-prior MAP readout at the agent's stop as a second score, computed on the same recorded histories. The ideal planner arms already use this readout. Evaluate greedily on the entire finite prior and separately on the withheld combinations. For a within-policy check, give only the adaptive query head readings of an independently sampled system on the same layout. Its interpreter keeps the real readings for stopping and answering. Use the same donor across policies and budgets for a given system. No rewriting the private hardware. Check that the fixed query head is invariant. For a disjoint test, each held-out assignment is the unit of analysis after averaging over all orientations. Also report full-prior scores and group-by-layout range. Interpretation of imitation results must account for the teacher's knowledge of the full prior.

## 11:04 UTC · public-history lookup control

The fixed PPO fits reached only about 35% on withheld systems at 15. To distinguish an evidence bottleneck from mere memorization of action histories, measure an additional, separate deterministic control before inspecting the learned adaptive results. Memorize teacher decisions on every training history (one pass over 2,048 systems per layout per budget). At the first missing history, stop and deliver at the current position. Also score the same stopping rule with the exact public answer decoder. This tests whether memorizing public experiment branches can transfer to new hidden combinations with no new reasoning. It is an imitation diagnostic with stronger supervision, outside the four-seed neural comparison. Report the fraction reaching a known delivery and the numbers of training and held-out traces. Do not select any fits from this comparison.

## 11:05 UTC · history coverage sensitivity

On the disjoint set the fixed and adaptive history dictionaries scored 65.39% and 77.61% at 15. Most demonstrated delivery histories still occurred on withheld systems. Check sensitivity to demonstration count using nested random subsets of the training assignments at that same budget, sizes 1, 8, 32, 128, 512, 1,024 and 2,048, seeds 501–504. Use identical subsets across layouts and teachers. Keep the final unknown-history fallback unchanged. This post hoc diagnostic tests exposure to branching demonstrations. It does not show sparse-return discovery.

## 11:08 UTC · implementation checks and early results

All 13 new tests pass, including scalar vs packed actions and costs, fixed invariance, disjoint responses, exact unrestricted tiny search, short controls, native teacher, replay, supplied lists, terminal-return run reproduction and lookup masks. The 15-step held-out fixed score rose from 35.27% jointly trained to 43.64% with posterior interpretation at evaluation and 61.01% with posterior interpretation during training as well. Adaptive joint training scored 33.79%, with no clear benefit from actual readings at the experiment head. Saved negative results. The expanded lookup study finds only 25% of adaptive delivery histories recognized at 128 training assignments per layout and 87.78% at 2,048. Native teacher compiled using g++ -std=c++17 -O3 -march=native on the existing CPU. Training and evaluation ran concurrently. Pilot on seed zero for wiring only, no tuning.

## 11:15 UTC · final development evidence for phases 1–3

All 28 fits completed in one CPU process, 10m40s elapsed, with evaluation or tests running concurrently for part of the study. 7,168,000 training trials and 92,314,888 charged actions including demonstrated trajectories. Full greedy evaluation used 88,259,538 actions plus 7,318,998 under the donor intervention. The independent restored scalar actors reproduced 34,333 actions on 2,688 withheld replays including every controller, layout and deadline. The clean 9eaae25 archive passed 123 tests and reproduced fixed seed 501 byte for byte. Two further recorded-data tests bring the full suite to 125 passed, two GPU skips. Rebuilt all five score artifacts byte for byte from the supplemental archive. Chromium exercised deadline, size, reference count, lookup exposure and narrow viewport controls.

On held-out assignments, imitation planners with the same ideal answer decoder gained 0.00/4.56/0.42 points over fixed at 5/15/24. At 15, switching the adaptive imitation planner to independent readings cost 14.06 points. With its own answer network, adaptive imitation lost 4.08 points to the fixed imitator. The 15-action PPO gains were −1.48 jointly and +0.75 with ideal decoding throughout, both inconclusive across seeds. Lookup alone transferred a 12.21-point advantage from demonstrations at 15. No evidence that reward-only learning autonomously acquired useful branching, no inference about scientific intent. Keep the environment as a diagnostic, check generalization to different wiring before release. Development only, no final test. No push requested for this follow-up.

## 2026-12-28 · environment selection for goal-directed acquisition

Started around 14:14 UTC, no deadline. Four CPU equivalents, 32 GiB RAM limit, numerical threads set to one for the screens. GitHub repository search and pinned sources were available. OpenAlex, DBLP and arXiv search access failed. No literature priority claim. See reports/environment-selection.md and results/selection-screen for code, plans, complete curves and limitations. Local only, no final test. Repeated the four numerical scripts including the scalar demo with identical text, checked projections and decoder, and independently replayed 160 scalar traces using stored probes. No neural policies trained. Results follow the separate task about benchmark choice.

## 2026-12-28 · Recurrent control and active information in Symbolic Alchemy

Started at 15:49 UTC on local c87b82f. No deadline or remote action. Four CPU equivalents, 32 GiB. Paper PDF requests blocked, retrieved author code and documentation. [Protocol](alchemy/learning-plan.md) and [report](reports/alchemy-learning.md). Ran three recurrent reward-only PPO fits, matched reset, history replacement and forced openings. A memory-sensitive heuristic provides a positive control. The PPO baseline trailed reactive play. Evaluating with the same rule tuples was common, so record the overlap and unfamiliar subset. Neither the primary fits nor the heuristic showed the planned two-point gain on trials 2–10. No final evaluation.

The exact binary-uncertainty analysis uses extra information and independent ordinary inventories. Two graph draws benefited from preview out of 1,024. Full inventory map preview never helped on this sample. Exploratory time-pressure variants share the exposed cases. The heuristic control initially ran in the JAX interpreter without dm_alchemy. Reran in the pinned upstream environment as in the final script. Replayed all principal CSVs from a separate export with local dependencies, matching bytes. The training code was formatted after the run. Seed 41 matched the first 50 update statistics on replay. The full training runs were not repeated.

## 2026-12-28 · Alchemy acquisition follow-up

Started 20:58 UTC, no deadline or new remote write. Base c87b82f plus prior local Alchemy audit files. Four CPU equivalents, 32 GiB. See [study plan](alchemy/acquisition-plan.md), [report](reports/alchemy-acquisition.md) and [data index](results/alchemy-acquisition/README.md). Three fresh fits of a compact PPO approximation with explicit retrieval, no paper replication claim. On 2,048 draws the memory gain is 47.20, compared with only 0.025 delayed points from choosing its own opening. The intervention on forced vials is exploratory. The small inventory supplement has a 3.25-point conditional choice gap and no gain from testing on redundant targets. The trained representation cannot decode the indirect cue. All comparisons use development data.

Separate replay using the installed dependencies reproduced the CSVs and frozen probabilities. The post-assay source reproduced seed 61 training and weights byte for byte. All 13 tests passed. Matched 9,000 learned steps to official slot replays. Chromium blocked file URL navigation, so used the HTML content directly via Playwright. Checked narrow layouts, all modes and 672 cases. The new files and previous changes remain local.

## Variable Alchemy inventories · 2026-12-28

Started 21:24 UTC with no fixed deadline on c87b82f plus local work. Four CPU equivalents, 32 GiB. See [protocol and pilots](alchemy/series/plan.md), [report](reports/alchemy-series.md) and [evidence](results/alchemy-series/README.md). Discarded the early pilot with incorrect damage scoring. Final distribution exposes future menus, removes rotations and uses expiring tests with zero downside versus banking. The native audit matched 8,960 official steps plus 4,000 random steps for the underlying tables. Seven tests passed, including independent enumeration of tiny cases. A separate copy reused installed dependencies and reproduced all main tables, the example and six weights. The last-test audit also reproduced separately. Checked the extracted download with NumPy and matched the demo's planning values at all four lengths, narrow layout, completed games and both branches of the opening comparison.

At seven the total gain over fixed is 1.420, with 0.839 late gain. The 0.011 gain over revision misses the target. An exploratory late-only pressure study supports a budget effect. Three full and three restricted imitation fits had a common ideal upgrade planner. Removing future test menus had little effect. The full network loses its late advantage under a changed graph prior despite better total points. The last-test intervention finds limited goal sensitivity, with few supporting schedules. Ordinary RL and repeated revision remain open. No private evaluation or publication.
