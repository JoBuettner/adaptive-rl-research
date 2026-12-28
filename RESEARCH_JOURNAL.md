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
