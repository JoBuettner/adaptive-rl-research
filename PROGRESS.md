# Current handoff

**[Variable Alchemy inventories](reports/alchemy-series.md)** · 2026-12-28 21:24 UTC start, no deadline. Completed exact comparisons, pressure sweep, transfer and [playable example](reports/alchemy-series.html). [Reproduce](results/alchemy-series/README.md) with `./alchemy/series/run.sh study` after setup. One revision nearly matches full adaptation. Keep as a diagnostic. Local uncommitted changes on codex/mechanism-adaptation from c87b82f, alongside previous local studies. No push or final test.

**[Alchemy acquisition study](reports/alchemy-acquisition.md)** · 2026-12-28 20:58 UTC, local c87b82f plus changes. Three CPU fits, 2,048 paired draws, [interactive diagnostic](reports/alchemy-choice.html) and [reproduction](results/alchemy-acquisition/README.md) complete. Keep separate memory and acquisition scores. The small diagnostic needs broader transfer tests before release. No push or final sample.

**[Symbolic Alchemy follow-up](reports/alchemy-learning.md)** · Local audit from c87b82f, 2026-12-28 15:49 UTC, no deadline. Completed three PPO fits, controls, exact comparisons and reproduction. [Instructions and evidence](results/alchemy-learning/README.md). Needs revision for claims about adaptive experiment selection. No private test or push.

**[Environment selection](reports/environment-selection.md) · development only.** CPU review and small pilots on 2026-12-28 from about 14:14 UTC with no fixed deadline. The default synthetic targeted active learning case is largely solved by fixed nearest tests. The new Load Test prototype needs revision before release. See [protocol](results/selection-screen/plan.md), [public interface](results/selection-screen/env.py) and report for reproduction. Existing benchmark unchanged. No training, final test or remote write.

**Mechanism Panel · needs revision before release.** [Current research report](reports/benchmark.md) · [Run the environment](mechanism/panel/README.md) · [Investigation log](#eight-hour-mechanism-investigation--log)

**Phases 1–3 complete · [Matched baselines and learnability](reports/baselines.md)** · [Rebuild the study](results/baselines/README.md). Code checkpoint 9eaae25 on `codex/mechanism-adaptation`. Last verified remote 88b01a0e64fadd0e270899dc2da8b90681f4d5a2, later work local. All 28 fits, 144 deadline conditions, 2,688 independent scalar replays and package checks completed. 125 tests passed on CPU, two GPU skips. Run `python -m mechanism.panel.baseline_view > selection-lab.html` for the offline viewer. The six-label 5/15/24 contrast is supported for the references and for imitation with exact public readout. End-to-end reward learning misses the effect. History lookup is a strong shortcut. Before a release, check new wiring patterns and history overlap. No private test used.

**Follow-up · [deadline and policy diagnostics](reports/pressure.md).** Code checkpoint 371ce3f on the same branch. Last verified remote 88b01a0e64fadd0e270899dc2da8b90681f4d5a2. Follow-up commits local. Reproduce both suites with the [checkpoint and training instructions](results/pressure/README.md). Eight new CPU runs, 110 tests passed, two GPU skips. All eight raw evaluation files reproduced exactly from an extracted code snapshot and the 48 packaged fits. The learned policies retained evidence but failed to gain from contingent experiments at nine actions. No final evaluation.

The eight-hour investigation ran on `codex/mechanism-adaptation`, branched from `codex/mechanism` at fd942f453a3515a1de3a59353b6fa456b35c87cb. Window 2026-12-28 01:50:08–09:50:08 UTC, including final recovery and verification. Previously verified remote revision f852479ec3864e0b2d3174fbfa2a5daadc3b0ff3. Use `python3 tools/verify_checkpoint.py` for the checkout's exact remote status. No changes to main.

- **Start here.** From the root on Linux run `./mechanism/setup.sh`, `source .venv/bin/activate`, then `python -m mechanism.panel.demo --long`. For the offline lab run `python -m mechanism.panel.viewer > lab.html`. Use `python -m mechanism.panel.evaluate` for a quick paired comparison. See [CPU timings](reports/panel-cost.md) and [all 65 data files](results/adaptation).
- **What to use.** The 15-action path is a diagnostic for experiment selection. Compare with the best fixed list and with a single revision after the initial sweep. Use the clean four-label example for selective evidence reuse. Multi-order scores can hide a fixed sweep. The small learned controls missed the harder transfer targets. Redraw private rules in training to avoid associations with specific layouts.
- **Checks.** All planned development and public validation runs finished. Clean checkout at 8235ee1 verified 102 tests, two GPU skips, both demos, paired evaluation, native smoke, HTML and chart. The final commits change evidence packaging and documentation only. Independent reconstruction of the six-label fixed lists, post-sweep replay and no-middle comparison matched. The optional checkpoint download was tested on all 288 Panel fits. No external files required for regeneration after setup. GPU and cold network installation times are unverified.
- **Next decision.** Test alternative first batches before the one allowed revision. Keep the final test and any algorithm search separate. The researcher decides when to freeze.

The following earlier handoffs record the state at each historical milestone. Their recommendations, local-only notes and deadlines applied at the time.

## Relay · earlier investigation

**Ready for review.** [Report and evidence](reports/relay.md) · [commands and public protocol](README.md) · [journal](RESEARCH_JOURNAL.md).

- Research branch `codex/benchmark-v1` from 6bc6b86. Previously verified d04967b5eeb53d957b16e6c4ceb196ef34aeb5b2. Verify this checkout with `python3 tools/verify_checkpoint.py`. No changes to main.
- Run window 2026-12-27 22:15:26 to 2026-12-28 00:15:26 UTC. Finished early around 22:34 UTC with about 101 minutes unused. No pending runs or unsaved deliverables.
- CPython 3.12.14, Linux, standard library. Run `python3 -m unittest`, `python3 -m relay.study` and `python3 -m relay.analyze scratch/smoke`. All 18 tests passed. R1 reproduced both studies from a clean clone.
- P0–P2 used development instances. V1 and T1 are complete and exposed at both sizes and both parities. Preserve them as historical validation. Treat them as development evidence for any revision they inform. No final sample or algorithm search.
- Next review the six-station regime, especially the small margin over acquisition scripts, parity split and costly depot failure. The researcher decides whether to freeze a revision before independently generating a private test sample.

## Symbolic Alchemy follow-up

Started 2026-12-27 23:13 UTC, using 00:15 UTC as a conservative local stop. Local follow-up from d4870c3. Check unmodified upstream, CPU cost including resets and whether simple public memory explains the scores. No new remote write requested. Keep Relay results unchanged.

Completed A1 around 23:23 UTC. [Report](reports/alchemy.md) and [setup](alchemy/README.md). Run `./alchemy/setup.sh`, `./alchemy/python.sh -m unittest alchemy.test_alchemy` and `./alchemy/python.sh -m alchemy.study`. All 88 upstream symbolic tests, four local checks and 18 Relay tests passed. A1 and timing seeds are exposed. No pending runs. Keep Relay for priced exploration and Alchemy for transfer and planning. Next review the null targeted-probe result before choosing a primary exploration metric. Follow-up commits are local. Last verified remote d4870c3, so the remote checkpoint verifier will report a difference until an authorized push.

## Causal diagnostics, Phases 1 and 2

Started 2026-12-27 23:38:54 UTC at 8914b55. Local planning cutoff 2026-12-28 00:15 UTC. Evaluate three upstream tasks and solve small diagnostic decision problems exactly. No new remote write requested. Keep the prior studies, final evaluation and algorithm search untouched.

Completed P12 on 2026-12-27 around 23:55 UTC. [Report](reports/probes.md) · [reproduction and interactive reader](probes/README.md) · [evidence](results/probes). Needs revision before any benchmark freeze. From clean source at 228cb28, 28 local tests passed and the full comparison reproduced in 94.49 seconds after setup. All 82 CausalVerse unit and statistical tests passed separately. The fixed-vs-adaptive gaps and nulls are development evidence. No pending runs or later-phase work. Follow-up commits remain local on codex/benchmark-v1. The last previously verified remote revision was d4870c3.

## Mechanism · milestones 3A–3F

Started 2026-12-28 01:12:30 UTC on new local branch codex/mechanism from 61b9c05. No user deadline. Planning checkpoint at 03:12:30 UTC. Validate each milestone before committing it separately. The local branch and bundle preserve rollback points. No remote write was requested. Keep the final test sample untouched.

3A validated with python -m unittest and python -m mechanism.demo --auto. See mechanism/README.md.

3B from 7cfdf56. Exact and sampled outputs in results/mechanism. The adaptive gap exists only for selected budgets, and the known calibration structure is easy for a hand-designed controller.

3C from 2b0d2f4. Use mechanism/setup.sh for the device path. CPU verified, GPU unmeasured.

3D from b37e491. CPU PPO trained both neural controls and verified checkpoint continuation. Development curves and evaluation traces in results/mechanism/learning. The 3E contrasts are recorded in RESEARCH_JOURNAL.md.

3E from 6058050. The GRU beats the fixed ceiling in the tiny clean task. The destructive and withheld pair studies failed to show the same behavior. See results/mechanism/adaptation.json and runs.csv.

3F complete around 2026-12-28 01:33 UTC. [Mechanism report](reports/mechanism.md) · [setup and reproduction](mechanism/README.md). Needs revision before any freeze. The shared policy failed at larger scales. The mixed hand-written comparison shows an adaptive advantage at intermediate budgets. GPU replay remains unverified. No 3G release or final evaluation. All work is local on codex/mechanism. The previous branch remains at 61b9c05.

| Restore point | Commit | Validation before commit |
|---|---|---|
| 3A | 7cfdf56 | 31 tests and recovery demonstration |
| 3B | 2b0d2f4 | 34 tests, exact and sampled reruns |
| 3C | b37e491 | 37 tests and batched CPU measurements |
| 3D | 6058050 | 39 tests, five training runs and continuation check |
| 3E | 70aa957 | 42 tests, 25 fits and scalar replay of evaluation trajectories |
| 3F | Branch tip at handoff | 47 passed, GPU test skipped, clean setup and training reproduction |

To inspect any milestone without moving the branch, use a separate worktree, for example `git worktree add --detach ../mechanism-3b 2b0d2f4`. For the complete history from the bundle use `git clone -b codex/mechanism <bundle-path> mechanism-recovered`.

## Eight-hour Mechanism investigation · log

- Window 2026-12-28 01:50:08–09:50:08 UTC. Keep this deadline across continuations. Reserve the closing half hour for verification, reporting and recovery.
- New branch `codex/mechanism-adaptation` from `codex/mechanism` at fd942f453a3515a1de3a59353b6fa456b35c87cb, verified against origin before branching. The user authorized milestone commits and pushes to this new branch only.
- First reproduce the collapse, separate exploration, credit assignment and representation effects, and test transfer using public structure. Then test stronger controls for feedback-dependent behavior, recovery and shortcut use. Keep the environment interface and terminal reward intact. Reserve fresh evaluation worlds for locked comparisons. No final release or private test.
- On continuation check the latest entries here and in RESEARCH_JOURNAL.md, git status and active processes. Use the existing .venv with one BLAS thread. Keep only compact evidence in Git.

- 01:55 UTC, scope confirmed. Keep the focus on environment design and validation, using policies to diagnose the task. M0 verified at c24d0f9. No research on new algorithms. M1 training under scratch/adapt/m1 uses 64 CPU fits and resumes by completed fit.

- 01:59 UTC. Latest previously verified revision c24d0f9. M1 runner, scalar replay and scheduler checked in alongside M2 [exact deadline audit](reports/diagnostics.md). M1 still running on CPU, see scratch/adapt/m1.log. 54 tests passed, one GPU-only skip. The fixed control closes much of the original gap. Plan an environment revision to make evidence overlap across decisions.

- 02:18 UTC. Previously verified 2f03303. M3 [panel prototype](mechanism/panel/README.md) and [tiny exact evidence](reports/panel.md) added. Shared labels, unmeasurable goal combinations, new orders within a trial. Keep separate from the original stage family. CPU scalar and exact tests pass. Next measure trainability, separate physical resets from changed goals and audit generalization to fresh layouts.

- 02:25 UTC. Previously verified 698a459. M1 complete. [Report and curves](reports/diagnostics.md). M4 batched simulator matches the scalar model and uses the existing PPO baselines on [three configurations](configs/panel). CPU tests 64 passed, two GPU skips. 128-fit development study started around 02:22 UTC. Check scratch/adapt/m4.log. Run python -m mechanism.panel.learning --root scratch/adapt/m4 --out results/adaptation/learning to resume by completed fit only if no process is active. The overall deadline remains 09:50:08 UTC.

- 02:44 UTC. Previously verified 3e6971d. M5 local-information audit shipped with an optional count of absolute references. M4 training study continues under scratch/adapt/m4. Next measure how much a finite-budget observer can gain from choosing tests adaptively in the harder structure. M5 uses development graphs only.

- 03:18 UTC. Previously verified 21fe2b5. M4 trainability study complete. M6 [path ceilings](results/adaptation/structure/paths.csv) and M7 [order study](results/adaptation/orders/summary.csv) complete. [Report](reports/panel.md). M8 learner study started 03:15 UTC. Recheck scratch/adapt/m8.log and scratch/adapt/verify.log, plus active processes before resuming. Use python -m mechanism.panel.transfer --root scratch/adapt/m8 --out results/adaptation/transfer and python -m mechanism.panel.verify results/adaptation/structure/paths.csv scratch/adapt/replay only if the corresponding job is no longer active and incomplete. 73 tests passed, two GPU skips. Planned stop on new M8 fits by 07:50 UTC. Deadline unchanged at 09:50:08 UTC.

- 03:44 UTC. Previously verified a39d2d3. Full M6 scalar verification passed including the exact fixed scripts. M8 training still active under scratch/adapt/m8. M9 will use the completed small-path checkpoints for counterfactual prior-history replay. The cloud study deadline remains 09:50:08 UTC.

- 04:06 UTC. M9 and M10 measured on the small path conditions. [Counterfactual history and retry results](reports/panel.md). M8 tree fits remain active. Use the original deadline. Next validate strong goal-directed fixed experiments and transfer on fresh graphs, benchmark throughput and prepare a concise user walkthrough. Previous verified a39d2d3.

- 04:10 UTC. Previously verified 5ef724d. V2 and V3 [validation plan](reports/panel-validation.md) locked. M8 study still active. Validation uses separate fresh seeds. Allow CPU time for the twelve-label reference runs, then reserve the final half hour for handoff at 09:50:08 UTC.

- 04:37 UTC. Previously verified 7d1e042. Running M8 and V2 in separate processes. Check scratch/adapt/m8.log and scratch/adapt/v2.log. V2 can resume via python -m mechanism.panel.validation --root scratch/adapt/v2 --out results/adaptation/validation. After M8 run python -m mechanism.panel.history --replicate --root scratch/adapt/v3 --out results/adaptation/replication. Summarize M8 and V2 separately using python -m mechanism.panel.results with their output directories. Original 09:50:08 UTC deadline remains active.

- 05:11 UTC. Previously verified 913b2e7. M12 [offline lab](mechanism/panel/README.md) complete. Generate with python -m mechanism.panel.viewer > lab.html after setup. V2 and M8 continue as above. Next audit overlap under label and sensor permutations, then run V3 after M8. Keep the 09:50:08 UTC deadline.

- 05:13 UTC. Previously verified 2033297. [Tree overlap audit](results/adaptation/transfer/overlap.csv) completed. M13 asks if it ever pays to give up immediate success to investigate for a future goal, using the existing small exposed paths. M8, V2, V3 status as at 05:11 UTC.

- 05:21 UTC. Previously verified 506b2e9. M13 [future-information test](results/adaptation/invest) complete, with little advantage from sacrificing the present goal. Investigating how many experiment choices need to depend on readings in the longer endpoint paths. M8 and V2 continue, V3 queued for after M8. Deadline 09:50:08 UTC.

- 05:24 UTC. Previously verified 0695073. M14 [two-stage control](results/adaptation/structure/two_stage.csv) complete. High six-label scores need very little revision after the first sweep. Next check other absolute-instrument counts. M8, V2, V3 scheduling unchanged. Deadline 09:50:08 UTC.

- 05:25 UTC. Previously verified f5e10c2. M15 started. See scratch/adapt/m15.log, scratch/adapt/m8.log and scratch/adapt/v2.log. Resume M15 with python -m mechanism.panel.depth --root scratch/adapt/m15 --out results/adaptation/structure if inactive and incomplete. V3 still follows M8. Deadline 09:50:08 UTC.

- 06:06 UTC. Previously verified e1548af. M15 [gate count sensitivity](results/adaptation/structure/depth.csv) complete. M16 will revisit the six-label path with two absolute instruments. V2 on final block, M8 final fits, V3 still follows M8. Deadline 09:50:08 UTC.

- 06:10 UTC. Previously verified f29ba9a. [V2 public validation](reports/panel-results.md) complete. M16 fixed and replay processes under scratch/adapt/m16bounds and scratch/adapt/m16replay. Check both logs. If replay ever gets ahead of the fixed calculation resume it after bounds via python -m mechanism.panel.frontier --root scratch/adapt/m16replay --bounds scratch/adapt/m16bounds --out results/adaptation/frontier. M8 nears completion. Next run V3 under scratch/adapt/v3. Preserve the 09:50:08 UTC deadline.

- 06:14 UTC. Previously verified 9265757. V4 [follow-up plan](reports/fixed-validation.md) locked. Run python -m mechanism.panel.fixed_audit --exe scratch/adapt/subsets --root scratch/adapt/v4 --out results/adaptation/validation/fixed.csv after M16 bounds. The native helper is compiled locally. V3 still follows M8. Deadline 09:50:08 UTC.

- 06:27 UTC. Previously verified 63f674d. M8 complete. V3 active (scratch/adapt/v3.log). M16 fixed-list worker followed by V4. M17 frozen replay and M18 training sampler comparisons planned after V3. See journal. Deadline unchanged.

- 06:30 UTC. Previously verified fbe04c2. M17/M18 code tested. After V3, use python -m mechanism.panel.banks --root scratch/adapt/m8 --out results/adaptation/transfer/bank.csv then python -m mechanism.panel.transfer --redraw --root scratch/adapt/m18 --out results/adaptation/redraw. Check processes before resuming. Next V4 starts after M16 bounds. Deadline 09:50:08 UTC.

- 06:51 UTC. Previously verified 9717034. M16 verified and M17 complete. V3 and V4 running, see scratch/adapt/v3.log and scratch/adapt/v4.log. Start M18 after V3. Run window stays 01:50:08–09:50:08 UTC.

- 07:05 UTC. Previously verified 330e655. [V3 replication](reports/panel-results.md) complete. V4 and M18 active. See scratch/adapt/v4.log and scratch/adapt/m18.log. Next prepare isolated CPU measurements, clean-checkout reproduction and handoff. Deadline 09:50:08 UTC.

- 07:09 UTC. Previously verified 656a2eb. New [paired evaluation API](mechanism/panel/README.md#run-a-paired-experiment) and benchmark entry points. V4 and M18 still active. Run isolated python -m mechanism.panel.benchmark and python -m mechanism.panel.benchmark --fits scratch/adapt/fits after both jobs. Deadline 09:50:08 UTC.

- 07:40 UTC. Previously verified 3b13e74. [V4 stronger fixed control](reports/panel-results.md) complete. M18 and clean-clone reproduction under scratch/adapt/repro are active. Save time for the isolated timing commands once both finish. Deadline 09:50:08 UTC.

- 07:43 UTC. Previously verified 6231dcc. M18, M19 and the clean-clone reproduction are active. Inspect scratch/adapt/m18.log, m19.log and repro_*.log. M20 uses python -m mechanism.panel.banks --instruments --root scratch/adapt/m8 --out results/adaptation/transfer/instruments.csv and the same command with scratch/adapt/m18 and results/adaptation/redraw/instruments.csv after all fits. Time the isolated CPU runs after the other jobs. Deadline 09:50:08 UTC.

- 08:17 UTC. Previously verified 85e91e7. M19 and the M8 instrument substitution results complete. M21 active in scratch/adapt/m21.log alongside M18. M20 still needs the M18 checkpoints after training. Then run isolated timing, final report and clean verification. Deadline 09:50:08 UTC.

- 08:29 UTC. Previously verified 2e0f37b. [M21](reports/panel.md#m21--what-did-the-learner-actually-find-out) and trace diagnostic complete. M18 remains active. Run the M20 instrument audit on its checkpoints, then measure isolated CPU performance. The closing half hour begins at 09:20 UTC.

- 08:39 UTC. Previously verified 5a4b310. M18 and M20 complete, all fits included. [Tree learning and reading substitution](reports/panel.md#m18--redraw-the-hidden-rules-on-each-exposure). Timing is active in results/adaptation/timing, fits under scratch/adapt/fits. Next finish the report and reproduce from a clean checkout before 09:50:08 UTC.

- 08:52 UTC. Previously verified 8235ee1. [Current report](reports/benchmark.md) and [CPU measurements](reports/panel-cost.md) ready. The 8235ee1 verifier matched the remote and warned about the ongoing untracked timing files. Those are included with the report. Clean reproduction runs under scratch/adapt/final-check. Inspect scratch/adapt/final-*.log and active processes on continuation. Deadline 09:50:08 UTC.

- 09:14 UTC. Previously verified 8545e08. [Data index and verification](results/adaptation/README.md) complete. The clean-clone tests, demos, two examples using seed 201, restored checkpoints and continuation match. Check final-bounds, final-frontier, final-middle and final-resume under scratch/adapt for the remaining clean runs. Only reporting, verification and recovery remain.

- 09:33 UTC. Previously verified f852479. All research comparisons and clean replays complete. The index, recommendations and reproduction commands are at the top of this file. Remaining time is for recovery and independent checks of the exported ZIP and bundle. No new development runs or changes to the task.

## Deadline and policy diagnostics · follow-up

Started 2026-12-28 10:10 UTC from verified 88b01a0 on codex/mechanism-adaptation. No new user deadline or push request. Use 11:10 UTC as a local planning limit. Build a reusable paired diagnostic for known public tasks, support variable training horizons and check the distinction between reacting, remembering and selecting valuable experiments. Keep the hardware, reward and learner fixed. All previous studies remain exposed.

Completed development and verification by 10:28 UTC. The deadline sweep, early stopping controls, memory interventions and bank checks are documented in [the follow-up report](reports/pressure.md). No training remains active.

## 2026-12-28 · Phases 1–3

Started 10:54 UTC at 0e87464 on codex/mechanism-adaptation. User requests completion without a time allocation or deadline. No additional remote write requested. Keep the hardware, public inputs and sparse objective fixed. Audit the fixed vs adaptive opportunity across sizes and orientations. Train matched systematic and adaptive policies on fresh assignments. Isolate inference, experiment choice and combined learning. Development evidence only, no final sample.

## 11:08 UTC · progress on the three phases

09ebd56 contains the complete 144-cell deadline study (2,528 layout rows). New code runs paired fixed and adaptive fits, decoder controls, imitation and lookup. Under scratch/phases, fits holds training state and scored holds evaluation summaries and trajectories. The combined report will distinguish the exact generator, disjoint development systems and the smaller number of training seeds. No release decision or private evaluation.

## 11:15 UTC · completed phases 1–3

All training and evaluations finished. The packed scores, per-fit metrics and paired contrasts matched a rebuild from the download byte for byte. A complete CPU training rerun reproduced fixed seed 501 exactly. The report and data index at the top supersede earlier next-step notes.
