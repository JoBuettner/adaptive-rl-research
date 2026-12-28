# Current handoff

**Ready for review.** [Report and evidence](reports/benchmark.md) · [commands and public protocol](README.md) · [journal](RESEARCH_JOURNAL.md).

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
