# What would make the benchmark convincing?

A high score by an agent that knows the hidden rules establishes that information matters. To show that an ordinary agent can acquire and exploit that information, vary what it can observe, remember and choose. Begin with the smallest configuration that permits these comparisons.

## One concrete test before scaling up

Construct two possible worlds with the same initial public evidence. Identify a decision for which the best choice differs between them. Show an action that can distinguish the worlds and quantify its immediate cost. Work through the subsequent decisions that can recover that cost.

On this small case, enumerate outcomes or solve a small decision tree where feasible. Compare the expected trial return of gathering evidence now with the best available alternative that forgoes it. Both choices may use later feedback. Change the remaining horizon, evidence quality or cost and check whether the preferred first action changes. If exact evaluation is infeasible, bound the comparison or use matched simulations and name the policies compared. Report the frequency of comparable opportunities under the ordinary generator.

This example is a diagnostic. Preserve the same public interface for general benchmarking. A permanently optimal first probe is a useful warning that the generator may reward a fixed script.

## Evidence to collect

| Question | Suggested comparison | Key confound to address |
| --- | --- | --- |
| Can experience improve later decisions? | Same adaptive agent retaining versus resetting memory between episodes, with the same episode index and budget | Later episodes may be easier even without learning |
| Can the agent infer a rule? | Test predictions or choices for an untried combination after informative versus matched irrelevant evidence | Memorizing the exact object, action or sequence |
| Does choosing what to learn matter? | Compare active choices with a matched passive or fixed exploration strategy using the same inference and exploitation rule | Extra actions, privileged signals or a stronger planner |
| Is the exploration purposeful? | Vary the value of information while preserving immediate incentives where possible. Measure both action frequencies and returns | A habitual first action, generic novelty bonus or lucky discovery |
| Does action order matter? | Contrast a short-horizon greedy reference with a planning reference given identical knowledge | Mixing improved information with improved planning |
| Is there meaningful difficulty and headroom? | Compare a strong simple heuristic, an adaptive reference and a privileged reference as one factor varies | An omniscient heuristic may still be suboptimal |
| Does competence transfer? | Report fresh instances and unseen combinations separately, with the same agent configuration | Overlap, equivalent permutations and rare or missing factors |

Choose implementations that fit the design. Reuse a single inference engine with different information or action-selection controls where possible. A small analytical or hand-coded adaptive reference is sufficient. Include a random sanity check and a credible non-adaptive baseline. A small learned baseline is useful if time permits. Distinguish evidence about the environment from evidence that a learned policy has mastered it.

## Measurement protocol

- Use development worlds for design. Before checking a candidate on fresh validation worlds, record its revision, hypotheses, contrasts, practical effect sizes, sampling plan and stopping rule. Keep the final test sample outside this phase.
- Pair methods on the same world draws. Separate random streams for generation, dynamics and policy. Match exogenous noise when valid. Never give a policy access to seeds or future draws.
- For each paired comparison, aggregate repetitions within world first. Report the sample count, mean difference and an uncertainty interval across independent worlds, for example a paired bootstrap. Report variability across independent training runs separately if learning is involved. Keep raw paired scores.
- Show a breakdown across difficulty settings. Inspect failed and unexpectedly easy instances. If validation results guide redesign, mark them as development evidence and use fresh draws for the next check.
- Log actual resets, transitions, elapsed time, memory, batch size and worker counts. Benchmark representative batch sizes and the whole loop with resets, policy decisions and bookkeeping. Separate first-run compilation or load time from sustained throughput. Label any five-minute projections as estimates.

## Integrity tests

Test deterministic reproduction given the same seed and actions, reward and termination rules, valid actions, reset boundaries, numerical bounds and independence of parallel worlds. Where both scalar and batched implementations exist, compare them on identical inputs. Verify that a clean agent cannot read the latent configuration through metadata, action masks, ordering or seed-derived identifiers. Deliberately try a cheap shortcut based on the public observations. Audit train and validation separation at the level of rules as well as seeds.

## Readiness decision

Finish with an evidence table linking each scientific claim to a test, result and remaining limitation. Choose one verdict.

- **Ready for review.** Reproducible, affordable, with evidence of experience-dependent improvement, transfer and a consequential exploration trade-off. No known shortcut explains the main results. State which regime merits freezing.
- **Needs revision.** Identify the failed or inconclusive comparisons, the most informative counterexample and the smallest useful change or test.
- **Inconclusive.** Specify the missing evidence, dependency or budget and the exact recovery point.

A completed investigation may have any of these verdicts. The researcher decides whether to freeze the benchmark. Leave the final evaluation and algorithm search untouched.
