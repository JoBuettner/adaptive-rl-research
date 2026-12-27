# Can an agent learn how an unfamiliar world works while acting in it?

Build a small, fast family of environments for studying how an agent uses experience in a new world. A successful agent should be able to infer hidden rules, combine what it learns and sometimes accept a short-term cost to make better decisions later. The central design challenge is to make these behaviors useful while keeping repeated CPU experiments inexpensive.

The research product is the benchmark, its reference agents and evidence about what it measures. The next project will optimize algorithms against a fixed release. Leave that search for a separate task.

## What to preserve from Alchemy

Start from the scientific properties of [Alchemy](https://arxiv.org/abs/2102.02926) and inspect its [symbolic implementation](https://github.com/google-deepmind/dm_alchemy). Identify the closest alternative for the proposed mechanics. [XLand-MiniGrid](https://github.com/dunnolab/xland-minigrid) is one useful comparison for generated rules. Record accessible sources, relevant prior art, costs and unresolved questions.

Compare the case for reusing, simplifying or replacing an existing environment. Prefer the least complex design that meets the research needs. Document provenance and licenses for any reused code. If a dependency or paper is unavailable, state what remains unverified and continue independent work. A claim of greater speed needs a like-for-like measurement. A claim of novelty needs a substantive comparison.

Preserve four capabilities in the benchmark.

- **Structured inference.** Several hidden factors jointly affect outcomes. Evidence from one interaction helps predict the result of a different, untried interaction.
- **Strategic action sequences.** At least some rewards depend on an ordered sequence of choices. Include a way to distinguish planning from a one-step greedy response.
- **Active information gathering.** There are decisions where a lower immediate payoff can buy useful evidence. The benefit varies with what the agent already knows, the cost or the remaining horizon.
- **Transfer within a world.** Rules stay fixed across several short episodes. The situation changes between episodes so that replaying a memorized action sequence is an incomplete solution.

The domain, objects, action semantics, state representation, reward structure, generator, number of episodes, implementation and reference policies are open design choices. Symbolic observations and batched simulation are sensible starting points. Aim for an environment a human can understand from a single annotated trajectory.

## Interaction protocol

A **world** is one draw of hidden rules and any persistent structure. A **trial** is the entire interaction budget in that world. An **episode** is one short problem within a trial. Define exactly which variables change at each boundary, including the treatment of random noise, memory, observations and time limits.

An ordinary agent receives public observations, its own actions, rewards and boundary signals. Document any additional public information. It can carry memory or parameter updates between episodes in the same trial. On a new world restore its starting parameters, optimizer, memory and other task-specific state. Separate privileged reference information from the public interface.

The primary score is mean undiscounted total reward per trial across fresh worlds, counting every interaction, including exploration. Give agents equal budgets within each condition. Report conditions separately when horizons or reward scales differ. Track reward by episode and diagnostic behavior independently from the primary score.

Provide generators for new instances of familiar rule combinations and for held-out combinations of individually familiar factors. Audit duplicates and equivalent encodings. Label any stronger distribution shifts separately. Start with a small configuration where the consequences of information can be checked directly, then vary at least one source of difficulty without simultaneously changing all other factors.

## Practical target

Design for four CPU equivalents and 16 GiB of memory with no accelerator. Measure actual limits on the current machine. Aim for a useful five-minute candidate experiment including training or adaptation and evaluation. This is a feasibility target to calibrate. Report what actually fits, including setup and evaluation overhead. Record both raw environment throughput and the full agent loop. A cheap simulator can still yield an expensive learning problem.

## Deliverables to create

1. A runnable environment, reproducible configuration, dependency specification, automated tests and a small demonstration with a step-by-step explanation of the hidden rules and public evidence.
2. Reference agents, diagnostic interventions and a reproducible evaluation runner. Provide a quick smoke test and a command for the reported study. Keep first-run setup explicit.
3. Compact, machine-readable per-world results, benchmark timings, seeds, configuration identifiers, source revision and enough metadata to reproduce each comparison.
4. A concise report in `reports/benchmark.md` covering the design, closest alternatives, evidence for each capability, uncertainty, costs, failure modes and recommendation. Include at least one informative success or failure trajectory and direct links to supporting files.
5. An updated handoff with the readiness decision from [VALIDATION.md](VALIDATION.md). Check that a clean checkout can reproduce the smoke test. Identify any external files or missing verification.

If the proposed task collapses to a shortcut, retain that finding and revise the design. A documented negative result with a runnable counterexample is a useful outcome.
