# A benchmark for rapid online adaptation

The first Cloud task is to design, implement and challenge a benchmark for reinforcement learning (RL). A later task will search for learning algorithms against a reviewed, fixed version. The starter contains a research brief and a checkpoint verifier. It intentionally leaves the mechanics and software stack up to the researcher.

## Launch once

1. Extract the archive at the root of the intended private repository. If any paths already exist, merge their contents and preserve any existing instructions. Include the hidden `.gitignore`. Commit and push the starter to your chosen starting branch.
2. Connect that repository to Codex Cloud with write access if available. Start a task from the commit containing these files. No install script is required for the starter. A Python 3 interpreter and Git suffice. Allow access to public papers, source repositories and package registries if appropriate.
3. Use the prompt below in the Cloud task. Where supported, prefix it with `/goal`. Otherwise paste it as an ordinary task. The first run uses a two-hour wall-clock budget. Change that duration in the prompt if needed.

## Launch prompt

```text
Design, implement and empirically validate a CPU-efficient benchmark for rapid online adaptation in unseen environments. Read AGENTS.md, RESEARCH_GOAL.md, VALIDATION.md and PROGRESS.md. Own the mechanics and technical decisions. Investigate existing alternatives, prototype, test for shortcuts and revise based on evidence. Complete the environment phase only.

Use up to two hours of wall time including setup and reporting. You may create and push meaningful checkpoints only to codex/benchmark-v1 on this repository's origin. Verify each push. If remote writes fail, continue locally and provide a downloadable recovery archive. Finish with the evidence, limitations, reproduction commands, branch, verified commit and readiness verdict. Do not start algorithm discovery.
```

## Recover or continue

Check the remote branch for the reported commit. Open the latest PROGRESS.md there. A local commit, a chat message or a published environment alone is insufficient for recovery. Download any fallback archive promptly and store it outside the task. An archive made with Git contains the tracked snapshot, without the commit history.

Start the next Cloud task from the research branch or its verified commit. If uploading a recovered snapshot into a new repository, commit the snapshot first. Use the following prompt for another bounded session.

```text
Resume the environment study from the latest verified checkpoint. Read AGENTS.md, RESEARCH_GOAL.md, VALIDATION.md, PROGRESS.md and the latest journal and decision entries. Verify the branch and reproduce the last completed check before extending the work. Use up to two more hours. You may push only to origin's codex/benchmark-v1 branch, without rewriting history. Preserve earlier evidence and mark any used validation instances as development data for future revisions. If the benchmark is ready for review, stop and summarize it. Do not begin algorithm discovery.
```

## Files

| File | Purpose |
| --- | --- |
| [RESEARCH_GOAL.md](RESEARCH_GOAL.md) | Scientific objective, design freedom and deliverables |
| [VALIDATION.md](VALIDATION.md) | Comparisons, interventions and evidence for a readiness decision |
| [AGENTS.md](AGENTS.md) | Operating boundaries, verified persistence and handoff |
| [PROGRESS.md](PROGRESS.md) | Current state and recovery point |
| [RESEARCH_JOURNAL.md](RESEARCH_JOURNAL.md) | Append-only record of attempts, including failures |
| [DECISIONS.md](DECISIONS.md) | Design rationale and changes to the protocol |
| [tools/verify_checkpoint.py](tools/verify_checkpoint.py) | Read-only check of the remote branch against the local commit |

Keep the final test sample outside the development repository. After review, choose an immutable benchmark revision and generate the final evaluation instances independently. The later algorithm search can use development feedback without seeing the final test set.
