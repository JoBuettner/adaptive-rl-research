# Working agreement for this repository

Read RESEARCH_GOAL.md, VALIDATION.md and PROGRESS.md before starting. On continuation, inspect Git status, recent history and the latest entries in DECISIONS.md and RESEARCH_JOURNAL.md. Preserve unrelated work. The user's current prompt sets the time budget and authorizes any remote writes.

## Run the investigation

- Work autonomously through design, implementation, measurement, critique and revision. Make routine decisions and record consequential ones. Reserve time for a working prototype and validation. Keep the literature pass focused.
- Record the start and deadline in Coordinated Universal Time (UTC). For a two-hour run, aim for a working vertical slice by minute 45 and reserve the last 15 minutes for reproduction, reporting and recovery. These are planning guides. Stop early if the deliverables are complete. Bound subprocesses by the remaining time. Do not start a fresh budget on automatic continuation.
- Use the assigned Cloud machine and CPU only. No paid services, additional machines, public deployments or unrelated repository changes. Use isolated dependencies. Verify runtime limits and prefer a small number of workers. Do not assume that a background process survives a task interruption.
- Keep the research brief stable. Log any deviations, uncertainties, null results and failures. Do not select worlds or metrics after seeing results to make the benchmark appear successful. Keep the final test set and later algorithm search separate.
- Keep outputs lean. Track source, tests, environment setup, configurations, small raw results and reports. Exclude credentials, environment dumps, virtual environments, caches, downloaded external trees and large binaries. Put transient output under scratch/ or artifacts/. Keep reproducible compact evidence under results/.

## Make work recoverable

When the launch prompt authorizes writes, use only the designated research branch of this repository's origin. Never push to the default branch, force-push, rewrite remote history or merge on the user's behalf.

1. Check the current commit, branch and working tree. Verify the intended origin without displaying credentials. For a first run create the research branch from the starter commit. If the branch already exists, fetch and inspect it first. Resume the matching work from the latest verified revision, preserving local changes. If the remote has unrelated or conflicting changes, keep the work local and report the conflict.
2. Update PROGRESS.md early with the approach and deadline. Checkpoint this first useful change to establish whether remote storage works. Then checkpoint at meaningful milestones such as prototype, validation and report. During longer work aim for roughly 20 to 30 minutes between checkpoints when work has changed.
3. Stage only reviewed files explicitly, inspect the staged diff and commit. Push the committed revision to the authorized branch. For the standard prompt, the command is `git push origin HEAD:refs/heads/codex/benchmark-v1`. Run `python3 tools/verify_checkpoint.py` after pushing. It reads the remote branch and compares its hash to local HEAD. Check untracked and unstaged files separately. The verifier never pushes.
4. If the remote is unavailable, approvals prevent a write or the verification fails, continue independent work. Retry a transient failure without overwriting remote changes. Keep local commits and create a downloadable snapshot of the reviewed files before finishing. For a fully committed tree, use `git archive --format=zip --output=../benchmark-recovery.zip HEAD`. Inspect the archive contents. If commits are unavailable, package explicitly reviewed files directly. Include any required uncommitted deliverables. Return a download link if supported and state exactly what remains local.
5. The handoff should identify the branch, verified remote hash or failed check, uncommitted work, the report and reproduction commands. A commit cannot contain its own final hash. Record the last previously verified revision in PROGRESS.md and report the final hash in the response.

## Finish

Return a concise account of what was built, what the evidence establishes, what remains uncertain and the verdict. Distinguish actual experiments from projections. If time runs out, preserve the best runnable state and give the exact next command. Do not wait for a positive result.
