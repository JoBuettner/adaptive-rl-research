# Reproduce the Symbolic Alchemy audit

[Report](../../reports/alchemy-learning.md) · [Study record](../../alchemy/learning-plan.md) · [Runner](../../alchemy/reproduce.sh)

Use a Linux x86-64 checkout with Bash, g++, Git, uv and internet access for setup. The training code uses the repository's existing JAX environment on CPU. Keep pinned DeepMind code and generated bindings in their own Python 3.11 environment. No accelerator, Unity or Docker daemon required. Run from the repository root with assertions on. Setup and the scripts write to .venv and scratch. The scripts replace previous outputs under scratch/chem.

```bash
./alchemy/setup.sh
./mechanism/setup.sh cpu
./alchemy/reproduce.sh smoke
./alchemy/reproduce.sh train
```

The smoke includes the exact solver tests and one small fit. The full command runs seeds sequentially and compares CSVs against this directory. The downloaded ZIP also contains p41.npz through p43.npz under scratch/chem. With these after setup, use `./alchemy/reproduce.sh replay` to skip training. Reproduction assumes identical numerical libraries and CPU arithmetic. A changed JAX platform or CPU can change sampled training trajectories. The measured three jobs used `taskset -c 1`, 2 and 3 concurrently, one seed each. Initial run on c87b82f plus the local files in this bundle, upstream 68a26254b5c0f15e84fa0c15d66bf0c626ede8e0. See the seed and source notes in the study record.

## Files

- audit.csv contains one row per fit and evaluation draw. Scores use raw points. Rules encode potion map, stone map, graph and rotation for evaluator diagnostics only. Columns use the prefixes play, reset, replace or yoked. First, later and last refer to trial 1, total trials 2–10 and trial 10. The curve holds all ten. Changed means the forced and ordinary first four actions differed. Counts include spent potions, actual decreases, negative directions after a public sign revelation, pairs learned after four decisions and positive directions among the first potion choices on trials 2–10. Negative directions can serve a detour.
- audit.json contains per-fit summaries and averages. Differences are normal play minus intervention. Arrays give the estimate and 1.96 times its standard error across independent world draws after averaging over fits. The primary comparisons are vs_reset_total, vs_replace_total and vs_yoked_later. Intervals describe these fitted policies. There is no adjustment for multiple exploratory comparisons.
- control.csv contains the public heuristic references. first_gain and later_gain compare carry with the donor opening. The controls retain slot ordering. The neural agent sees type counts. Both can always use any remaining type.
- train*.json records training decisions, worlds, timing and peak process RSS in KiB. history*.csv contains sampled batch reward and active decisions per world per update. overlap.json reconstructs the exact training rule codes from the generation keys. Within each fit and difficulty, arrays hold draw count, mean return and mean play minus reset. Equivalent encodings are untested.
- map.csv and graph.csv give expected points on two-hypothesis fixtures with naturally drawn inventories. The last four columns hold ten trial values each. safe2 and experiment2 are doubled expected rewards. Experiment value −1 indicates no distinguishing action sequence. oracleA and oracleB are the original and alternative fully informed totals per trial. For each cap, preview and spend columns with a numerical suffix are **gains** over maximizing current-trial reward with informative tie breaks. Unsuffixed preview is the uncapped total. pairs.json covers uncapped comparisons, including the open graph where both graph hypotheses coincide.

The official implementation is downloaded separately under Apache-2.0. No third-party model weights or source trees are bundled. These development results do not use the release sample.
