# Deadline and policy diagnostics

[Findings](../../reports/pressure.md) · [Run one policy](../../mechanism/panel/README.md#vary-the-deadline-and-inspect-a-policy) · [Evaluator](../../mechanism/panel/pressure.py) · [Interventions](../../mechanism/panel/policy_checks.py)

Development evidence only. Both suites include deterministic greedy decisions. The new [eight CPU runs](training.csv) used 22,997,130 actual training transitions and 510 seconds summed over processes, including initialization and the ordinary post-training evaluation. Each run used 4,000 batches of 128 trials with three PPO epochs, width 32 and no shaped reward. Timings are descriptive, some runs overlapped tests. The earlier 32 tiny and eight path fits come from M4 and M21.

## Reproduce from the 48 fitted models

From the repository root, activate the environment after running `./mechanism/setup.sh`. With the optional checkpoint archive, use Bash and new output directories.

```bash
unzip pressure-checkpoints.zip -d scratch/fits
python -m mechanism.panel.pressure --checkpoint scratch/fits/{gru,mlp}-varied-* \
    scratch/fits/40? --out scratch/replay/tiny
python -m mechanism.panel.pressure --suite path --checkpoint scratch/fits/10? \
    scratch/fits/bank-10? --out scratch/replay/path
for suite in tiny path; do
    for f in results/pressure/"$suite"/*.csv; do
        cmp "$f" "scratch/replay/$suite/${f##*/}"
    done
    gzip -dc "results/pressure/$suite/trials.csv.gz" | cmp - "scratch/replay/$suite/trials.csv"
done
```

## Regenerate the models

The following commands use the original M4 and M21 routines. M4 trains additional historical conditions that are unnecessary when the earlier fits already exist. Reuse an existing M4 or M21 folder by skipping the corresponding command. The new runs always require fresh folders.

```bash
python -m mechanism.panel.learning --root scratch/m4 --out scratch/m4-scores
python -m mechanism.panel.fit_path --root scratch/m21 --out scratch/m21-scores.csv
for seed in 401 402 403 404; do
    python -m mechanism.panel.run --config configs/panel/path.toml \
        --deadlines 5 7 9 14 --seed "$seed" --updates 4000 --out "scratch/new/$seed"
done
for seed in 101 102 103 104; do
    python -m mechanism.panel.run --config configs/panel/path_6x15.toml \
        --samples 1024 --seed "$seed" --updates 4000 --out "scratch/new/bank-$seed"
done
python -m mechanism.panel.pressure --checkpoint scratch/m4/{gru,mlp}-varied-* \
    scratch/new/40? --out scratch/new/tiny
python -m mechanism.panel.pressure --suite path --checkpoint scratch/m21/*/carry \
    scratch/new/bank-10? --out scratch/new/path
```

## Reading the files

- **checkpoints.csv** contains the seed, network, training split, budgets and SHA-256 of each fitted state file. Names 401–404 are new tiny fits. Names 101–108 on path use redraw. The bank prefix denotes training on the same assignments every time. M4 varied training uses budgets 3, 5, 7 and 9.
- **trials.csv.gz** has one row per system, deadline and controller. Read it with Python's `gzip.open(path, "rt")` and `csv.DictReader`. Tiny draw indices follow `exact.cases(True)`. Path draws are seeds 81000–81127. Action codes follow [the hardware table](../../mechanism/panel/README.md#rules). **summary.csv** averages over systems. Fixed uses the certified scripts in the earlier [tiny](../adaptation/panel/tiny.csv) and [path](../adaptation/frontier/bounds.csv) studies. Path sample means can differ from full reference scores.
- **Tiny action values.** Compare the best READ now to the best SET or delivery now. Each continuation can still adapt. Strictly positive differences count toward `useful`, negative toward `costly`. The rates are total reads in each subset divided by the number of such decisions, blank for no opportunities. Agents visit different histories. `missed` and `unnecessary` are the expected losses from choosing the worse class. `sensor`, `dial` and `delivery` give the additional loss within the selected class. Summed over the trajectory and averaged over the 64 systems, these five numbers equal optimal success minus actual success. A zero advantage can include several equally good moves.
- **Tiny experiment sequences.** `branching` is the minimum fraction of traces incompatible with any one list of sensor and dial pairs, allowing early stopping. `tree` and `best_used_list` allow optimal delivery, shortest movements and early stopping on the original test tree and its best individual list. Their signed difference is `selection_gain`. Repeated tests remain in the lists.
- **interventions.csv** records the unforced first action and forced AB responses. `natural` indicates starting with AB. `responds` checks if the two responses differ. `optimal_pair` checks if each is optimal and `forced_regret` measures lost probability under optimal continuation. Remaining fields describe the overwritten-reading experiment. Each success mask uses 256 bits, least significant first, in order of sensor AB then BC, dial X then Y, then census index. `tv` is the total variation distance between next-action distributions after the memory swap. `changed` counts greedy changes. `decoded` uses centered input and a ridge penalty of 0.001, one example per distinct history. `randomized` marginalizes the swap using the exact conditional probabilities in `policy_checks.pairs`.
- **familiarity.csv** holds 512-bit masks, least significant bit first, for seeds 80000–80511. Fresh assignments use 420000–420511 in order. The unrelated condition uses the original instruments with each fresh target. For the matched training comparison subtract fresh from original within each fit, then subtract the corresponding redraw difference at the same seed. The report uses `mechanism.panel.results.paired` with critical values 3.182, 2.365 and 2.131 for four, eight and sixteen fits. For the separate draw uncertainty, average across fits before applying the same function to the 512 paired differences with critical value 1.96.
