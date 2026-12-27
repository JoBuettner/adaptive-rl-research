# Symbolic Alchemy · CPU evaluation

[Study plan](plan.md) · [Results and limits](../reports/alchemy.md) · [Official upstream](https://github.com/google-deepmind/dm_alchemy/tree/68a26254b5c0f15e84fa0c15d66bf0c626ede8e0)

From the repository root on Linux x86-64, use Bash, Git and uv (tested 0.13.9). Initial setup needs HTTPS for GitHub, Python packages and potentially uv's managed Python download. No Docker service, Unity, GPU, external test data or manual credentials needed. Keep this environment separate from Relay.

```bash
./alchemy/setup.sh
./alchemy/python.sh -m unittest alchemy.test_alchemy
./alchemy/python.sh -m alchemy.study
./alchemy/python.sh -m unittest dm_alchemy.symbolic_alchemy_test
```

The default smoke evaluates three development seeds per level and takes a few seconds. The upstream tests also exercise their ideal observer and take longer. NumPy deprecation warnings in upstream code are expected.

```bash
./alchemy/python.sh -m alchemy.study --study --out scratch/reproduce-a1
./alchemy/python.sh -m alchemy.breakdown scratch/reproduce-a1
./alchemy/python.sh -m alchemy.timing --out scratch/timing-a1.json
cmp scratch/reproduce-a1/worlds.csv results/alchemy/worlds.csv
cmp scratch/reproduce-a1/summary.json results/alchemy/summary.json
```

The full run uses two CPU workers. Timings use one. The output path is overwritten on a rerun. Keep assertions enabled. Use a clean export or checkout, since a local file shadowing dm_alchemy could interfere. A ZIP export records null for local revision and cleanliness. The pinned upstream revision is checked independently. The [setup script](setup.sh) fetches the source into scratch/symbolic/source, installs Python 3.11 packages from [requirements.txt](requirements.txt) into scratch/symbolic/env311 and generates the official protobuf bindings there in the source checkout. It avoids upstream's legacy setup.py. No upstream source is modified or distributed. Upstream is Apache-2.0. The Docker Python dependency is imported even for symbolic use. Run setup again to refresh the isolated environment.

## Protocol

[study.py](study.py) uses the upstream slot interface with 20 steps per trial, 10 trials per episode. One paired world per row. All policies start fresh for each seed. Only [the privileged planner](oracle.py) accesses latent state. The evaluator separately reads chemistry for clustering and checks. [Public agents](agents.py) receive the observation and trial and step counters. Trial boundaries follow from the fixed budget. These controls need no extra reward input because each stone's base value is visible. The 39 floats contain three five-feature stone slots and twelve two-feature potion slots. Action 0 waits. For zero-based stone s, action 1+13s deposits and 2+13s+p uses potion slot p. Unused steps are explicit no-ops.

CSV fields include level, integer seed, independent policy key, chemistry and inventory fingerprints, constraint count, each policy's total and space-separated ten-trial curve, first four probe/passive actions and known potion pairs after them. Monotone is the privileged optimum disallowing decreases, detours counts trials where this restriction strictly reduces the maximum. All scores count every intervention. Output files include run metadata, summary and a descriptive breakdown by constraint count. Timing output includes the actual transition counts, wall times and reset cost. No score in these files is private test data.
