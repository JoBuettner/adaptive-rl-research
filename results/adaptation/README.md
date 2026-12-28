# Mechanism Panel evidence

[Research report](../../reports/benchmark.md) · [Experiment commands](../../mechanism/panel/README.md) · [Data index](index.csv) · [Journal](../../RESEARCH_JOURNAL.md)

The index maps each raw result to its study, Python module, sampling protocol, the Git revision where the file was archived, and its SHA-256 digest. The archive revision includes the source available with the output. A run can have started on an earlier revision. For candidate definitions use the recorded [V2 and V3 plan](../../reports/panel-validation.md) at 7d1e042 and [V4 plan](../../reports/fixed-validation.md) at 63f674d. All of these data are public. Keep future private test draws separate.

| Question | Start with | Unit |
|---|---|---|
| When does evidence change the next action? | [Tiny comparison](panel/choice.csv) | Public history and remaining actions |
| What can a fixed sequence achieve? | [Six-label bounds](frontier/bounds.csv) | Orientation and deadline |
| What can adaptive experiments add? | [Six-label replay](frontier/replay.csv) | One bit per latent system for each strategy and orientation |
| Which measurements carried useful information? | [Trace audit](frontier/readout.csv) | One fit or analytical control on one draw |
| What transfers to a new goal? | [V3](replication/history.csv) | One fit and its paired history interventions |
| Does the advantage hold on new trees? | [V2](validation/graphs.csv) and [V4](validation/fixed.csv) | One layout integrated over all private assignments |
| Does memory help across orders? | [V2 sequences](validation/sequences.csv) | Sampled trial at one deadline |
| Are the sensors useful to the learners? | [Resampled rules](redraw/instruments.csv) and [fixed bank](transfer/instruments.csv) | Paired success masks on the same evaluation draws |
| What does training cost? | [Full runs](timing/training.jsonl) | One process, including startup and evaluation |

Keep mask and orientation fields as strings when reading CSV. For hexadecimal masks the least significant bit is trial zero. Trial order is specific to the study. For example, the six-label replay indexes settings in lexicographic order, then gate assignments. M21 instead indexes the sampled seed range. Never join these masks on bit position alone. The [mapping](../../mechanism/panel/fit_path.py) uses the public layout and the evaluator's hidden assignment.

Check the archived files from the repository root with standard-library Python.

```python
import csv
from hashlib import sha256
from pathlib import Path

root = Path("results/adaptation")
with (root / "index.csv").open() as f:
    for row in csv.DictReader(f):
        path = root / row["path"]
        assert sha256(path.read_bytes()).hexdigest() == row["sha256"], path
```

Recomputed timing and memory fields vary. Compare the scientific outputs separately when reproducing a study. The optional saved checkpoints are outside Git. Every study has a training or regeneration command.
