# Mechanism

One world, one public target. Each SET changes one input. Each TRIGGER samples its ports once, comparing them to hidden binary polarities before applying AND, OR or two-port XOR. Ordinary gates overwrite their bit. Latches retain success. A fragile latch locks on failure. Locked targets cannot satisfy even a zero objective. Triggering a locked or already lit latch consumes time. RESET restores all-zero undamaged hardware and spends one reset. Every action spends one step. The first success pays one, including on the last step. Timeout pays zero.

Run `python3 -m mechanism.demo` for the public inspector. Enter an action number, press return for the next demonstration action, or type back or quit. Use `--auto --privileged` for the annotated recovery replay. The first trigger damages F. Reset, activate A, sample XOR and store it in the latch. Enable B, sample AND and trigger F. The inspector can see private rules only in privileged mode. Run `python3 -m unittest` for the standard-library tests.

The scalar API lives in reference/simulator.py. Pass only observe's return to agents. State contains public bits, damage, counters, last action and success. Wiring is visible by default. The mask encodes legal operations, budget and termination only. Agent memory survives physical resets and clears at the next world. Invalid actions raise.

## 3B · calibration stages

Each stage has inputs X and Y, hidden required settings u and v, a unary monitor X=u, a binary monitor (X=u AND Y=v) and a fragile output requiring that same pair and, if wired, its predecessor. The goal requires every output. A wrong output attempt locks it. In destructive mode monitors are themselves protected fragile latches with target zero. Reading either makes a reset necessary. Remembering the evidence through that reset is useful. Every generated world has a replayed private witness. Layout and polarity streams are independent. Public port order gives the roles even when component IDs are shuffled.

Run `python3 -m mechanism.reference.exact` for uniform four-world censuses and `python3 -m mechanism.study` for the six development screens. In the exact solver, blind shares one action list, fixed shares a script with feedback-dependent stopping followed by an optimal blind suffix, and adaptive can change every action. At each scripted step the solver retains all undominated vectors of attainable success counts across observation histories. Coordinates can independently choose to stop. All active branches have the same valid operations because only resets affect legality before termination. This search is exponential and intended for tiny worlds.

With five steps and no reset, trigger the unary monitor. Change X if necessary and trigger the binary monitor. Its outcome now tells you Y. Set Y if needed and trigger the output. This wins 4/4 versus 3/4 fixed and 1/4 blind. With six steps the fixed ceiling rises to 4/4. In destructive mode both monitors have zero first-action value without resets. With one reset and seven steps, adaptive again wins 4/4 against 3/4 fixed. Using a reset first wastes it and limits success to 1/4.

The sampled fixed agent uses both monitors at zero, with the same posterior elimination and decoder as adaptive. The entropy agent optimizes the input setting for each monitor in turn. Memory and forget use production attempts only. Policies can give up after irreversible failure. Counts in reference.csv measure actual actions up to stopping. Only the exact census proves a fixed ceiling. A short public algorithm solves every stage given enough budget. Adding independent stages alone cannot certify scientific reasoning.

## 3C · device simulator

On Linux with uv run `./mechanism/setup.sh` then `source .venv/bin/activate`. Use a fresh environment and `./mechanism/setup.sh cuda13` on a compatible NVIDIA driver (cuda12 is also selectable). Only CPU tested. Use `python -m pytest -q tests` and `python -m mechanism.benchmark --device cpu`. The latter runs one compiled 512-step warmup then three synchronized repetitions per batch. It samples legal actions on device and reinitializes individual finished lanes on their same worlds. It includes masking and action sampling, excludes training and times one-time host construction separately.

Use simulator.pack once for uniform-size batches. init_batch, observe_batch and step_batch accept those device arrays. Ports carry -1 padding. The device function freezes masked or completed lanes for compiled rollouts. The scalar debug interface raises on invalid calls. Never train from padded actions. Use --device gpu to require a working GPU rather than silently falling back.

## 3D · PPO

Run after setup and activation, from the repository root.

```bash
python -m mechanism.train --config configs/mechanism/tiny.toml --agent gru --updates 600 --out scratch/tiny
python -m mechanism.evaluate --checkpoint scratch/tiny
python -m mechanism.train --resume scratch/tiny --updates 100 --out scratch/continued
```

Other agents and configs in the development runs were mlp on tiny, mlp and gru on small (1200 updates), and gru on recovery (1200). All used seed 0. Checkpoints contain optimizer and RNG. Resume restores configuration and adds updates. Use separate output folders. Set --num-envs to change training batch. Use --samples 1024 on evaluate for larger configurations. Actions in the results are in canonical role order X,Y,unary,binary,output for each stage. The canonicalizer uses public wiring to relabel components before simulation. It deliberately removes arbitrary ID permutations, so this is not a test of learning permutation equivariance.

One PPO update samples 128 worlds with replacement from 512 generated training layouts (10000–10511), collects complete lifetimes, masks padding after terminal actions, then takes three full-batch clipped steps. Returns use gamma=1. Each reset spends time and preserves recurrent memory. There is no shaping or curriculum. Evaluation uses greedy actions and the entire tiny code census with new layouts. The latent code combinations are familiar. Monitor bits can serve as external memory even for the MLP.

## 3E · controlled evaluation

```bash
python -m mechanism.evaluation.adaptation --device cpu --out scratch/adaptation
python -m mechanism.evaluation.analyze scratch/adaptation > scratch/adaptation.json
```

The adaptation command reruns all 25 fits. Add --smoke for two-update wiring checks. The analyzer cross-checks every recorded greedy trajectory against the scalar simulator. Codes 0–3 mean 00, 01, 10 and 11. One row per seed, arm and code. Tiny and recovery use all four codes. Transfer uses two stages, training only on even total bit parity. All individual settings appear on both sides. Fresh wiring IDs are canonicalized. This is a finite census, not 1,000 independent mechanisms.

Reset ablation erases the GRU before processing the first observation after physical reset. Erase zeroes it at every step. Yoked measures replaying a complete action script from an independent uniform code draw, including chance matches, with no feedback. This weak control differs from the exact fixed-experiment ceiling. For response, pair worlds within an evaluation and find their first different public outcome. If a probe caused it and both can act again, compare their next actions. These pairs overlap. Their counts are descriptive. Short/long change horizon by -2/+3. Resets toggles the initial allowance between 0 and 1. No retraining on those conditions.

## 3F · scaling and crossed wiring

The binary sensor at stage i now tests its X and a publicly routed Y from stage j. Each Y serves exactly one binary sensor. The operation on the two match indicators is a hidden AND, OR or XOR. Outputs still use their own matching X and Y and any prerequisite output. Readings are repeatable in mixed worlds. Use the entity network when training on mixed wiring. It shares a stage encoder, includes messages from the routed neighbor, pools to one GRU and shares the action head. Other neural controls assume the original stage wiring. All are given public role alignment and the prerequisite-ready bit.

```bash
python -m mechanism.demo --config configs/mechanism/medium.toml --seed 40000 --policy mixed_adaptive
python -m mechanism.viewer > replay.html
python -m mechanism.benchmark --device cpu --stages 1 4 8 12 --batches 32 128 512
python -m mechanism.train --agent entity --config configs/mechanism/small.toml --seed 20 --updates 1000 --out scratch/entity
python -m mechanism.evaluation.scale --checkpoint scratch/entity --out scratch/scale
python -m mechanism.evaluation.curriculum --out scratch/curriculum
for size in medium large long; do
    python -m mechanism.train --agent entity --config configs/mechanism/$size.toml --seed 20 --num-envs 32 --updates 100 --out scratch/$size
done
```

Open replay.html locally. It shows all five recorded training seeds in the two one-stage cases, two references and both public and privileged views. For a directly reproducible example of the first GRU use the tiny training command above with `--seed 11 --updates 1000`. Use `--device gpu` for an explicit accelerator run on a compatible machine. Start with a small batch. Increasing --num-envs also changes the optimizer batch. Keep it fixed for matched experiments. A GPU run should include the device tests and end-to-end software and hardware timings before drawing speed conclusions.

Use `python -m mechanism.evaluate --checkpoint scratch/large --samples 128` to sample rather than enumerate larger or mixed worlds. The scale command tests a clean two-stage network without retraining. The separate short training probes time direct learning attempts. The curriculum command resets optimizer moments between blocks, preserves weights, and uses the same public policy on increasingly large clean worlds.

[Evidence and limitations](../reports/mechanism.md)

## M1 · does a longer chain require more inference?

After CPU setup, run the following from the repository root.

```bash
python -m mechanism.research.diagnose --root scratch/m1-smoke --smoke
python -m mechanism.research.diagnose --root scratch/m1 --out scratch/diagnosis
python -m mechanism.research.locality scratch/diagnosis > scratch/diagnosis.json
```

The second command trains 64 baseline fits and can resume completed fits from the same directory. Use a fresh directory after changing code. To replay the analysis alone, pass `results/adaptation/diagnosis` to the last command. Each training draw is uniform over all code vectors, sampled with replacement. The diagnostic uses the same complete support at evaluation. The stage scheduler compiles the one-stage greedy traces to a policy indexed by the public observation history. It restarts that policy for each stage in visible prerequisite order, spends at most five actions each and gives up when a stage fails. It has no access to the code at inference. The analysis checks that all shuffled-layout scores agree with the exact product prediction and that the recorded rollouts replay in the scalar model. Intervals describe training seeds only.

## M2 · deadline and locality audit

```bash
python -m mechanism.research.deadline > scratch/deadline.csv
python -m pytest -q tests/mechanism/test_deadline.py
```

[Interpretation](../reports/diagnostics.md). CSV columns are exact counts of winning assignments. Divide by draws. Blank earlier-policy columns denote conditions outside the earlier mixed study. Fixed and adaptive both optimize success within the class of policies that process independent pairs in sequence.
