# Does remembering improve the next experiment?

**Use intermediate deadlines to test experiment choice. Redraw hidden rules during training.** On the smallest task we can prove when it pays to choose the next experiment using the last result. The recurrent policies retain that result and sometimes change their actions. In this study their experiment choices did not outperform the best single list of tests each policy already used.

[Run the diagnostics](../mechanism/panel/README.md#vary-the-deadline-and-inspect-a-policy) · [Data and reproduction](../results/pressure/README.md) · [Environment overview](benchmark.md)

## When time pressure helps

The public order is AC. Both dials start at zero. Each action can set one dial, read AB or BC, or deliver. A correct delivery earns one, a wrong one ends the trial and a timeout pays zero. A fixed strategy commits to the sequence of instrument and dial combinations. It can still interpret every reading, stop early and choose its answer. This gives memorized routines a strong chance.

| Actions | Best fixed list | Optimal adaptive | Advantage | Earlier GRUs (16) | Pilot GRUs (4) |
|---:|---:|---:|---:|---:|---:|
| 5 | 46.88% | 46.88% | 0 pp | 34.67% | 43.36% |
| 7 | 51.56% | 57.81% | 6.25 pp | 34.67% | 44.53% |
| 9 | 70.31% | 82.81% | 12.50 pp | 34.67% | 44.53% |
| 14 | 100% | 100% | 0 pp | 33.01% | 44.53% |

All [64 hidden systems](../results/pressure/tiny/summary.csv) are equally likely at every deadline. At five actions, enough time for a useful second round of tests is scarce. At fourteen, a single list can solve everything. Nine leaves room for a follow-up and makes its choice consequential. The earlier GRUs trained at 3/5/7/9, the pilot at 5/7/9/14. All had 4,000 PPO updates and greedy evaluation. Seeds and training distributions differ, so the score difference does not identify a training effect. All these systems have been exposed.

**A decision to inspect.** Force the first measurement to be AB at 00. Among the 32 systems where it lights up, compare the next moves. Each number counts successes with optimal continuation.

| Starting budget | Set X to one | Read BC | Best next move |
|---:|---:|---:|---|
| 7 | 19 | 16 | Set X to one |
| 9 | 23 | 27 | Read BC |

When AB stays dark, BC is best at both deadlines. Sixteen of the 20 GRUs respond differently to dark and light at nine actions. **Zero of 20** change their next action between seven and nine for either reading. Eleven start with AB on their own at nine actions. The forced decision tests one particular response and can take an agent off its usual path.

## Three different questions about memory

Force three actions. Read one sensor at 00, change either dial to one, then reread the same sensor. The first result is overwritten. There are four such prefixes, giving 256 trajectories at each deadline. At action four we can pair histories with opposite first results but identical current public observations, deadlines and prefix actions. Intervene on the incoming recurrent state and finish in the original world.

| Nine actions | First bit decoded | Next action changes on swap | Intact success | Randomized success | Intact gain, pp |
|---|---:|---:|---:|---:|---:|
| Earlier GRUs | 99.22% | 14.84% | 27.03% | 26.81% | +0.21 ± 0.28 |
| Pilot GRUs | 100% | 31.25% | 28.22% | 27.50% | +0.72 ± 1.37 |
| Feedforward controls (16) | 50% | 0% | 26.07% | 26.07% | 0 |
| Optimal continuation | — | — | 69.53% | 57.81% | +11.72 |

1. **Retention.** A linear ridge decoder trained on the other three budgets predicts the overwritten bit from memory. Each budget has 16 distinct balanced public histories. Chance is 50%. The history templates recur across budgets, so this is a narrow representation check.
2. **Influence.** Swap in the memory from the opposite first reading. A changed greedy action shows that the old evidence affects behavior. The swap replaces the whole state. It cannot localize a particular neuron or establish intent.
3. **Benefit.** Randomize the old result independently of its true value conditional on the prefix and current display. Average the two possible continuations with their exact conditional frequencies. This removes its information without always providing the opposite result. For the optimal reference, solve the continuation with and without the first result. Exact wins fall from 178 to 148 of 256. The learned effects are small and uncertain. These are [forced-history results](../results/pressure/tiny/interventions.csv), separate from ordinary play.

## Does changing experiments improve the evidence?

Extract every sequence of instrument and dial combinations from ordinary play. Use the policy's tree of tests or choose the best one of its observed lists in advance across all systems. Give both the shortest dial movements, optimal early stopping and optimal delivery. This isolates the potential of the test choices from delays and delivery mistakes. A negative difference means that committing to one of the policy's own lists would have worked better.

| Nine actions | Policy's tree | Best list it used | Difference |
|---|---:|---:|---:|
| Optimal adaptive | 82.81% | 70.31% | +12.50 pp |
| Greedy reference | 71.88% | 68.75% | +3.13 pp |
| Earlier GRUs | 34.96% | 35.94% | −0.98 pp |
| Pilot GRUs | 44.53% | 46.88% | −2.34 pp |
| Feedforward | 29.10% | 29.10% | 0 pp |

Of the 20 GRUs, 15 tie and five lose. Even perfect decoding of the earlier GRUs' actual readings with free delivery would give only 34.96%, close to 34.67% observed. The bottleneck is **which evidence they collect and when they stop**. A positive tree gain alone would be insufficient to establish that the environment requires branching. At fourteen actions the optimal tree beats its own best observed list by 6.25 points, yet a different fixed list solves every system.

## Is the policy exploiting familiar worlds?

On the six-label, 15-action path, keep 512 training layouts in order, including repeated orientations. Replace the private settings and instrument types. Then keep the new delivery target while supplying instrument results from the original system.

| Training | Original bank | Fresh rules | Fresh target with unrelated readings |
|---|---:|---:|---:|
| Fixed 512 systems, seeds 101–104 | 47.66% | 28.56% | 25.24% |
| Redraw on each exposure, same seeds | 31.35% | 28.42% | 23.97% |
| Redraw, all eight earlier fits | 29.98% | 27.32% | 23.00% |

Fixed-bank training produced a 19.09-point familiarity gap. Redraw produced 2.93 points on the same four seeds. The paired difference is **16.16 ± 6.60 points**. This supports a shortcut tied to the bank. Many systems share each visible orientation, so the result does not imply exact recall of individual worlds. With redraw the original bank is a control because the hidden rules were generated afresh during training. Across eight redraw fits, relevant readings helped by 4.32 ± 1.08 points. The unrelated condition breaks the shared rules and can also change familiarity with the readings. [Paired masks](../results/pressure/path/familiarity.csv)

On [128 separate paired draws](../results/pressure/path/summary.csv), the eight redraw fits averaged 2.94, 3.39 and 4.42 reads at 10, 15 and 24 actions. Success was 26.27%, 27.73% and 27.83%. More time mostly produced more predictable reads. These policies trained only at 15. The [full reference comparison](benchmark.md) at 15 is 67.81% fixed versus 85.62% with adaptive choices after a sweep. That sweep result is an attainable lower bound on adaptive performance.

## Limits and recommendation

All results are exploratory. Intervals are approximate paired 95% t half-widths over training seeds conditional on these systems. Tiny covers its prior exactly. The 512 path draws are shared across fits. Varying draws instead, with fits fixed, gives approximate 95% half-widths of 4.55 points for the paired familiarity difference and 3.06 for the redraw reading effect. Neither interval captures both sources jointly.

Keep nine and fifteen actions as diagnostic conditions, with tighter and generous controls. Test whether a controller's chosen experiments improve success over a strong fixed list and whether it changes decisions at known reversals. Keep the current reward. The benchmark still needs a learned baseline that benefits from contingent experiments on fresh systems. We have evidence that the environment rewards those choices and that the present controls often miss them. We have no evidence here of deliberate scientific reasoning in a learned policy.
