# Research journal

No experiments have been run in this repository. Append entries in time order. Reuse the identifier in the corresponding results directory. Group related runs when they answer one question.

## Entry template

- Identifier, UTC time and source revision
- Question, prediction and a result that would challenge it
- Design change, comparison and controls
- Command, configuration, seed scheme and split
- Resources, elapsed time and number of independent worlds
- Measurements, uncertainty and links to raw evidence
- Unexpected outcomes, failures and alternative explanations
- Decision and next test

## P0 · 2026-12-27 22:19–22:20 UTC · results/pilot

Prototype in the commit adding this entry (parent 91fcf86). Single process, CPython 3.12.14. Inspected upstream symbolic Alchemy, XLand-MiniGrid, bsuite and Tiger code/docs. arXiv abstract and PDF returned 403. No upstream performance comparison. Exact solver found a fee-5 reversal (one vs two repeated orders, uniform target). Ran python -m relay.run and seven unit tests, all passed. Exploratory 160 even worlds per size then 500 per size (overlapping first 160), horizon 12, keys dev/{n}/{i}, no training. Reproduce the larger attack from this revision with python -m relay.pilot. Fixed and timed have constant fee 4, others have ordinary fees. Pilot is exploratory, no precision target or formal timing.

Expected cheap coverage to be vulnerable to wasted scans. In fact rush (scan any previously unread endpoint, source first) got 72.10 vs active 73.08 at n=4 and 63.11 vs 64.89 at n=6. Both use posterior route planning. Fixed vs timed gave 59.45 vs 60.75 and 49.52 vs 51.40. A near-tie with such simple acquisition weakens the exploration test. Next constrain scans and attack again. All these draws remain development only.
