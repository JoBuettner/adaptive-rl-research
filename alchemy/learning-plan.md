# Does reward-only recurrent RL select useful experiments in Symbolic Alchemy?

Development audit starting 2026-12-28 15:49 UTC on c87b82f. No deadline, private evaluation or remote write. Prior hand-coded evidence is exposed. Use the existing CPU environments and fixed upstream revision. Review original implementations, then test one modest, newly trained recurrent PPO baseline. This is a feasibility study with no parameter search or claim of matching paper budgets.

- Use the rotated random-bottleneck distribution, all graph counts. Preserve payoffs, 10 trials and 20 steps. Merge identical potion types, mask empty slots, end a trial by padding with waits. Generate tables from upstream. Check selected action trajectories and observation equivalence against real simulator steps. No hidden information to the learner.
- Compare ordinary total score against clearing recurrent state every trial and replacing state at each trial boundary with that from an independent chemistry. Compare early/late reward, temporary decreases, reuse of known bad directions and behavior by graph difficulty. An intact advantage suggests useful history. Clearing alone may introduce unfamiliar states.
- Test selection by playing the opening actions chosen in another chemistry with exactly the same initial public inventory on trial 1. Change only potion mapping and graph for the donor. Replay the same number of initial decisions including deposits or stop. Recipient sees true outcomes throughout and acts normally afterwards. Look for an advantage from contingent actions in trials 2–10, where no resources carry over. Separate the immediate trial. This intervention can also change the distribution of memories. It cannot establish intent.
- Build an exact small horizon intervention with legal Alchemy moves and bankable stones. Test when an informative action costs points now but changes a future allocation. Distinguish constructed opportunities from their frequency and value in ordinary play. Do not select or drop natural worlds based on performance.
- Record final training and evaluation settings after development checks, before fresh evaluation. Keep external models, the custom task family and the release set untouched.

## Locked CPU run

Development speed checks with 50 updates (23, 24), then train seeds 41–43 for exactly 1,500 PPO updates each. Batch 64 fresh episodes per update, three full-batch passes, no checkpoint selection. Use stochastic actions, matched random keys within contrasts. Use 1,024 audit seeds 871000–872023, one paired rollout per fit and world. Donors for the four-decision opening retain rotation, stone map and inventory. Replace trial-boundary states from independent episodes. Require 5 episode points for a practically interesting memory gain, 2 later points for the opening, with paired 95% intervals excluding zero. Report each fit and across-world means after averaging fits. Evaluate every fit, including failures. No claims of significance across the training population. Keep separate diagnostic scores for the exact fixture.
8bf552c634b5c276699b5290c6b7fceac5f707804b88162af12439bb86608cb2  alchemy/learn.py
15b4243b22a1f7776ff282c08b9e6fa0cff00be8971bc447bd1d550f0ef60b42  alchemy/tables.py

## Exact two-hypothesis diagnostic

Before inspecting any results use 1,024 independent seeds 881000–882023 with ordinary rotated random-bottleneck inventories and graph prior. Give the reference the true stone map, rotation, graph and unordered pair of possible potion mappings. One is true. The alternative exchanges the first two color pairs' axes, preserving latent signs. With unchanged public prior this is an equiprobable pair. Separately test a graph ambiguity, holding all mappings fixed and choosing a distinct alternative graph uniformly within its constraint count (open graph has no ambiguity and contributes zero). Use independent alternative RNG. Both models remove much of the original uncertainty.

For each trial solve the best expected score without distinction S, with a distinguishing experiment I followed by full exploitation, and with full information O. Keep all compatible actions, including detours. Score a current-trial maximizer who learns on ties against an upper bound allowed to foresee inventory draws but not the hidden bit. Report free, costly and impossible distinction, average gain or bound, and fractions of episodes with a strict advantage. A two-point mean advantage would motivate the small test as a standalone benchmark. Validate the calculation against independent brute force and upstream play. The comparison explicitly measures the extra benefit of looking across trials, not within-trial testing or the whole game.

## Exploratory pressure check

The uncapped map upper bound was zero on this sample and graph preview gained 0.013 points. Reuse these now-exposed development cases to check whether limiting potion applications per trial to 1, 2 or 4 makes the same comparison more discriminating. Keep the 12-vial inventory and deposits. Report all caps, no new training. Preview is an optimistic bound. Also report the feasible strategy that is willing to spend up to one expected point to distinguish when another trial remains. It sees no future inventories.

## Sensitivity check

Replay the prior study's hand-coded carry and reset policies on the same audit worlds to check the sensitivity of the interventions. Use actual slot order from RNG. For the opening, exchange the donor chemistry while preserving all public vials, scores and stone coordinates initially. Track first-trial and later score differences. A good memory controller could still have no benefit from contingent opening moves in later trials. This is a supplemental control.

The two file hashes above refer to the training run before code formatting and lint cleanup. The replay check used the final source and the saved weights.
