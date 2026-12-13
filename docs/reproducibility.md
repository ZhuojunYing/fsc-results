# Reproducibility details

## Base model

The full controller uses the joint six-way ordinary policy, independent deadline readout and dense continuous quadratic transition logits on the raw observation. The hidden reward support is `(-4, -3, -2, -1, 1, 2, 3, 4)` on each arm, with all 512 worlds equally likely and reward normalizer 2.34375. Gaussian noise is unclipped for the registered SD4/SD6 configurations. The controller has one categorical label and receives no clock during ordinary decisions.

The portable recipe uses the historical GH128 mixed-call tabu search plus protected/released Adam. It uses 2,048 training worlds, refreshed on completed trials, and retains cumulative milestones 5,000, 10,000 and 20,000. It selects by expected checkpoint-bank utility from 5,000 independently simulated continuous-observation trials. The recipe starts each slot fresh, including slots that originally continued an earlier study. The original search, optimizer and numerical helpers live in `model/base_training/`. Recreating archived controller scores requires their producing checkpoints and bank seeds.

## Stationary sampling transfer

The stationary decoder aggregates reference occupancy at ordinary decision depths 1–29. Unvisited labels use the uniform joint prior. Five arm features are shared across arms and labels. Fitting updates only the conditional arm-selection weights. Frozen Gaussian transition integration and hypothetical VOI integration are separate calculations with their own checks.

Individual weights are chosen on the 5,000-trial checkpoint bank and audited on 10,000 validation trials. Pooled weights use complementary 15/15 seed folds for each capacity and noise level. Each fold includes a separate pooled-across-capacities actor with 75 training controllers. The 24 actors each use three starts. Three selection-eligible checkpoints are at updates 1666, 3332 and 6666. Each held-out test uses 20,000 trials. Zero-shot transfer applies the five learned arm weights and preserves the target's memory, ordinary stopping probabilities, terminal choices and deadline readout. The mandatory first observation uses the learned arm distribution. Changing the sequence of visited memory states can still change the average number of observations. Summaries label same-controller, held-out same-K, and cross-K pairs.

## Matched replay and closed-loop acquisition

The memory study uses seeds 1–5. Both methods use the same independent 16-bin lookup receiving initializer for each SD/K/seed, with no donor weight copying. Each receiver has its own memory, stop and terminal choice parameters.

| Replay allowance | K4 | K8 | K16 | K32 | K64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SD4 | 4× | 4× | 4× | 1× | 1× |
| SD6 | 1× | 4× | 1× | 1× | 1× |

A 1× replay fit uses 200 epochs and batch size 256 (25,600 minibatch updates), gradient clipping and Adam. Replay histories are independent across the 32,768 training, 5,000 checkpoint, 10,000 validation and 20,000 test episodes. The replay objective marginalizes the receiving label, stopping and terminal action on each recorded prefix. The primary test tables report independent sampled execution with exact replay expectation as a check.

The closed-loop fit makes 6,666 Adam updates against the dynamic program for the frozen time-indexed sampling table. The donor's first-arm distribution is used at depth zero. When donor and receiving reference are the identical full FSC, the donor's subsequent arm table is used directly in the receiving label space. Otherwise, the receiving reference's ordinary alive-world belief goes through the donor's conditional memory distribution under forced continuation. The frozen table is derived before receiver training. At evaluation, the trained receiver's current label indexes this table, its fresh observation drives the lookup router, and its own stop and terminal choices determine when and what to report.

Fresh banks use a documented deterministic namespace. You can pass an explicit `--namespace` when registering either analysis to use other independent streams. Internal artifacts are NPZ or JSON. Trusted fit resumes also contain an authenticated Python optimizer checkpoint. The branch excludes legacy pickle import aliases, old studies and archived trained checkpoints.
