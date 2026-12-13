# Reproducibility details

## Base model

The full controller uses the joint six-way ordinary policy, independent deadline readout and dense continuous quadratic transition logits on the raw observation. The hidden reward support is `(-4, -3, -2, -1, 1, 2, 3, 4)` on each arm, with all 512 worlds equally likely and reward normalizer 2.34375. Gaussian noise is unclipped for the registered SD4/SD6 configurations. The controller has one categorical label and receives no clock during ordinary decisions.

The portable recipe uses the historical GH128 mixed-call tabu search plus protected/released Adam. It uses 2,048 training worlds, refreshed on completed trials, and retains cumulative milestones 5,000, 10,000 and 20,000. It selects by expected checkpoint-bank utility from 5,000 independently simulated continuous-observation trials. The recipe starts each slot fresh, including slots that originally continued an earlier study. The original search, optimizer and numerical helpers live in `model/base_training/`. Recreating archived controller scores requires their producing checkpoints and bank seeds.

## Stationary sampling transfer

The stationary decoder aggregates the original controller's alive occupancy after observations 1–29, then normalizes over joint worlds at each memory label. Labels below the occupancy threshold use the uniform joint prior. Frozen transitions `G[m,i,r,j]` integrate the continuous router over Gaussian observations with adaptive tolerances `1e-10` and `1e-11`. Calibration retains the tighter kernel and the repeat-integration certificate. K64 can resume completed row blocks. GH128 is the quadrature used to train the original full controller.

The arm features, in order, are mean reward minus the best current mean, probability of being best with ties split, reward SD, one-observation value of information (VOI), and single-arm value of perfect information (VPI). Stopping uses an intercept, best current mean, maximum arm VOI, maximum single-arm VPI, all-arm VPI, and the gap between the top two means. Features use the stationary joint belief and normalized payoff units. VOI integrates the hypothetically retained observation separately from router integration and is verified with composite 0.03125 quadrature.

A softmax over the five arm-feature scores gives conditional sampling probabilities. A sigmoid over the six stop features gives the stopping probability. At ordinary decisions the joint sample actions have total mass equal to the continuation probability. Terminal actions use the learned stopping probability times the original controller's conditional choice distribution. The first observation uses the actor's conditional sampling at label zero. The deadline uses the original terminal readout. Calibration and the native reference both use the original controller's acquisition policy.

Fold membership is determined by a shared seed-slot permutation with RNG seed 20261210. Each fold holds out 15 of 30 controllers per SD/K and uses the other 15 for fitting and selection. The universal actor uses all 75 training controllers per fold and SD. The complementary folds give one out-of-fold prediction per target seed for each compared donor capacity. The two folds share controller cohorts.

Adam makes one update from the equally weighted mean gradient across the training controllers. The learning rate is .03, with 6,666 updates and 20,000 charged objective calls per start. Start 0 uses zero arm weights and a stop intercept of `log(.05/.95)`. The other two starts use independent registered Gaussian perturbations of the same untrained vectors. The 5,000-trial checkpoint bank provides diagnostics. Selection compares the three starts at updates 1666, 3332 and 6666 using the mean 10,000-trial validation utility on the training controllers. The lock records all 24 selected actors and their checkpoint hashes before held-out testing.

The 1,800 transfers apply both learned weight vectors to the frozen target features. The 300 native references use the corresponding target's original sampling and stopping policy. Each target has its own independent 20,000-trial bank, shared across its comparisons. Continuous observations use the target router. Reward averages over the terminal-choice probabilities conditional on the sampled path. Certification compares each simulated metric with the per-world integrated expectation using five standard errors and an additive `1e-4` tolerance. Per-target reports retain each check. Fold and combined matrices use exact population reward, observations and utility, with counts for missing and failed evaluations. Paired means compare each target's matching-K actor with the other capacity-specific actors, universal actor and native reference.

## Matched replay and closed-loop acquisition

The memory study uses seeds 1–5. Both methods use the same independent 16-bin lookup receiving initializer for each SD/K/seed, with no donor weight copying. Each receiver has its own memory, stop and terminal choice parameters.

| Replay allowance | K4 | K8 | K16 | K32 | K64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SD4 | 4× | 4× | 4× | 1× | 1× |
| SD6 | 1× | 4× | 1× | 1× | 1× |

A 1× replay fit uses 200 epochs and batch size 256 (25,600 minibatch updates), gradient clipping and Adam. Replay histories are independent across the 32,768 training, 5,000 checkpoint, 10,000 validation and 20,000 test episodes. The replay objective marginalizes the receiving label, stopping and terminal action on each recorded prefix. The primary test tables report independent sampled execution with exact replay expectation as a check.

The closed-loop fit makes 6,666 Adam updates against the dynamic program for the frozen time-indexed sampling table. The donor's first-arm distribution is used at depth zero. When donor and receiving reference are the identical full FSC, the donor's subsequent arm table is used directly in the receiving label space. Otherwise, the receiving reference's ordinary alive-world belief goes through the donor's conditional memory distribution under forced continuation. The frozen table is derived before receiver training. At evaluation, the trained receiver's current label indexes this table, its fresh observation drives the lookup router, and its own stop and terminal choices determine when and what to report.

Fresh banks use a documented deterministic namespace. You can pass an explicit `--namespace` when registering either analysis to use other independent streams. Internal artifacts are NPZ or JSON. Trusted fit resumes also contain an authenticated Python optimizer checkpoint. Selected base checkpoints and actor weights are produced by the workflows above. Existing artifacts can be supplied through their matching source receipts.
