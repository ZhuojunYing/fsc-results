# Sampling and memory in finite-state controllers

## Overview

We study how memory capacity shapes information acquisition in a noisy three-arm bandit. Arm rewards are fixed within an episode and observed with independent Gaussian noise. A finite-state controller (FSC) uses one of `K` memory labels to choose an arm to sample, update its memory, decide when to stop, and make a terminal choice. Utility is normalized reward minus the cost of every observation, including the required first observation.

The full FSC learns all four policies. Sampling-policy transfer asks whether acquisition learned on one set of FSCs generalizes to held-out memory systems. Memory-policy training asks how a receiver adapts its memory, stopping, and choice under a frozen belief-to-arm policy.

## Installation

Use Python 3.11 and run the commands from the repository root.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
export JAX_PLATFORM_NAME=cpu JAX_ENABLE_X64=1
python -m model.main train --help
~~~

The trainers use CPU float64. Figure generation uses base R.

## Full FSC training

The quadratic router maps the continuous observation to transition logits, integrated using 128-node Gauss–Hermite quadrature. The lookup router learns a transition row for each of 16 prior-predictive observation bins and integrates their Gaussian probability masses analytically. An independent seed initializes the router and policy parameters. The quadratic FSC uses a joint sampling and choice head with a separate deadline head. The full lookup FSC factorizes sampling, stopping, and choice and has its own deadline head.

~~~bash
python -m model.main train --router quadratic --K 16 --sigma 4 --seed 1
python -m model.main evaluate --router quadratic --K 16 --sigma 4 --seed 1
python -m model.main train --router quadratic --K 16 --sigma 4 --seed 1 --resume
~~~

| Option | Meaning | Default |
| --- | --- | --- |
| `--router` | Memory transition model | `quadratic` |
| `--K`, `--seed` | Memory labels and initialization seed | 4, 1 |
| `--sigma`, `--horizon`, `--cost` | Observation SD, observation cap, and cost per observation | 4, 30, .01 |
| `--optimizer` | Tabu search with Adam refinement for quadratic; Adam for lookup | Determined by router |
| `--learning-rate`, `--budget` | Adam step size and final charged objective-call allowance | .03, 20,000 |
| `--config`, `--base-dir` | Optional model/training JSON and output root | Router-specific |

No trained inputs are required. Each fit writes its resolved configuration, optimizer state, and selected and intermediate checkpoints under `runs/base/SD4/K16/seed1` for the example above. Lookup fits use `runs/base_lookup`. Evaluation prints population reward, observations, and utility. Add `--output FILE` to save them.

## Sampling-policy transfer

The MLP takes the posterior over 512 worlds for the current memory label and observation count, scaled by 512. The required first observation uses the stationary belief at label zero. Two He-initialized 8-unit ReLU layers produce sampling and stopping logits. The shared network evaluates all six arm permutations and averages the restored arm logits and the stop logits before applying softmax and sigmoid. Calibration integrates the frozen quadratic memory router and decodes the original FSC's joint beliefs.

At an ordinary stop or the deadline, the Option D rule chooses the arm with the largest posterior mean reward, using the receiving FSC's stationary belief for its current memory label. The rule splits probability equally among ties. Sampling-only uses this rule for training, checkpoint selection, and transfer. The native full-FSC reference retains its learned choice policies.

A capacity-specific actor trains on 15 controllers at one SD and capacity. A universal actor pools the training controllers across capacities at one SD. The complementary fold exchanges the training and held-out seeds. Each actor compares three independent optimization starts on its training controllers. The selected actor transfers zero-shot to held-out controllers across capacities.

~~~bash
python -m sampling_only.main train --K 16 --sigma 4 --n-train 15 --n-test 15
~~~

| Option | Meaning | Default |
| --- | --- | --- |
| `--K`, `--sigma` | Actor training capacity or `universal`, and observation SD | Required capacity, SD 4 |
| `--fold` | Train one complementary fold | Both folds |
| `--n-train`, `--n-test` | Controllers per SD/K in each side of a fold | 15 and 15, with equal sizes |
| `--steps`, `--learning-rate` | Adam updates per start and step size | 6,666, .03 |
| `--base-dir`, `--registry`, `--cache-dir` | Base fits, registered cohort, and calibration root | `runs/base`, `runs/sampling/sources.json`, `runs/calibrated` |
| `--config`, `--workers` | Optional experiment JSON and CPUs for K64 calibration | Shipped experiment, 1 CPU |

Training loads the registered quadratic checkpoints and prepares missing calibrations. Actor directories contain resolved settings, weights, and selection records. If you already have a registry for actors trained with the original FSC choice policies, use a new path such as `--registry runs/sampling_option_d/sources.json`. Existing calibrated kernels and beliefs can be reused. Use the sampling workflow's separate `calibrate`, `pool`, `lock`, `transfer`, and `summarize` commands for full-cohort runs.

## Memory-policy training

The receiver learns its memory updates, stopping, ordinary choice, and deadline choice. A frozen sampling-only MLP maps the receiver's current belief to an arm distribution. At every Adam update, the forward calculation rebuilds the 512-world belief for each memory label and observation count from the receiver's current surviving population. Gradients pass through the belief and the MLP input into the receiver. The mandatory first action uses the source actor's first-action probabilities on the first registered training controller. Evaluation uses the fitted time-by-label table and fresh continuous Gaussian observations.

Use exported Option D source bundles, or bind the selected actors from a release sampling-only registry and its actor lock. The archived Option D actors were trained on stationary beliefs. The release sampling-only actors train on time-conditioned beliefs. Both supply the same equivariant belief-to-arm architecture.

~~~bash
python -m memory_only.main train --router lookup --source-dir /path/to/source_bundles \
  --source-K 16 --receiver-K 64 --sigma 6 --seed 1
python -m memory_only.main evaluate --source-K 16 --receiver-K 64 --sigma 6 --seed 1
~~~

For a local sampling-only cohort, use `--registry runs/sampling/sources.json --actor-lock runs/sampling/actors.lock.json` in place of `--source-dir`. The study binds one training-selected actor per SD and source capacity from fold 0. Source weights and first-action probabilities are saved at registration, so receiver workers need only the registered memory study.

| Option | Meaning | Default |
| --- | --- | --- |
| `--router` | Receiver memory router | `quadratic` |
| `--source-K`, `--receiver-K` | Source and receiver capacities | Required when selecting by capacity |
| `--sigma`, `--seed` | Observation SD and receiver initialization seed | 4, 1 |
| `--source-fold` | Sampling-only actor's training fold | 0 |
| `--budget`, `--learning-rate` | Adam updates and step size | 6,666 and .03 |
| `--config`, `--output-dir` | Experiment settings and registered study root | Shipped experiment, `runs/memory_dynamic` |

The SD6 dynamic-belief runs use `--router lookup`, with 16 Gaussian observation bins and analytic bin probabilities. The quadratic receiver uses GH128 for training and adaptive Gaussian integration for continuous evaluation. Both evaluate the final update and compare a separate fixed-table DP with the population calculation before scoring the simulation. Each evaluation reports normalized reward, observation count, and utility.

Use `plan` and `register` for a crossed grid, `fit --index` and `evaluate --index` to distribute independent jobs, and `collect` to aggregate results. Add `--resume` to continue a receiver's saved Adam state. Receiver seeds control initialization independently of the source actor's training fold.

## Reproducing results and figures

Machine-readable settings are in [configs/](configs/). Sampling tables go to `runs/sampling/summary` and memory tables go to `runs/memory_dynamic/results`. The figure commands write PNGs to `figures/plots`.
