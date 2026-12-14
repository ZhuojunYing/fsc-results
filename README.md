# Sampling and memory in finite-state controllers

## Overview

We study how memory capacity shapes information acquisition in a noisy three-arm bandit. Arm rewards are fixed within an episode and observed with independent Gaussian noise. A finite-state controller (FSC) uses one of `K` memory labels to choose an arm to sample, update its memory, decide when to stop, and make a terminal choice. Utility is normalized reward minus the cost of every observation, including the required first observation.

The full FSC learns all four policies. Sampling-policy transfer asks whether acquisition learned on one set of FSCs generalizes to held-out memory systems. Memory-policy training asks how a receiver adapts its memory, stopping, and choice when acquisition is fixed.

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

The MLP takes the stationary posterior over 512 worlds for each memory label, scaled by 512. Two 8-unit ReLU layers feed a three-arm softmax and a scalar stopping sigmoid. Calibration uses the selected quadratic FSC to integrate its frozen memory transitions, decode the stationary belief, and retain conditional terminal-choice and deadline policies.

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

Training loads the registered quadratic checkpoints and prepares missing calibrations. Actor directories contain resolved settings, weights, and selection records. Use the [pooled workflow](docs/reproducibility.md#run-pooled-sampling-policy-transfer) to calibrate sources separately, lock the full cohort, evaluate held-out transfer, and aggregate results.

## Memory-policy training

The receiver learns memory, stopping, ordinary choice, and deadline choice under a fixed sampling policy. At each step its current memory label indexes the frozen sampling table, which is derived from the donor and a quadratic reference at the receiver capacity. The default quadratic router takes continuous observations. The optional lookup router uses 16 observation bins.

~~~bash
python -m memory_only.main train --source-K 64 --receiver-K 4 --sigma 4 --seed 1
python -m memory_only.main evaluate --source-K 64 --receiver-K 4 --sigma 4 --seed 1
~~~

| Option | Meaning | Default |
| --- | --- | --- |
| `--router` | Receiver memory router for a new study | `quadratic` |
| `--source-K`, `--receiver-K` | Donor and receiver memory labels | Required |
| `--sigma`, `--seed` | Shared observation SD and matched base seed | 4, 1 |
| `--budget`, `--learning-rate` | Adam updates and step size | 6,666 and .03 |
| `--base-dir`, `--output-dir` | Base FSC root and memory study root | `runs/base`, `runs/memory` |
| `--config`, `--calibration-dir` | Optional experiment JSON and reusable certified kernel directory | Shipped experiment, `runs/calibrated` when available |

The donor and receiving reference use selected quadratic base checkpoints at the same SD and seed. Training resolves those checkpoints and prepares the frozen sampling table. The experiment saves prepared inputs, receiver states, and validation and test reports. To run the lookup variant, add `--router lookup` and use a separate `--output-dir`. See the [memory workflow](docs/reproducibility.md#run-the-matched-memory-experiment) for separate source preparation, independent evaluation, and aggregation.

## Reproducing results and figures

The [reproducibility guide](docs/reproducibility.md) gives the full-cohort commands and describes the registered seed splits, checkpoints, and numerical checks. Machine-readable settings are in [configs/](configs/). Sampling tables go to `runs/sampling/summary` and memory tables go to `runs/memory/results`. The figure commands write PNGs to `figures/plots`.
