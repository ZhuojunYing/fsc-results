# Sampling and memory in finite-state controllers

This repository contains finite-state controllers (FSCs) for a noisy three-arm bandit. The hidden rewards stay fixed within each episode, and each observation has independent Gaussian noise. Experiments vary memory capacity across 4, 8, 16, 32, and 64 labels and observation SD across 4 and 6.

- **Full FSC** trains a quadratic memory router and a joint sampling and choice policy, with a separate choice distribution at the deadline.
- **Sampling-policy transfer** trains a stationary MLP to sample and stop using frozen controller beliefs. Complementary 15/15 seed folds separate training controllers from held-out targets. Each fold includes an actor shared across capacities.
- **Memory-only training** fits lookup receivers with either recorded donor observations or a frozen acquisition policy that uses the receiver’s live memory label.

## Installation

Use Python 3.11 from the repository root.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export JAX_ENABLE_X64=1 JAX_PLATFORM_NAME=cpu
~~~

The three command-line entry points are `model.main`, `sampling_only.main`, and `memory_only.main`. Use `python -m MODULE --help` for the available commands.

See [model and experiment methods](docs/methods.md) for architecture, training settings, calibration, and evaluation.
