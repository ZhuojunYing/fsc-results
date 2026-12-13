# FSC results code

This repository contains the noisy Bandit3 finite-state controller model and the code used for analyses that freeze either sampling or memory. A controller keeps a single discrete memory label. It can sample an arm, stop, or make a terminal choice. Utility is normalized reward minus 0.01 per observation, including the mandatory first observation.

## Contents

| Analysis | Entry points |
| --- | --- |
| Full FSC | `model_jax/noisy_bandit3_fsc.py` provides the historical continuous quadratic router and GH128 training interface. `noisy_fsc_capacity/model.py` and `fit.py` provide the 16-bin lookup Stage A model and continuous Adam training. |
| Memory, stopping, and choice with fixed acquisition | `noisy_fsc_capacity/streams.py` generates source histories and `fit.replay` trains fresh receivers on them. `fsc_results/memory_transfer.py` builds frozen receiver-state arm tables, and `noisy_fsc_closed_loop/training.py` trains receivers under those tables. |
| Sampling and stopping with frozen memory | `noisy_fsc_warmup/features.py` contains the five sampling and six stopping features. `noisy_fsc_pooled/kernel.py` averages controller gradients before one Adam update. `noisy_fsc_pooled/design.py` defines the complementary 15/15 seed split. |
| Figure scripts | `figures/memory_policy_transfer.R` and `figures/sampling_policy_transfer.R`. |

The numerical and optimization code was copied from the analysis workspace. Shared helpers were trimmed to their FSC dependencies. This is a portable source snapshot. Historical cluster registrations, trained checkpoints, observation banks, result CSVs, generated figures, and the original Git history live outside this repository.

## Check the Python code

Use Python 3.11 and a fresh environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
JAX_ENABLE_X64=1 JAX_PLATFORM_NAME=cpu python -m fsc_results.smoke
```

The smoke check uses a freshly initialized K4 model and small examples. Historical analyses require their selected checkpoints, certified frozen kernels and features, registered seed banks, and budgets. The smoke check does not regenerate published scores.

## Generate the saved figures

Install `ggplot2` in R. Place the original summary CSVs in `figures/` with the names below. In the analysis workspace, both inputs are in `results/fsc_plots/`.

- `memory_policy_transfer.csv` needs `memory_policy_K`, `sampling_policy`, `normalized_reward`, and `normalized_reward_trial_SE`. It compares FSC and BMPS sampling for the SD6 best-seed memory analysis.
- `sampling_policy_transfer.csv` needs `training_memory_K`, `test_memory_K`, and `normalized_reward`. It shows the historical SD4 K4/K16 sampling-transfer matrix, with the training controller excluded from each same-K diagonal.

```bash
Rscript figures/memory_policy_transfer.R
Rscript figures/sampling_policy_transfer.R
```

Both scripts write PNGs under `figures/plots/`.
