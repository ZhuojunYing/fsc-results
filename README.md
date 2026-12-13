# FSC results code

This repository contains the noisy Bandit3 finite-state controller (FSC) and two policy-transfer analyses. An FSC starts at memory label zero and keeps one categorical memory label. It operates on fresh, continuous Gaussian observations of fixed hidden rewards. Utility is normalized reward minus 0.01 per observation, including the mandatory first observation. The deadline after 30 observations has its own terminal readout.

This is a code-only snapshot. The original registrations, trained checkpoints, observation banks, result CSVs, generated figures and analysis-workspace Git history are held separately. The checked-in numerical fixture was generated from small synthetic examples and contains no historical scores.

| Package | Responsibility |
| --- | --- |
| `model/` | Task, raw-observation routers, shared state and policy tables, dynamic programming, evaluation, optimizers and checkpoint I/O |
| `sampling_only/` | Freeze memory and terminal readouts. Calibrate a joint-world decoder and learn five arm and six stop weights, individually or by pooling. |
| `memory_only/` | Freeze acquisition. Train a fresh receiver's memory, stopping and terminal readouts under recorded replay or a frozen closed-loop arm table. |
| `configs/`, `figures/`, `tests/`, `docs/` | Named presets, existing R figures, synthetic verification and the migration map |

## Install and check

Use Python 3.11 and keep the pinned requirements.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export JAX_ENABLE_X64=1 JAX_PLATFORM_NAME=cpu
python -m fsc_results.smoke
python -m unittest discover
```

The smoke check runs a fresh K4 model and small examples of both analyses. Each entry point has `--help`. The source checkout supplies the presets and scripts. To install the importable packages, also run `python -m pip install --no-deps .`.

## Full controller

```bash
python -m model.main train --config configs/model/historical_quadratic.json \
  --recipe data/quadratic_training.json --output-dir runs/quadratic

python -m model.main evaluate --config configs/model/historical_quadratic.json \
  --checkpoint data/selected_quadratic.npz
```

- **Historical quadratic** uses the joint six-way policy, continuous quadratic router and GH128 during fitting. Supply the original native settings, cumulative objective-call milestones, trial count and checkpoint-bank seeds. The historical runner retains protected and released Adam and training-world refresh. Milestone selection uses continuous checkpoint-bank utility.
- **Lookup Stage A** uses the factorized policy, 16 SD-specific bins, analytic Gaussian bin masses and direct Adam. Use `configs/model/lookup_stage_a.json` with the recorded `multiplier` and `checkpoint_steps` in the recipe. One allowance is 6,666 updates and the fit retains its original eligibility window. The preset supports SD4 and SD6. Zero observation noise is supported by the quadratic model.

The evaluation command reports integrated population scores. For continuous execution, use `model.quadratic.simulate` with its physical-arm/timestep bank or `model.evaluation.conditional_trials` with a lookup controller and the specified per-arm/visit bank. The model APIs and recipe schema are described in [reproducibility notes](docs/reproducibility.md).

## Sampling and stopping only

```bash
single=configs/sampling_only/stationary_single_z.json
pooled=configs/sampling_only/stationary_pooled_z.json

python -m sampling_only.main calibrate --config "$single" \
  --source data/reference_quadratic.npz --output-dir runs/calibration

python -m sampling_only.main fit --config "$single" --registry data/sources.json \
  --index 0 --output-dir runs/actor

python -m sampling_only.main pool --config "$pooled" --registry data/pooled_sources.json \
  --actor 0 --output-dir runs/pooled_actor

python -m sampling_only.main transfer --config "$pooled" --registry data/pooled_sources.json \
  --selected runs/pooled_actor/selection.json --target 1 --output-dir runs/transfer

python -m sampling_only.main summarize runs/transfer/report.json
```

Use a target from the actor's held-out fold. Calibration uses the original joint belief over all 512 worlds. It computes the frozen transition tensor at adaptive tolerances `1e-10` and `1e-11`. The separate adaptive VOI calculation uses that belief and retains its independent composite check. You can also supply a certified kernel with `--kernel` and `--certificate`, or use authenticated archived feature caches directly in the registry. The registry supplies the original seed slots, banks and checkpoint steps.

Both fitting modes use 6,666 Adam updates (20,000 charged objective calls). Individual selection uses 5,000 checkpoint trials and a separate 10,000-trial audit. Pooled selection compares three starts and uses the mean 10,000-trial validation utility across the training controllers. The pooled objective averages controller gradients at shared weights before taking each Adam step. Each same-K pool uses a registered 15/15 fold. The registered all-capacity pools have 60 training controllers. Zero-shot transfer keeps both selected weight vectors fixed while it substitutes the target's features, memory and terminal readouts. Reports contain exact population scores and separate continuous-observation test scores.

## Memory, stopping and choice only

```bash
replay=configs/memory_only/replay_receiver.json

python -m memory_only.main generate --config "$replay" --kind lookup \
  --source data/lookup_donor.npz --role train \
  --world-seed "$TRAIN_WORLD" --policy-seed "$TRAIN_POLICY" --output-dir runs/train_bank

python -m memory_only.main fit --config "$replay" --train-bank runs/train_bank/bank.npz \
  --checkpoint-bank data/checkpoint/bank.npz --output-dir runs/replay

python -m memory_only.main evaluate --config "$replay" \
  --checkpoint runs/replay/fit/selected_1.npz --test-bank data/test/bank.npz \
  --receiver-seed "$RECEIVER_TEST_SEED" --output-dir runs/replay_test

python -m memory_only.main summarize runs/replay_test/report.json
```

Use the registered world and policy seeds for each role. Bank generation supports lookup FSCs, quadratic FSCs and saved BMPS policies through `--kind`. The source produces a full 30-observation history. The receiver uses a prefix of the recorded arms and observations and marginalizes its own memory and termination on that prefix. The replay receiver has no sampling head. One Stage B allowance is 200 epochs with batch size 256, clipped gradients and Optax Adam.

For the distinct closed-loop experiment, use `configs/memory_only/closed_loop_receiver.json` and `--arm-table data/frozen_arms.npz` on `fit` and `evaluate`. Final evaluation uses the registered independent `--world-seed` and `--policy-seed`. The frozen sampler sees the receiving label and the step index specified by the archived table. The generating source has no live state in this experiment. The lookup (`L`) and quadratic (`Q`) receiver families stay explicit.

## Artifacts and figures

Start each run in a fresh directory. Use `--resume` only for trusted local fit state with its original inputs and settings. Archived array checkpoints are read with pickle disabled. Legacy optimizer states need their producing workflow and authenticated manifest unless they already match the portable local state format and run identity.

The two standalone R scripts use original summary CSVs with documented columns and write to `figures/plots/`. See [figure inputs](figures/README.md), [artifact formats](docs/reproducibility.md), and the [migration and verification record](docs/migration.md).
