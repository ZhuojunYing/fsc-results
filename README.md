# FSC results code

Run dense quadratic finite-state controllers (FSCs) for noisy Bandit3 from scratch, then use those controllers in two policy analyses. The supported study grid is **K = 4, 8, 16, 32, 64** at **SD4 and SD6**. A controller starts at label zero, charges the first observation, and must choose an arm by observation 30. Utility is normalized reward minus 0.01 per observation.

| Package | Workflow |
| --- | --- |
| `model/` | Train the full dense quadratic FSC with the historical GH128 search and choose a checkpoint on the independent checkpoint bank. |
| `sampling_only/` | Learn stationary arm selection while keeping memory, stopping and terminal choices fixed. Fit individual or pooled actors and transfer their arm weights zero-shot. |
| `memory_only/` | Learn fresh memory, stopping and choice policies from either recorded observations or a frozen sampling policy acting on the receiver's live memory label. |

The memory-only analyses retain the original 16-bin receiver router in both branches. This is the receiving model from the submitted experiment. The full FSC donors use the dense quadratic router throughout.

## Install

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export JAX_ENABLE_X64=1 JAX_PLATFORM_NAME=cpu
```

Run the commands below from the repository root so the configuration paths resolve.

## 1. Train the base FSCs

```bash
python -m model.main plan --seed-count 5

python -m model.main train --config configs/model/dense_quadratic.json \
  --recipe configs/model/quadratic_recipe.json --base-dir runs/base \
  --sigma 4 --K 4 --seed 1

python -m model.main evaluate --config configs/model/dense_quadratic.json \
  --sigma 4 --K 4 --checkpoint runs/base/SD4/K4/seed1/calls_20000.npz
```

The base training implementation is in [`model/base_training/`](model/base_training/). Run each requested slot independently. Five seeds per SD/K cover the matched memory study. Use `--seed-count 30` for the full pooled sampling grid. Source preparation automatically reads each base fit's `selection.json` and verifies its selected checkpoint, which may come from an earlier milestone. The example evaluation explicitly scores the 20,000-call milestone. Use `--resume` only with a trusted local fit directory and its original settings.

## 2. Sampling only

```bash
individual=configs/sampling_only/stationary_single_z.json
pooled=configs/sampling_only/stationary_pooled_z.json

python -m sampling_only.main plan > runs/sampling_plan.json
python -m sampling_only.main register --base-dir runs/base --cache-dir runs/calibrated \
  --output runs/sampling_sources.json

python -m sampling_only.main calibrate --config "$pooled" \
  --registry runs/sampling_sources.json --index 0

python -m sampling_only.main fit --config "$individual" \
  --registry runs/sampling_sources.json --index 0 --output-dir runs/individual_0

python -m sampling_only.main pool --config "$pooled" \
  --registry runs/sampling_sources.json --actor 0 --output-dir runs/pool_0

python -m sampling_only.main transfer --config "$pooled" \
  --registry runs/sampling_sources.json --selected runs/pool_0/selection.json \
  --target 1 --output-dir runs/pooled_transfer_0_1

python -m sampling_only.main summarize runs/pooled_transfer_0_1/report.json
```

Calibrate every source or target needed by a fit or transfer. The example pooled actor uses the first SD4 K4 fold and requires its 15 registered training controllers. Target 1 is in that actor's held-out fold. The individual transfer command uses the individual config and selection receipt. The sampling plan lists all pooled target IDs. Controller indices are shared across both sampling modes.

The frozen router is certified using adaptive tolerances `1e-10` and `1e-11`. The separate VOI computation uses a stationary joint-world decoder and an independent composite-integration check. Each actor uses 6,666 Adam updates to fit five arm-selection weights. The target controller supplies the original stopping probabilities and terminal choices during transfer. Use fresh output directories for arm-only fits and transfers. Checkpoints from the previous joint sampling/stopping workflow are incompatible. Selection and test use distinct seeds. The pooled actor averages gradients before each update and selects among three starts using training-controller validation. K64 uses grouped reward-index operations and resumable quadrature row blocks. You can use `--workers` for K64 integration after setting `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.

## 3. Matched memory, stopping and choice

```bash
python -m memory_only.main plan > runs/memory_plan.json
python -m memory_only.main register --config configs/memory_only/matched.json \
  --base-dir runs/base --output-dir runs/memory

python -m memory_only.main prepare --output-dir runs/memory --index 0
python -m memory_only.main fit --output-dir runs/memory --index 0
python -m memory_only.main fit --output-dir runs/memory --index 1

python -m memory_only.main evaluate --output-dir runs/memory --index 0 --split validation
python -m memory_only.main evaluate --output-dir runs/memory --index 1 --split validation
```

`prepare` takes a source index. `fit` and `evaluate` take a fit index. The plan pairs all donor and receiver capacities within each SD and seed. In the example, fits 0 and 1 compare the two acquisition methods for donor K4, receiver K4, SD4, seed 1. Cross-K closed-loop fits require preparation of the donor and the same-seed full FSC at the receiving K. Pass `--calibration-dir runs/calibrated` to reuse a matching kernel already computed for sampling-only.

After validating the replay fits for a source, prepare its held-out bank with `python -m memory_only.main prepare-test --output-dir runs/memory --index 0`. Then run `evaluate --split test` for each fit after its validation. Once all fits have test reports, `python -m memory_only.main collect --output-dir runs/memory` writes per-seed scores, means and paired contrasts under `runs/memory/results/`.

- **Replay** uses full 30-observation histories generated by a donor operating on its own changing memory label. The receiver sees the recorded arms and observations.
- **Closed loop** uses a frozen time-indexed sampling table. That table chooses arms using the receiver's current memory label as it changes. For cross-K pairs, it projects the donor's arm probabilities through the joint-world space. Both methods start from the same independent receiving draw for a given SD, K and seed.

The complete memory grid has 50 base FSCs and 500 receiver fits. The presets contain the original replay budget multipliers and the closed-loop optimizer uses 6,666 updates. See [reproducibility details](docs/reproducibility.md) for exact budgets, inputs and certification.
