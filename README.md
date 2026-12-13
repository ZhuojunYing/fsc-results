# Sampling and memory in finite-state controllers

This repository trains finite-state controllers (FSCs) for a noisy three-arm bandit and evaluates how their sampling and memory policies transfer across memory capacities. The experiments use K = 4, 8, 16, 32, 64 and observation SD = 4, 6. We report normalized reward, observation count, and utility at a cost of 0.01 per observation.

## Installation

Use Python 3.11 and run the examples from the repository root.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export JAX_ENABLE_X64=1 JAX_PLATFORM_NAME=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
~~~

## Train the full FSCs

~~~bash
python -m model.main plan --seed-count 30 > runs/base_plan.json

python -m model.main train --config configs/model/dense_quadratic.json \
  --recipe configs/model/quadratic_recipe.json --base-dir runs/base \
  --sigma 4 --K 4 --seed 1

base_fit=runs/base/SD4/K4/seed1
selected=$(python -c 'import json, sys; from pathlib import Path; p=Path(sys.argv[1]); print(p / json.loads((p/"selection.json").read_text())["selected"]["checkpoint"])' "$base_fit")
python -m model.main evaluate --config configs/model/dense_quadratic.json \
  --sigma 4 --K 4 --checkpoint "$selected"
~~~

Run one base fit for each SD, K and seed from the plan. The sampling study uses all 300 controllers. The memory study uses seeds 1–5 at every SD/K. Both analyses read the selected checkpoint and verify its hash. A full run is compute-intensive. For an interrupted fit, pass `--resume` with its original options and trusted run directory.

## Sampling-policy transfer

The feature actor learns five arm-selection weights and six stopping weights. The MLP option uses the full stationary belief as input, with two 8-unit ReLU hidden layers and separate arm-selection and stopping outputs. Both use the target’s frozen memory router and conditional terminal-choice distributions. For each SD and K, fit on 15 source controllers and transfer zero-shot to held-out controllers at every K. The two folds swap the seed groups. Each fold also fits a universal actor on all 75 training controllers at that SD.

Register and calibrate the source cohort once. Both actor options use the same source registry and frozen calibration.

~~~bash
calibration=configs/sampling_only/stationary_pooled_z.json
registry=runs/sampling_sources.json
python -m sampling_only.main register --base-dir runs/base \
  --cache-dir runs/calibrated --output "$registry"

for i in $(seq 0 299); do
  python -m sampling_only.main calibrate --config "$calibration" --registry "$registry" --index "$i"
done
~~~

Choose a sampling configuration and a fresh results directory. For the MLP, set the configuration to `configs/sampling_only/stationary_pooled_mlp.json` and the output to `runs/sampling_mlp`. Each fitting and evaluation loop can be distributed independently. Lock both folds before evaluating the held-out targets.

~~~bash
sampling=configs/sampling_only/stationary_pooled_z.json
sampling_run=runs/sampling_features
for actor in $(seq 0 23); do
  python -m sampling_only.main pool --config "$sampling" --registry "$registry" \
    --actor "$actor" --output-dir "$sampling_run/actors/actor_$actor"
done
python -m sampling_only.main lock --registry "$registry" --config "$sampling" \
  --fits-dir "$sampling_run/actors" --output "$sampling_run/actors.lock.json"

for target in $(seq 0 299); do
  python -m sampling_only.main reference --config "$sampling" --registry "$registry" \
    --lock "$sampling_run/actors.lock.json" --target "$target" \
    --output-dir "$sampling_run/test/reference/$target"
done
python - "$registry" > "$sampling_run/pairs.txt" <<'PYTHON'
import json
import sys

with open(sys.argv[1]) as stream:
    for pair in json.load(stream)["pooled_transfers"]:
        print(pair["actor"], pair["target"])
PYTHON
while read -r actor target; do
  python -m sampling_only.main transfer --config "$sampling" --registry "$registry" \
    --lock "$sampling_run/actors.lock.json" --actor "$actor" --target "$target" \
    --output-dir "$sampling_run/test/transfer/$actor/$target"
done < "$sampling_run/pairs.txt"
python -m sampling_only.main summarize --registry "$registry" --lock "$sampling_run/actors.lock.json" \
  --results-dir "$sampling_run/test" --output-dir "$sampling_run/summary"
~~~

The summary reports fold and combined matrices, the native full FSC reference, and paired differences on the same targets. A matrix mean is available when all its target evaluations pass certification. Pass `--resume` to rerun an interrupted evaluation with the same test bank. For K64 calibration, use `--workers` with the number of available CPU cores. A previously certified kernel can be reused with `calibrate --kernel FILE --certificate JSON` when the certificate binds the exact selected controller.

## Memory, stopping and choice

Both conditions train a fresh 16-bin lookup receiver. Replay learns from recorded arm choices and observations. Closed-loop acquisition uses a frozen arm-selection table indexed by the receiver’s live memory label.

~~~bash
python -m memory_only.main plan > runs/memory_plan.json
python -m memory_only.main register --config configs/memory_only/matched.json \
  --base-dir runs/base --output-dir runs/memory

# One donor group, with all five receiving capacities for both methods.
for source in $(seq 0 5 20); do
  python -m memory_only.main prepare --output-dir runs/memory --index "$source"
done
for fit in $(seq 0 9); do
  python -m memory_only.main fit --output-dir runs/memory --index "$fit"
  python -m memory_only.main evaluate --output-dir runs/memory --index "$fit" --split validation
done
python -m memory_only.main prepare-test --output-dir runs/memory --index 0
for fit in $(seq 0 9); do
  python -m memory_only.main evaluate --output-dir runs/memory --index "$fit" --split test
done
~~~

`prepare` and `prepare-test` take source IDs. `fit` and `evaluate` take fit IDs. A cross-K closed-loop fit needs both the donor and the same-seed receiving reference prepared. Use `--calibration-dir runs/calibrated` to reuse a matching certified kernel. For the full study, prepare all 50 sources, fit and validate all 500 receivers, prepare each source’s test bank, and evaluate all 500 test fits. Then run `python -m memory_only.main collect --output-dir runs/memory`.

## Figures and method details

The figure script uses base R and reads the generated result tables.

~~~bash
Rscript figures/plot_results.R sampling "$sampling_run/summary/transfer_matrices.csv" "$sampling_run/figures"
Rscript figures/plot_results.R memory runs/memory/results/mean_and_seed_SD.csv runs/figures
~~~

These commands create `sampling_SD{4,6}_{reward,N,J}.png` and `memory_SD{4,6}_{reward,N,J}.png`. The workflows above produce the CSV inputs. See [reproducibility details](docs/reproducibility.md) for features, solver settings, bank roles, and result schemas.
