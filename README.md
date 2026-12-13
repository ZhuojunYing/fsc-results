# Sampling and memory in finite-state controllers

This repository contains the training and evaluation code for finite-state controllers (FSCs) on a noisy three-arm bandit. The hidden rewards stay fixed within each episode, and each observation has independent Gaussian noise. The experiments vary memory capacity K across 4, 8, 16, 32, and 64 and observation SD across 4 and 6. Outcomes are normalized reward, observation count, and utility at a cost of 0.01 per observation, including the required first observation.

The full FSC learns a quadratic memory router and a joint action policy. The sampling transfer analysis learns which arm to sample and when to stop from a stationary joint belief. The memory-only analysis trains lookup receivers under recorded or live acquisition.

## Installation

Use Python 3.11. Run all commands from the repository root.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export JAX_ENABLE_X64=1 JAX_PLATFORM_NAME=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
~~~

The examples below use this Bash function to enumerate jobs from a JSON plan or registry.

~~~bash
grid() {
  python - "$@" <<'PY'
import json
import sys

path, section, *fields = sys.argv[1:]
with open(path) as stream:
    plan = json.load(stream)
rows = plan if section == "-" else plan[section]
for row in rows:
    print(*(row[field] for field in fields))
PY
}
~~~

## Full FSC

The controller carries one categorical memory label. Its routing logits are quadratic in the observed signal. At ordinary decisions the controller can sample or choose one of the three arms. It has a separate choice distribution at the deadline of 30 observations.

~~~bash
python -m model.main plan > runs/base_plan.json
while read -r sd k seed; do
  python -m model.main train --config configs/model/dense_quadratic.json \
    --recipe configs/model/quadratic_recipe.json --base-dir runs/base \
    --sigma "$sd" --K "$k" --seed "$seed"
done < <(grid runs/base_plan.json - sigma K seed)
~~~

The analyses load each base controller from its selected checkpoint. To score a selected base checkpoint directly, pass its path to `python -m model.main evaluate --config configs/model/dense_quadratic.json --sigma 4 --K 4 --checkpoint PATH`. Use the original fit options with `--resume` to resume training.

## Sampling-policy transfer

The MLP maps a stationary joint belief to arm-sampling and stopping probabilities. Each actor is trained on 15 independently fitted source FSCs at one capacity and SD, then tested on 15 held-out controllers at every target capacity at that SD. Two complementary folds give each target one out-of-fold evaluation. A universal actor per SD and fold trains on the pooled capacities. The held-out controller supplies its frozen router, belief decoder, and terminal choice.

~~~bash
registry=runs/sampling_sources.json
sampling=runs/sampling

python -m sampling_only.main register --config configs/sampling_only/pooled.json \
  --base-dir runs/base --cache-dir runs/calibrated --output "$registry"

while read -r source; do
  python -m sampling_only.main calibrate --registry "$registry" --index "$source"
done < <(grid "$registry" sources index)

while read -r actor; do
  python -m sampling_only.main pool --registry "$registry" --actor "$actor" \
    --output-dir "$sampling/actors/actor_$actor"
done < <(grid "$registry" actors index)

python -m sampling_only.main lock --registry "$registry" --fits-dir "$sampling/actors" \
  --output "$sampling/actors.lock.json"

while read -r target; do
  python -m sampling_only.main reference --registry "$registry" \
    --lock "$sampling/actors.lock.json" --target "$target" \
    --output-dir "$sampling/test/reference/$target"
done < <(grid "$registry" sources index)

while read -r actor target; do
  python -m sampling_only.main transfer --registry "$registry" \
    --lock "$sampling/actors.lock.json" --actor "$actor" --target "$target" \
    --output-dir "$sampling/test/transfer/$actor/$target"
done < <(grid "$registry" transfers actor target)

python -m sampling_only.main summarize --registry "$registry" --lock "$sampling/actors.lock.json" \
  --results-dir "$sampling/test" --output-dir "$sampling/summary"
~~~

Calibrations, actor fits, and locked evaluations can each be distributed by index across CPU jobs. Finish each stage before running dependent stages. Set `calibrate --workers` to allocate multiple cores to K64 integration. To reuse a certified kernel with its matching selected controller, supply `--kernel calibration.npz --certificate calibration.json`.

## Memory, stopping, and choice

Both conditions train a fresh 16-bin lookup receiver, including its stopping and choice policies. Replay supplies the arms and observations recorded by a donor FSC. Closed-loop acquisition supplies a fixed arm selection table indexed by the receiver’s current label and the observation count.

~~~bash
memory=runs/memory
python -m memory_only.main register --config configs/memory_only/matched.json \
  --base-dir runs/base --output-dir "$memory"

while read -r source; do
  python -m memory_only.main prepare --output-dir "$memory" --index "$source" \
    --calibration-dir runs/calibrated
done < <(grid "$memory/experiment.json" sources index)

while read -r fit; do
  python -m memory_only.main fit --output-dir "$memory" --index "$fit"
  python -m memory_only.main evaluate --output-dir "$memory" --index "$fit" --split validation
done < <(grid "$memory/experiment.json" fits index)

while read -r source; do
  python -m memory_only.main prepare-test --output-dir "$memory" --index "$source"
done < <(grid "$memory/experiment.json" sources index)

while read -r fit; do
  python -m memory_only.main evaluate --output-dir "$memory" --index "$fit" --split test
done < <(grid "$memory/experiment.json" fits index)
python -m memory_only.main collect --output-dir "$memory"
~~~

A memory run can integrate its own kernels by omitting `--calibration-dir`. Cross-capacity closed-loop fits use the prepared donor and receiving-reference controllers at the corresponding seed.

## Figures

The figure script uses base R and the result CSVs.

~~~bash
Rscript figures/plot_results.R sampling runs/sampling/summary/transfer_matrices.csv runs/figures
Rscript figures/plot_results.R memory runs/memory/results/mean_and_seed_SD.csv runs/figures
~~~

See [reproducibility details](docs/reproducibility.md) for model settings, calibration, independent episode banks, and result tables.
