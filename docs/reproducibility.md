# Reproducing the FSC experiments

## Task and full FSC

Each arm has an independently drawn reward from the equiprobable support `(-4, -3, -2, -1, 1, 2, 3, 4)`. The reward normalizer is 2.34375. Gaussian observations are unclipped at SD4 and SD6. A controller starts at label zero and samples once. It can sample or stop at each subsequent ordinary decision. The deadline policy chooses an arm at observation 30. With observation count `N`, the total cost is `0.01 * N`.

Quadratic base training uses 128-node Gauss–Hermite quadrature, tabu search, and protected followed by joint Adam refinement. The training bank has 2,048 worlds and refreshes after completed proposal trials. At cumulative objective-call budgets of 5,000, 10,000 and 20,000, the incumbent is scored on an independent 5,000-episode continuous-observation checkpoint bank. The selected base checkpoint has the highest checkpoint-bank utility. The default source grid uses SD 4 and 6, memory capacities 4, 8, 16, 32 and 64, and independent seeds 1 through 30.

Full lookup FSC training uses the same task and learns a factorized arm, stopping, ordinary choice and deadline policy along with its memory transitions. Initialization projects the independently initialized quadratic router onto 16 prior-predictive bins. Gaussian CDF differences yield exact masses for the bins, including the two unbounded tails. The objective averages over all 512 worlds. With the standard allowance, Adam takes 6,666 updates at learning rate .03, and exact population utility selects an eligible checkpoint from update 3,334 onward. The full lookup configuration and scheduled checkpoint updates are in `configs/model/lookup*.json`.

## Sampling-policy transfer

Calibration integrates the quadratic router over the Gaussian observation conditional on each true reward. The saved kernel `G[m, i, r, j]` is the probability of transitioning from label `m` to label `j` after sampling arm `i` at true reward `r`. Adaptive integration uses tolerances `1e-10` and `1e-11`, with a repeat-integration certificate and separate reward, observation-count and utility checks. The tighter kernel is used for fitting and exact population evaluation. K64 integration saves independent row blocks for resumption.

The stationary decoder sums the original controller’s joint alive occupancy over observation counts 1–29 and normalizes over the 512 worlds at each label. A label below the occupancy threshold of `1e-12` uses the uniform joint prior. The calibration archive contains the integrated kernel, stationary belief rows, conditional ordinary choice probabilities, and deadline choice probabilities.

The MLP scales the belief vector by 512, applies two 8-unit ReLU layers, and produces three arm logits and one stop logit. A softmax gives conditional arm probabilities and a sigmoid gives the stop probability. The total ordinary sampling mass equals the continuation probability. The total choice mass equals the stop probability and is distributed using the frozen conditional choice policy. The first observation uses the MLP arm probabilities at label zero. The deadline uses the frozen deadline choice policy.

A common seed-slot permutation from RNG seed 20261210 determines the two complementary folds. The shipped configuration uses 15 training controllers per capacity and SD in each fold, with the other 15 held out. Each universal actor has 75 training controllers at one SD. The folds share the same controller cohort.

Each of the three starts draws two Glorot-uniform hidden weight matrices. The output parameters start at zero, with the stopping bias set to `log(.05/.95)`. At each of 6,666 Adam updates, the equally weighted mean of the source controllers’ gradients gives one update at learning rate .03. Training charges 20,000 pooled objective calls. A 5,000-episode checkpoint bank provides diagnostics. The training-fold 10,000-episode validation bank selects among all three starts at checkpoint updates 1,666, 3,332, and 6,666.

The actor lock binds the selected MLP weights for both folds. Each held-out evaluation applies the complete donor MLP to the frozen target beliefs. Native references use their original sampling and stopping probabilities. Each target’s independent 20,000-episode test bank is paired across actors and the native reference. Certification compares continuous-observation simulation against the conditional integrated population result for each metric using five standard errors plus `1e-4`.

## Matched memory training

The matched study uses seeds 1–5. For a given router, both conditions start from the same independent receiver initialization within SD, K and seed. The quadratic receiver uses a fresh set of coefficients. The lookup variant projects that draw into 16 bins and shares its stopping and choice initialization. Memory, stopping, ordinary choice and deadline choice are optimized.

| Replay allowance | K4 | K8 | K16 | K32 | K64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SD4 | 4× | 4× | 4× | 1× | 1× |
| SD6 | 1× | 4× | 1× | 1× | 1× |

One replay allowance uses 200 epochs, minibatches of 256, global gradient clipping at 10, and Adam with learning rate .003. Replay uses independent banks of 32,768 training, 5,000 checkpoint, 10,000 validation and 20,000 test episodes. The replay objective marginalizes the receiver state, stopping, and choice over each recorded prefix. Quadratic replay evaluates each transition at the recorded signal.

Closed-loop training uses 6,666 Adam updates at learning rate .03 on the dynamic program with a frozen arm table. At depth zero the table uses the donor’s first-arm probabilities. At later decisions the receiver’s label indexes the table. Within a shared donor and receiving reference, the donor’s probabilities are used directly. For cross-capacity pairs, the table projects the donor’s arm selection through its memory distribution under forced continuation and the receiving reference’s alive joint-world belief.

Closed-loop quadratic training integrates its transition probabilities with GH128 at each update. Validation and test integrate the fitted receiver independently at tolerances `1e-10` and `1e-11`, then compare exact probability flow with continuous-observation simulation. The lookup receiver integrates Gaussian bin masses analytically. Run directories contain NPZ arrays, JSON receipts, and trusted local optimizer checkpoints for resumption.

## Run the full FSC source cohort

Start in the repository root with the environment from the [README](../README.md). These Bash commands enumerate controller fits from the sampling configuration, which defines the source cohort used in the downstream experiments. Each emitted row is an independent fit suitable for a CPU job.

~~~bash
python -m sampling_only.main plan > sampling-plan.json
python - <<'PY' > base-jobs.tsv
import json
from pathlib import Path

for row in json.loads(Path("sampling-plan.json").read_text())["sources"]:
    print(row["sigma"], row["K"], row["seed"])
PY

while read -r sigma K seed; do
    python -m model.main train --router quadratic --sigma "$sigma" --K "$K" --seed "$seed" || exit
done < base-jobs.tsv
~~~

The downstream calibration uses the selected quadratic source checkpoint and its producing `selection.json` and `run.json`. Preserve these together with the weights. Population evaluation accepts a selected local fit or an explicit portable NPZ.

~~~bash
python -m model.main evaluate --K 16 --sigma 4 --seed 1 --output runs/base/example.json
python -m model.main train --router lookup --K 16 --sigma 4 --seed 1
python -m model.main evaluate --router lookup --K 16 --sigma 4 --seed 1
~~~

The full FSC reads `model` and optional `training` sections from `--config`. It merges training `settings` with the corresponding router recipe, then applies explicit CLI overrides. `--recipe` accepts a separate training recipe for distributed or custom runs. Lookup budgets must equal two initial charged calls plus three per Adam update. A resumed run uses the original model, recipe, and output root. `resolved.json` records populated settings, while `run.json` binds the checkpoint identity.

## Run pooled sampling-policy transfer

Register the cohort, calibrate each source and fit each actor. The following loops run serially. On a scheduler, parallelize calibration jobs by source index, fitting jobs by actor index, and testing by actor and target index. Start each stage after its prerequisites finish.

~~~bash
python -m sampling_only.main register
python - <<'PY'
import json
from pathlib import Path

registry = json.loads(Path("runs/sampling/sources.json").read_text())
for name in ("sources", "actors", "transfers"):
    with Path(f"sampling-{name}.tsv").open("w") as jobs:
        for row in registry[name]:
            values = (row["actor"], row["target"]) if name == "transfers" else (row["index"],)
            print(*values, file=jobs)
PY

while read -r source; do
    python -m sampling_only.main calibrate --index "$source" || exit
done < sampling-sources.tsv

while read -r actor; do
    python -m sampling_only.main pool --actor "$actor" || exit
done < sampling-actors.tsv

python -m sampling_only.main lock

while read -r source; do
    python -m sampling_only.main reference --target "$source" || exit
done < sampling-sources.tsv

while read -r actor target; do
    python -m sampling_only.main transfer --actor "$actor" --target "$target" || exit
done < sampling-transfers.tsv

python -m sampling_only.main summarize
~~~

For a single transfer, capacity and seed can replace numeric indices. If `--fold` is omitted, the target seed identifies its held-out fold.

~~~bash
python -m sampling_only.main transfer --K 16 --sigma 4 --target-K 8 --target-seed 1
~~~

Each calibrated source directory has `calibration.npz` and its certificate and SHA-256 receipt. Each actor directory has `resolved.json`, independent optimizer states and weights per start, and `selection.json`. Evaluation records the episode-bank seed, locked weight digest, independent numerical checks and per-episode arrays. The summary CSVs include fold-specific and combined transfer matrices, per-target scores, and paired contrasts.

The cohort JSON in `configs/sampling_only/pooled.json` sets `sigmas`, `capacities`, `train_seeds_per_fold`, `split_seed`, `starts`, `steps`, `learning_rate`, `checkpoint_calls`, and the episode counts. Select a fresh registry for a different design. The task and MLP geometry are fixed. Use `--registry`, `--base-dir`, and `--cache-dir` to give an independent study its own paths.

## Run the matched memory experiment

The default memory study uses the first five quadratic source seeds, with one replay and one closed-loop fit for each ordered source and receiver capacity pair at the same SD and seed. The plan supplies source and fit indices for job arrays. Replay test histories are generated after every replay fit for that donor has validation evidence.

~~~bash
python -m memory_only.main register
python -m memory_only.main plan > memory-plan.json
python - <<'PY'
import json
from pathlib import Path

plan = json.loads(Path("memory-plan.json").read_text())
for name in ("sources", "fits"):
    Path(f"memory-{name}.tsv").write_text("".join(f"{row['index']}\n" for row in plan[name]))
PY

while read -r source; do
    python -m memory_only.main prepare --index "$source" || exit
done < memory-sources.tsv

while read -r fit; do
    python -m memory_only.main fit --index "$fit" || exit
    python -m memory_only.main evaluate --index "$fit" --split validation || exit
done < memory-fits.tsv

while read -r source; do
    python -m memory_only.main prepare-test --index "$source" || exit
done < memory-sources.tsv

while read -r fit; do
    python -m memory_only.main evaluate --index "$fit" --split test || exit
done < memory-fits.tsv

python -m memory_only.main collect
~~~

The study config in `configs/memory_only/matched.json` sets the receiver router, seed list, episode namespace, and replay allowances by SD and receiver K. It defines `training.replay` and `training.closed_loop` budgets, learning rates, and episode-bank settings. It also accepts ordered subsets `sigmas` and `capacities`. Use a distinct `--output-dir` for a changed design or budget. The horizon and cost are fixed. To reproduce the 16-bin lookup experiment, register it with `--router lookup --output-dir runs/memory_lookup` and pass the same output directory to the remaining commands. Existing registrations use their original router.

Source directories contain the selected-base identity, initial lookup parameters, and the relevant sampling table inputs or episode banks. Closed-loop preparation can reuse a sampling calibration kernel with a matching source digest and certificate. Receiver directories contain `resolved.json`, selected and endpoint weights, validation and test records, and test trials. The aggregate tables include scores by seed, seed means and SDs, and paired closed-loop minus replay differences.

## Render the figures

~~~bash
Rscript figures/plot_results.R sampling runs/sampling/summary/transfer_matrices.csv figures/plots
Rscript figures/plot_results.R memory runs/memory/results/mean_and_seed_SD.csv figures/plots
~~~

Each SD has separate heatmaps for normalized reward, observation count, and utility. The sampling plots display the two complementary folds and their combined held-out results. The memory plots display replay and closed-loop acquisition side by side.
