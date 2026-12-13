# Reproducibility and file formats

## Model interfaces and training recipes

`model.environment.task(sigma)` constructs Bandit3 at capacity-independent SD, T30 and cost .01. `model.environment.worlds()` enumerates the 512 independent, uniform three-arm worlds. Rewards use support `(-4, -3, -2, -1, 1, 2, 3, 4)` and normalizer 2.34375. Integrated kernels use axes `(previous_memory, physical_arm, hidden_reward_index, next_memory)`. The underlying raw router is a different object. It evaluates observed signals with `query_selected`.

Use `model.quadratic.initial` or `model.lookup.initial` for the original independent draws. Use `model.quadratic.functions` or `model.lookup.population_kernels` for the corresponding differentiated objective. `model.evaluation.forward` and `forward_reference` are independent NumPy flows. `model.quadratic.simulate` uses the historical per-step bank. Feature-policy and timed closed-loop evaluation keep per-arm/visit banks. Replay takes previously recorded signals.

Extract each recipe from the producing experiment. Missing recipes cause the training CLI to fail before creating a run.

| Recipe | Required fields |
| --- | --- |
| Historical quadratic | `settings` holds the producing native search settings, including `training_worlds`, `training_world_seed`, `refresh_training_worlds`, `chunk` and `seconds`. `milestones` contains the increasing cumulative mixed objective-call ceilings. `checkpoint_trials` is the registered count and `checkpoint_bank` holds the four original integer seeds named `world`, `noise`, `policy`, `memory`. |
| Lookup Stage A | `multiplier` is the registered 1, 2 or 4. `checkpoint_steps` holds the original direct-Adam update checkpoints, including completed allowance boundaries and eligible candidates. `model.schedules` also retains the original 0.002 budget-calibration decision for registered gains. |

The portable quadratic driver starts from the registered independent initialization. An older cohort that continued an already trained model or inherited a pilot's native optimizer state requires its producing workflow to perform that continuation. The CLI selects among the supplied call milestones using the checkpoint bank. Preserve all solver overrides and the producing runtime when reproducing a particular archived schedule.

## Sampling-only asset list

The JSON passed to `--registry` contains `checkpoints`, the original list of integer Adam step checkpoints, and `sources`, a list with one row per frozen controller. Each row has the following fields. Relative paths resolve beside that JSON.

| Field | Content |
| --- | --- |
| `index`, `sigma`, `K`, `seed` | Original controller identity and registered index. Pooled IDs are those from `sampling_only.design.sources()`. |
| `source`, `features`, `calibration_receipt` | Paths to the source checkpoint, `frozen.npz`, and its certificate. Use `calibration.json` for new calibration or the original warmup report with `frozen_hashes`. For original pooled caches, also include `router_receipt`. |
| `banks` | Individual runs use integer seeds `checkpoint`, `validation`, `test`. Pooled runs use `checkpoint_f0`, `validation_f0`, `checkpoint_f1`, `validation_f1`, `test`. |

The eligible steps are 1666, 3332 and 6666. A new kernel receipt must identify both the source checkpoint and `G` NPZ by SHA-256 and include its passed status and both tolerances. Extract existing verified files together with the receipts that bind them. Actual role seeds and checkpoints depend on the archived registration.

The feature cache keeps the original arrays `G`, `B`, `defined`, `arm`, `stop`, `worlds`, and `original_ordinary_mass`. Ordinary occupancy sums stages 1–29. Unvisited labels use the uniform joint prior. `G` depends on the router coefficients and Gaussian observation model. VOI integrates a hypothetical observation conditional on the decoded belief. It has its own tolerances and composite cross-check. The pooled preset retains the original finer-grid fallback for the documented adaptive VOI convergence failure.

A fitted stationary actor stores `p[5]` and `s[6]` in its selected NPZ. Use `transfer --selected` with the portable `selection.json` or the original selection receipt and `--archive-donor`. For an archived individual receipt, the original manifest identifies the donor index. Pooled archived receipts bind the actor and fold directly. If an archived path has moved, `--weights` supplies the relocated NPZ, which is checked against the original selected digest.

Transfer reports store exact population means, independent simulation scores and checks. Summary views include own-controller pairs, held-out same-K pairs, cross-K pairs and the original matched-seed or held-out groupings when applicable. Counts describe the supplied certified reports. Preserve the original pair list and scope when regenerating a historical matrix.

## Receiver artifacts

Replay bank files contain the 30 recorded arms and signals for every episode, payoff arrays and original source diagnostics. Keep their JSON receipts beside their NPZs. Portable and original `capacity_source_streams_v1` receipts can be verified. The generation roles use 32,768 training, 5,000 checkpoint, 10,000 validation and 20,000 test histories. The fresh receiver optimizes its own router and ordinary/deadline readouts. The test command retains the original six-SE plus 0.0001 finite-bank replay check alongside exact finite-bank expectations.

Closed-loop input is the archived table `A[29,K_r,3]` and mandatory-first distribution `a0[3]`. `memory_only.arm_tables` retains the table builder from the corresponding source and receiving-label belief arrays. The corresponding receiver fit has its own registration, integration path, eligibility and resumable optimizer state. The selected weights should always be scored with the same frozen table.

| Files | Portable support |
| --- | --- |
| `quadratic_gaussian_bandit3_v1`, `capacity_lookup16_v1` | Original array schemas and values. The quadratic reader checks the saved GH kernel at absolute tolerance 1e-13. The lookup reader verifies bin cuts exactly. |
| `noisy_k4_followup_v1`, `quadratic_time_source_v1` | Frozen physical reference checkpoint and timed physical source via `model.routers.Controller.load` and `model.physical.load`, respectively. |
| Feature weights/caches, receiver checkpoint and frozen table NPZs | Original array layouts. Lower-level readers remain available for inspecting archived standalone arrays. Portable receiver evaluation expects a checkpoint produced by its matching run. |
| Optimizer pickle | Only use `--resume` with trusted local state. Its pointer hash and run identity are verified. The minimal legacy modules resolve old class names for trusted readers. Old cluster manifests, absolute paths and continuation protocols need their producing workflow. |

Numerical fixtures in this checkout use synthetic arrays. Historical audit requires the original source files, seed registrations and test banks.
