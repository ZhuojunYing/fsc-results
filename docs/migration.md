# FSC package migration

The reference is commit `163b875dba229a532eb7e2f444b6fca9655c9b31`. The checked-out `main` was clean before creating `refactor/fsc-package-layout`. The baseline had 77 tracked files. The existing public Python invocation was `python -m fsc_results.smoke`. Both R files were standalone entry points.

### Before

```text
fsc_results/                   public smoke, hashes, closed-loop adapter
model_jax/                     inherited FSC and optimizer modules
fsc_world_decoder/
noisy_bmps_extension/
noisy_fsc_*/                   implementation grouped by producing study
figures/                       two standalone R scripts
```

### After

```text
model/                         task, model, routers, objective, evaluation, schedules, IO
  historical/                   original native optimizer, dependencies and compatibility adapter
sampling_only/                 stationary decoder, features, individual/pooled fitting, Z transfer
memory_only/                   acquisition sources, recorded replay, closed-loop receivers
configs/{model,sampling_only,memory_only}/
figures/                       existing plots and input documentation
tests/                         synthetic numerical fixture and regression/CLI checks
fsc_results/                   existing public smoke invocation
model_jax/, noisy_fsc_k4/      old checkpoint class paths only
```

### Module map

| Baseline module | Destination |
| --- | --- |
| `fsc_results.io` | `model.io` |
| `fsc_results.memory_transfer` | `memory_only.arm_tables` |
| `fsc_results.smoke` | `fsc_results.smoke` |
| `fsc_world_decoder.core` | `model.occupancy`; the stationary API is re-exported by `sampling_only.decoder` |
| `model_jax.bandit_fsc` | `model.historical.bandit2` retains the imported classes and DP helpers. Standalone deterministic controls, Bayesian reference and self-check removed. |
| `model_jax.bandit_fsc_extended` | Numerical softmax in `model.historical.bandit2` and reward support in `model.reward_support`. Standalone two-arm variants removed. |
| `model_jax.bandit_fsc_optimization` | Logit conversion in `model.historical.bandit2`. Standalone two-arm LP, JAX fitting and perturbation studies removed. |
| `model_jax.best30_protocol` | `model.reward_support` |
| `model_jax.best30_rewards` | `model.reward_reporting` |
| `model_jax.fsc_conditional_plan_search` | `model.historical.conditional_plans` |
| `model_jax.fsc_disjoint` | `model.native`; extracted task, controller, objective, evaluation and bank schedule into their shared modules |
| `model_jax.fsc_exact_row_search` | `model.historical.exact_rows` |
| `model_jax.fsc_initial_update` | `model.historical.initial_update` |
| `model_jax.fsc_neural_routing` | `model.neural_router` |
| `model_jax.fsc_policy_free_optimization` | `model.historical.budget` |
| `model_jax.fsc_restart_horizon` | `model.historical.restart_horizon` |
| `model_jax.fsc_reward_objective` | `model.historical.reward_objective` |
| `model_jax.fsc_reward_routing` | `model.reward_router` |
| `model_jax.fsc_stable_node0` | `model.historical.stable_node` |
| `model_jax.fsc_tabu_continuation` | `model.historical.tabu` |
| `model_jax.fsc_tasks` | `model.task_specs` |
| `model_jax.noisy_bandit3_fsc` | `model.quadratic` and `model.historical.quadratic_runner` |
| `model_jax.task_metadata` | `model.task_metadata` |
| `noisy_bmps_extension.metrics` | `memory_only.metrics` |
| `noisy_bmps_extension.streams` | `memory_only.bmps_streams` |
| `noisy_fsc_alternative_routers.routers` | `model.alternative_routers` |
| `noisy_fsc_capacity.fit` | `model.training`, `model.schedules`, `model.io` and `memory_only.training` |
| `noisy_fsc_capacity.model` | `model.lookup` and `memory_only.replay` |
| `noisy_fsc_capacity.streams` | `memory_only.sources` |
| `noisy_fsc_closed_loop.checkpoints` | `memory_only.closed_loop_checkpoints` |
| `noisy_fsc_closed_loop.gh128` | `memory_only.closed_loop_gh128` |
| `noisy_fsc_closed_loop.model` | `memory_only.closed_loop` |
| `noisy_fsc_closed_loop.numerics` | `memory_only.closed_loop_numerics` |
| `noisy_fsc_closed_loop.sampling` | `memory_only.closed_loop_evaluation` |
| `noisy_fsc_closed_loop.training` | `memory_only.closed_loop_training` |
| `noisy_fsc_fixed_sampling.bayes` | `memory_only.bayes` |
| `noisy_fsc_fixed_sampling.bmps` | `memory_only.bmps` |
| `noisy_fsc_fixed_sampling.samplers` | `memory_only.sampling` |
| `noisy_fsc_fixed_sampling.core` | `memory_only.fixed_prefix`; common receiver draw in `model.receiver_initial` |
| `noisy_fsc_fixed_sampling.training` | `model.array_digest` |
| `noisy_fsc_initialization.policy` | `model.initialization` |
| `noisy_fsc_k4.controllers` | `model.routers` |
| `noisy_fsc_k4.diagnostics` | `model.diagnostics` |
| `noisy_fsc_k4.numerics` | `model.integration` |
| `noisy_fsc_pooled.design` | `sampling_only.design` |
| `noisy_fsc_pooled.kernel` | `sampling_only.training` |
| `noisy_fsc_quadratic_time.actor` | `model.row_diagnostics` |
| `noisy_fsc_quadratic_time.bases` | `model.refined_quadratic` |
| `noisy_fsc_quadratic_time.decoder` | `sampling_only.time_decoder` |
| `noisy_fsc_quadratic_time.integration` | `model.refined_integration` |
| `noisy_fsc_quadratic_time.model` | `model.physical` |
| `noisy_fsc_quadratic_time.sampling` | `memory_only.timed_evaluation` |
| `noisy_fsc_quadratic_time.training` | `memory_only.closed_loop_schedule` |
| `noisy_fsc_stage_d_mlp.evaluation_checks` | `model.evaluation_checks` |
| `noisy_fsc_transfer_adaptation.model` | `sampling_only.transfer` |
| `noisy_fsc_warmup.direct` | `model.adam` |
| `noisy_fsc_warmup.features` | `sampling_only.features` and `sampling_only.policy` |

### Files, contracts and compatibility

- The old experiment package initializers were empty or labeled their directory. Their implementations moved as listed above. The old `model_jax` files for Bandit2 controller and task, the native controller, quadratic, reward and neural routers and `noisy_fsc_k4.controllers` remain small class-import shims for trusted pickle class lookup.
- Shared task descriptors, historical Bandit2 validation and search helpers have transitive callers in the native noisy path. Those definitions remain available under `model`. Unreferenced two-arm study functions remain accessible in the baseline Git commit. The exported standalone CLI covers noisy Bandit3.
- Retained research helpers include the alternative routers, exact fixed-prefix branch, warmup/direct optimizer primitives, time-dependent decoder, timed execution, S/P/PS weight masks and the MLP evaluation gate. The exported baseline had these building blocks. Full time-conditioned and MLP studies, large sparse routers, private artifact registries, cluster launchers and source data were outside the snapshot.
- The historical native adapter still reconstructs original callbacks with `inspect`, AST and `exec` under `model.historical.quadratic_runner`. Related legacy native/reward adapters, the old first-arm hook, and the historical evaluation gate also remain isolated. A static rewrite would need its own verification against archived optimizer state and actor overrides.
- Both original R files, all requirements pins and the public smoke invocation remain. Legacy NPZ schemas still load. The portable JSON/run wrapper is new. It does not translate archived Slurm resume manifests or relocate their references.

### Verification

Python 3.11.18, NumPy 1.26.4, SciPy 1.14.1, JAX/JAXlib 0.4.26, Optax 0.2.2 and Chex 0.1.86 were used on CPU with JAX float64.

The baseline smoke passed and printed

```text
Passed: base FSC, replay receiver, closed-loop receiver, pooled sampling and stopping.
```

The checked-in synthetic baseline was captured before relocation using the baseline module paths and the fixed seeds and cases in `tests/reference_case.py`. This data includes 340 arrays. Initial values, two adaptive router kernels, bin masses, continuous execution, stationary features, pooled updates, Z, and recorded replay are compared directly. The historical native trace includes proposal decisions, masks, protected/released moments, objective counters and world refresh. Lookup and replay runs exercise optimizer serialization, and the lookup case compares uninterrupted and resumed fits. No preexisting baseline smoke failures were observed.

All 11 regression and CLI tests passed. A wheel built from a clean staged tree imported all 80 model, analysis and compatibility modules and passed the public smoke test. The largest absolute discrepancy across the synthetic baseline arrays was **0.0**. The suite compares gradients with absolute tolerance 1e-10 and relative tolerance 1e-8. Other floating-point baseline arrays use absolute tolerance 1e-10. Discrete arrays and counters compare exactly. The original evaluation and numerical certification methods remain separate paths. Both R scripts rendered successfully with temporary copies of the original CSV inputs from the analysis workspace. No historical experiment was launched or re-run.
