# Standalone figures

Install `ggplot2`. Copy the original summary CSVs beside their scripts. From the repository root run

```bash
Rscript figures/memory_policy_transfer.R
Rscript figures/sampling_policy_transfer.R
```

| Input CSV | Columns and scope |
| --- | --- |
| `memory_policy_transfer.csv` | `memory_policy_K`, `sampling_policy`, `normalized_reward`, `normalized_reward_trial_SE`. SD6 best-seed results at K4, K8, K16 and K32. Sampling labels are `FSC sampling` and `BMPS sampling`. Error bars are one trial standard error for the selected fitted seed. |
| `sampling_policy_transfer.csv` | `training_memory_K`, `test_memory_K`, `normalized_reward`. Four historical SD4 cells across K4 and K16. Same-K diagonal values exclude the seed used to fit the sampling policy. |

The scripts write `plots/memory_policy_transfer.png` and `plots/sampling_policy_transfer.png` relative to this directory. Both CSVs and generated figures live outside Git. The scripts plot the supplied values directly, so use the archived summary CSVs for the historical figures.
