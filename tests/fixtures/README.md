# Synthetic baseline

`synthetic_baseline.npz` contains 340 arrays from the pinned Python 3.11 CPU environment at original commit `163b875dba229a532eb7e2f444b6fca9655c9b31`. The arrays were captured before the package move with the seeds and small workloads now documented in `tests/reference_case.py`. The SHA-256 is `05eb454bdc1ff03a2b081c9e87ea957aa3aa30fd2d02a2ef01f818e9153e1e95`.

The data are synthetic. They include fresh models, independent simulation, short training traces and resume state arrays. The regression tests read this fixture with pickle disabled. To inspect or compare regenerated arrays, write them to a separate output file with `python -m tests.reference_case /path/to/synthetic_comparison.npz`.
