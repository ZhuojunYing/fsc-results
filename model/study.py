"""Shared source identities for fresh dense quadratic fits and their analyses."""

from pathlib import Path

from model import io

CAPACITIES = (4, 8, 16, 32, 64)
SIGMAS = (4., 6.)


def source_slots(seeds):
    return [dict(index=index, sigma=sigma, K=K, seed=seed)
            for index, (sigma, K, seed) in enumerate(
                (sigma, K, seed) for sigma in SIGMAS for K in CAPACITIES for seed in seeds)]


def slot_path(root, sigma, K, seed):
    return Path(root) / f"SD{sigma:g}" / f"K{K}" / f"seed{seed}"


def selected_base(root, row):
    folder = slot_path(root, row["sigma"], row["K"], row["seed"])
    finish = io.read(io.input_path(folder / "selection.json"))
    run = io.read(io.input_path(folder / "run.json"))["model"]
    if (finish.get("status") != "complete" or finish.get("test_used_for_selection") is not False
            or any(run[key] != row[key] for key in ("sigma", "K", "seed"))):
        raise ValueError(f"Wrong base fit or incomplete checkpoint selection at {folder}")
    record = finish["selected"]
    checkpoint = io.input_path(record["checkpoint"], folder)
    io.verify({str(checkpoint): record["sha256"]})
    return checkpoint, record["sha256"]
