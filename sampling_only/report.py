"""Fold-level and combined results for the locked zero-shot comparison."""

import csv
from collections import defaultdict

import numpy as np

from model import io


METRICS = ("reward", "observations", "J")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_target(path, identity, lock_hash, test_seed, weight_hash, method):
    if not path.is_file():
        return "missing", {}
    row = io.read(path)
    if (row["method"], row["lock_sha256"], row["test_seed"], row["weight_sha256"]) != (
        method, lock_hash, test_seed, weight_hash
    ) or any(row[key] != value for key, value in identity.items()):
        raise ValueError(f"Evaluation does not match its registered identity: {path}")
    io.verify({str(path.with_name("trials.npz")): row["trials_sha256"]})
    if set(row["checks"]) != {"reward", "observations", "utility"} or any(
        check["passed"] != (abs(check["mean"]) <= 5 * check["SE"] + 1e-4)
        for check in row["checks"].values()
    ) or row["certified"] != all(check["passed"] for check in row["checks"].values()):
        raise ValueError(f"Evaluation has inconsistent certification: {path}")
    return ("certified" if row["certified"] else "failed"), row


def metrics(row):
    return {**{key: row.get("population", {}).get(key) for key in METRICS},
            **{f"simulated_{key}": row.get("simulation", {}).get(name)
               for key, name in zip(METRICS, ("reward", "observations", "utility"))}}


def group_summary(rows):
    complete = all(row["status"] == "certified" for row in rows)
    return dict(expected=len(rows), certified=sum(r["status"] == "certified" for r in rows),
                missing=sum(r["status"] == "missing" for r in rows),
                failed=sum(r["status"] == "failed" for r in rows),
                **{key: float(np.mean([row[key] for row in rows])) if complete else None for key in METRICS})


def summarize(doc, locked, lock_hash, results_dir, output_dir):
    method = locked["method"]
    previous = output_dir / "summary.json"
    if previous.exists() and io.read(previous)["method"] != method:
        raise ValueError("Use separate output directories for the two actor architectures")
    output_dir.mkdir(parents=True, exist_ok=True)
    actors = {row["index"]: row for row in doc["actors"]}
    sources = {row["index"]: row for row in doc["sources"]}
    rows, references, matrices, heldout = [], {}, defaultdict(list), defaultdict(list)

    for target, source in sources.items():
        fold, = [f["fold"] for f in doc["split"]["folds"] if source["seed"] in f["test"]]
        identity = dict(actor=None, target=target, sigma=source["sigma"], seed=source["seed"],
                        donor_K="native", test_K=source["K"], fold=None)
        status, record = read_target(results_dir / "reference" / str(target) / "report.json",
                                     identity, lock_hash, source["banks"]["test"], None, method)
        reference = dict(identity, fold=fold, status=status, **metrics(record))
        references[target] = reference
        rows.append(reference)
        for view in (str(fold), "combined"):
            matrices[(source["sigma"], view, "native", source["K"])].append(reference)

    for pair in doc["pooled_transfers"]:
        actor, target = pair["actor"], pair["target"]
        source = sources[target]
        identity = {key: pair[key] for key in ("actor", "target", "sigma", "seed", "donor_K", "fold")}
        identity["test_K"] = pair["target_K"]
        weight_hash = locked["selected"][str(actor)]["weights_sha256"]
        status, record = read_target(results_dir / "transfer" / str(actor) / str(target) / "report.json",
                                     identity, lock_hash, source["banks"]["test"], weight_hash, method)
        row = dict(identity, status=status, **metrics(record))
        rows.append(row)
        heldout[actor].append(row)
        for view in (str(pair["fold"]), "combined"):
            matrices[(pair["sigma"], view, pair["donor_K"], pair["target_K"])].append(row)

    matched = {(row["fold"], row["target"]): row for row in rows if row["donor_K"] == row["test_K"]}
    contrasts = []
    for row in rows:
        if row["donor_K"] == row["test_K"]:
            continue
        own = matched[(row["fold"], row["target"])]
        status = ("failed" if "failed" in (own["status"], row["status"]) else
                  "missing" if "missing" in (own["status"], row["status"]) else "certified")
        contrasts.append(dict(sigma=row["sigma"], fold=row["fold"], target=row["target"], seed=row["seed"],
                              matched_K=row["test_K"], competitor=row["donor_K"], status=status,
                              **{key: own[key] - row[key] if status == "certified" else None for key in METRICS}))
    contrast_groups = defaultdict(list)
    for row in contrasts:
        for view in (str(row["fold"]), "combined"):
            contrast_groups[(row["sigma"], view, row["matched_K"], row["competitor"])].append(row)

    train_vs_test, training_targets = [], []
    for index, actor in actors.items():
        selection = io.read(locked["selected"][str(index)]["selection"])
        training = selection["training_scores"]
        training_targets.extend(dict(actor=index, sigma=actor["sigma"], fold=actor["fold"],
                                     donor_K=actor["capacity"], target_K=sources[row["target"]]["K"], **row)
                                for row in training)
        for test_K in sorted({r["test_K"] for r in heldout[index]}):
            test = group_summary([r for r in heldout[index] if r["test_K"] == test_K])
            train = [r for r in training if sources[r["target"]]["K"] == test_K]
            train_vs_test.append(dict(actor=index, sigma=actor["sigma"], fold=actor["fold"],
                                      donor_K=actor["capacity"], target_K=test_K, train_controllers=len(train),
                                      **{f"train_{key}": float(np.mean([r[key] for r in train])) if train else None
                                         for key in METRICS},
                                      selected_validation_utility=selection["chosen"]["validation_utility"],
                                      **{f"heldout_{key}": value for key, value in test.items()}))

    write_csv(output_dir / "heldout_targets.csv", rows)
    write_csv(output_dir / "training_targets.csv", training_targets)
    write_csv(output_dir / "transfer_matrices.csv", [
        dict(sigma=sd, view=view, donor_K=donor, target_K=target, **group_summary(group))
        for (sd, view, donor, target), group in matrices.items()
    ])
    write_csv(output_dir / "matched_K_paired_targets.csv", contrasts)
    write_csv(output_dir / "matched_K_paired_means.csv", [
        dict(sigma=sd, view=view, matched_K=k, competitor=competitor, **group_summary(group))
        for (sd, view, k, competitor), group in contrast_groups.items()
    ])
    write_csv(output_dir / "train_vs_heldout.csv", train_vs_test)
    result = dict(method=method, lock_sha256=lock_hash,
                  all_complete=all(r["status"] == "certified" for r in rows),
                  expected_transfers=len(doc["pooled_transfers"]), expected_references=len(references),
                  missing=sum(r["status"] == "missing" for r in rows), failed=sum(r["status"] == "failed" for r in rows),
                  results=str(output_dir))
    io.write(output_dir / "summary.json", result)
    return result
