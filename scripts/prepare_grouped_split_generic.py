"""Generic source/session-grouped train/val/test split.

The existing sem_shape_prepare_grouped.py hardcodes group names and split
assignments for the shape-classification dataset. This is the same
methodology, written so it can run on Aim 1's real SEM/EDS/microFTIR
benchmark the moment Dr. Ram's particles and their manifest exist, without
rewriting the grouping logic from scratch under deadline pressure.

Input: a CSV manifest with columns image_path, label, group_id, where
group_id identifies the source stock/imaging session a particle came from
(never the image itself). Every row sharing a group_id goes to the same
split, so no session leaks across train/val/test, the fix documented in
evidence/public/sem_shape_grouped/README.md.

Usage:
    python scripts/prepare_grouped_split_generic.py \
        --manifest data/aim1_benchmark_manifest.csv \
        --output data/aim1_grouped_split \
        --val-ratio 0.15 --test-ratio 0.15 --seed 42
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def load_manifest(path: Path):
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def assign_groups_to_splits(rows, val_ratio: float, test_ratio: float, seed: int):
    """Assign whole groups (not images) to train/val/test, per class, so
    every class gets its own proportional group assignment instead of one
    global shuffle (which can starve a small class of any val/test group,
    the bead-class problem documented in sem_shape_grouped/README.md)."""
    by_class_group = defaultdict(set)
    for r in rows:
        by_class_group[r["label"]].add(r["group_id"])

    rng = random.Random(seed)
    group_split = {}
    warnings = []
    for label, groups in by_class_group.items():
        groups = sorted(groups)
        rng.shuffle(groups)
        n = len(groups)
        n_val = max(1, round(n * val_ratio)) if n > 1 else 0
        n_test = max(1, round(n * test_ratio)) if n > 1 else 0
        if n_val + n_test >= n:
            n_val = n_test = 0
        test_groups = groups[:n_test]
        val_groups = groups[n_test : n_test + n_val]
        train_groups = groups[n_test + n_val :]
        if not val_groups or not test_groups:
            warnings.append(
                f"class '{label}' has only {n} source group(s); cannot hold out "
                f"both val and test without reusing a group across splits. "
                f"All {n} group(s) assigned to train; this class has no held-out "
                f"evaluation data, report that plainly rather than fudge it."
            )
        for g in train_groups:
            group_split[g] = "train"
        for g in val_groups:
            group_split[g] = "val"
        for g in test_groups:
            group_split[g] = "test"

    return group_split, warnings


def write_split(rows, group_split, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    by_split = defaultdict(list)
    for r in rows:
        split = group_split[r["group_id"]]
        by_split[split].append(r)

    for split in ("train", "val", "test"):
        out_path = output_dir / f"{split}.csv"
        with out_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image_path", "label", "group_id"])
            writer.writeheader()
            for r in by_split[split]:
                writer.writerow(r)

    summary = {
        "counts_per_split": {s: len(by_split[s]) for s in ("train", "val", "test")},
        "groups_per_split": {
            s: sorted({r["group_id"] for r in by_split[s]}) for s in ("train", "val", "test")
        },
    }
    (output_dir / "dataset_split_summary_grouped.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    group_split, warnings = assign_groups_to_splits(rows, args.val_ratio, args.test_ratio, args.seed)
    summary = write_split(rows, group_split, args.output)

    for w in warnings:
        print(f"WARNING: {w}")
    print(json.dumps(summary["counts_per_split"], indent=2))


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        # Minimal synthetic check: 2 classes, one with 4 groups, one with a
        # single group (the bead-class scenario), confirms single-group
        # classes correctly get zero held-out data instead of a silent leak.
        synthetic_rows = (
            [{"image_path": f"a{i}.png", "label": "PE", "group_id": f"g{i}"} for i in range(4) for _ in range(5)]
            + [{"image_path": f"b{i}.png", "label": "PVC", "group_id": "only_group"} for i in range(5)]
        )
        group_split, warnings = assign_groups_to_splits(synthetic_rows, 0.15, 0.15, seed=0)
        assert group_split["only_group"] == "train", "single-group class must stay entirely in train"
        assert len(warnings) == 1 and "PVC" in warnings[0]
        assert len({group_split[r["group_id"]] for r in synthetic_rows if r["label"] == "PE"}) > 1, (
            "4-group class should split across more than one partition"
        )
        print("self-test passed")
    else:
        main()
