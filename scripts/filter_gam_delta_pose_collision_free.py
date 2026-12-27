"""Create a hard-linked collision-clean dataset and filtered feature cache."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--audit", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-feature-cache", default=None)
    parser.add_argument("--output-feature-cache", default=None)
    parser.add_argument(
        "--exclude-task-keys",
        default="",
        help="Comma-separated suite:task keys to remove, e.g. libero_10:0,libero_10:1",
    )
    args = parser.parse_args()

    source = Path(args.source_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    audit_path = Path(
        args.audit or source / "collision_audit_geom_distance.json"
    ).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    audit = json.loads(audit_path.read_text())
    if audit.get("collision_check") != "contact_plus_mj_geom_distance":
        raise ValueError(f"Unsupported collision audit contract: {audit.get('collision_check')}")
    invalid = {int(row["sample_index"]) for row in audit["invalid_samples"]}
    excluded_tasks = {
        item.strip()
        for item in args.exclude_task_keys.split(",")
        if item.strip()
    }
    rows = load_jsonl(source / "manifest.jsonl")
    clean_rows = [
        row
        for row in rows
        if int(row["sample_index"]) not in invalid
        and f"{row.get('suite')}:{row.get('task_id')}" not in excluded_tasks
    ]
    audited_clean_rows = [
        row for row in rows if int(row["sample_index"]) not in invalid
    ]
    if len(audited_clean_rows) != int(audit["num_collision_free"]):
        raise AssertionError("Audit and manifest collision-free counts disagree")

    output.mkdir(parents=True)
    linked_paths: set[str] = set()
    for row in clean_rows:
        image_paths = row.get("images") or {row["camera"]: row["image"]}
        for relative in image_paths.values():
            if relative in linked_paths:
                continue
            src = source / relative
            dst = output / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
            linked_paths.add(relative)
        row["collision_free"] = True
        row["collision_check"] = "contact_plus_mj_geom_distance_audited"

    with (output / "manifest.jsonl").open("w") as handle:
        for row in clean_rows:
            handle.write(json.dumps(row) + "\n")

    metadata = json.loads((source / "metadata.json").read_text())
    metadata["tasks"] = [
        task
        for task in metadata.get("tasks", [])
        if f"{task.get('suite')}:{task.get('task_id')}" not in excluded_tasks
    ]
    metadata.update(
        {
            "num_samples": len(clean_rows),
            "split_counts": {
                split: sum(row["split"] == split for row in clean_rows)
                for split in ("train", "val", "test")
            },
            "generalization_counts": {
                group: sum(row.get("generalization_split") == group for row in clean_rows)
                for group in ("seen_task", "heldout_task")
            },
            "collision_check": "contact_plus_mj_geom_distance_audited",
            "collision_contract": (
                "Every retained pose passed MuJoCo contact and explicit "
                "robot/environment mj_geomDistance checks with 0.1 mm tolerance."
            ),
            "collision_audit": str(audit_path),
            "source_dataset": str(source),
            "removed_colliding_samples": len(invalid),
            "excluded_task_keys": sorted(excluded_tasks),
            "excluded_task_samples": len(audited_clean_rows) - len(clean_rows),
            "manifest": str(output / "manifest.jsonl"),
        }
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    cache_summary = None
    if args.source_feature_cache:
        source_cache = Path(args.source_feature_cache).expanduser().resolve()
        output_cache = Path(
            args.output_feature_cache
            or output / source_cache.name
        ).expanduser().resolve()
        cache = torch.load(source_cache, map_location="cpu", weights_only=False)
        valid_indices = {int(row["sample_index"]) for row in clean_rows}
        keep = torch.tensor(
            [int(index) in valid_indices for index in cache["sample_indices"]],
            dtype=torch.bool,
        )
        if int(keep.sum()) != len(clean_rows):
            raise AssertionError("Feature cache and clean manifest indices disagree")
        cache["features"] = cache["features"][keep]
        cache["targets"] = cache["targets"][keep]
        cache["sample_indices"] = cache["sample_indices"][keep]
        cache["manifest"] = str(output / "manifest.jsonl")
        cache["collision_check"] = "contact_plus_mj_geom_distance_audited"
        output_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, output_cache)
        cache_summary = {"path": str(output_cache), "num_samples": int(keep.sum())}

    summary = {
        "source_samples": len(rows),
        "clean_samples": len(clean_rows),
        "removed_samples": len(invalid),
        "excluded_task_samples": len(audited_clean_rows) - len(clean_rows),
        "split_counts": metadata["split_counts"],
        "generalization_counts": metadata["generalization_counts"],
        "linked_images": len(linked_paths),
        "feature_cache": cache_summary,
    }
    (output / "filter_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
