"""Audit a GAM delta-pose manifest with explicit MuJoCo geom distances."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GAM_ROOT = ROOT / "vendor" / "Geometric-Action-Model"
for path in (GAM_ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.train_gam_delta_pose_head import load_rows  # noqa: E402
from robot.evaluation.rollout_env import create_rollout_env_libero  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--render-gpu-device-id", type=int, default=7)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser().resolve()
    rows = load_rows(data_dir / "manifest.jsonl")
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    metadata = json.loads((data_dir / "metadata.json").read_text())
    cameras = tuple(metadata.get("cameras") or [metadata["camera"]])
    groups: dict[tuple[str, int, int], list[dict]] = {}
    for row in rows:
        key = (
            str(row.get("suite", metadata.get("suite"))),
            int(row.get("task_id", metadata.get("task_id", 0))),
            int(row.get("init_state_index", metadata.get("init_state_index", 0))),
        )
        groups.setdefault(key, []).append(row)

    invalid = []
    overlap_pairs: Counter[str] = Counter()
    processed = 0
    for (suite, task_id, init_state_index), task_rows in groups.items():
        env, task_name, init_states = create_rollout_env_libero(
            suite_name=suite,
            task_id=task_id,
            camera_names=cameras,
            camera_size=int(metadata.get("camera_size", 224)),
            render_gpu_device_id=args.render_gpu_device_id,
            control_freq=20,
            env_image_hflip=True,
            env_image_vflip=True,
            env_image_rotate180=True,
        )
        try:
            env.set_init_state(init_states[init_state_index % len(init_states)])
            for row in task_rows:
                info = env.set_robot_base_world_pose(
                    np.asarray(row["current_world_pose"], dtype=np.float32)
                )
                if not info["collision_free"]:
                    pair = info.get("overlap_pair")
                    pair_name = None
                    if pair:
                        pair_name = (
                            f"{pair.get('robot_geom_name')} <-> "
                            f"{pair.get('environment_geom_name')}"
                        )
                        overlap_pairs[pair_name] += 1
                    invalid.append(
                        {
                            "sample_index": int(row["sample_index"]),
                            "suite": suite,
                            "task_id": task_id,
                            "task_name": row.get("task_name", task_name),
                            "split": row.get("split"),
                            "generalization_split": row.get("generalization_split"),
                            "current_world_pose": row["current_world_pose"],
                            "contact_collision": info.get("contact_collision"),
                            "geometry_overlap": info.get("geometry_overlap"),
                            "overlap_pair": pair,
                        }
                    )
                processed += 1
                if processed % 500 == 0:
                    print(f"audited {processed}/{len(rows)}", flush=True)
        finally:
            env.close()

    summary = {
        "data_dir": str(data_dir),
        "collision_check": "contact_plus_mj_geom_distance",
        "num_samples": len(rows),
        "num_collision_free": len(rows) - len(invalid),
        "num_invalid": len(invalid),
        "invalid_fraction": len(invalid) / max(1, len(rows)),
        "overlap_pairs": dict(overlap_pairs.most_common()),
        "invalid_samples": invalid,
    }
    output = Path(
        args.output or data_dir / "collision_audit_geom_distance.json"
    ).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "invalid_samples"}, indent=2))
    print(f"audit: {output}")


if __name__ == "__main__":
    main()
