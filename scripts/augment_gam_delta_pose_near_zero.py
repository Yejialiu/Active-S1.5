"""Add near-default and exact zero-delta onboard RGB samples to a dataset."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GAM_ROOT = ROOT / "vendor" / "Geometric-Action-Model"
for path in (GAM_ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from nwmm.gam_delta_pose import apply_robot_delta_to_world, world_target_to_robot_delta  # noqa: E402
from scripts.collect_gam_delta_pose_rgb import robot_root_world_pose  # noqa: E402
from scripts.train_gam_delta_pose_head import load_rows  # noqa: E402
from robot.evaluation.rollout_env import create_rollout_env_libero  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--near-samples", type=int, default=400)
    parser.add_argument("--near-radius", type=float, default=0.15)
    parser.add_argument("--near-yaw-degrees", type=float, default=15.0)
    parser.add_argument("--micro-samples", type=int, default=300)
    parser.add_argument("--micro-radius", type=float, default=0.05)
    parser.add_argument("--micro-yaw-degrees", type=float, default=5.0)
    parser.add_argument("--zero-samples", type=int, default=200)
    parser.add_argument(
        "--extra-val-fraction",
        type=float,
        default=0.0,
        help="Fraction of each added group reserved for gate-aware validation",
    )
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--render-gpu-device-id", type=int, default=7)
    parser.add_argument("--max-attempts", type=int, default=256)
    args = parser.parse_args()
    if not 0.0 <= args.extra_val_fraction < 1.0:
        raise ValueError("--extra-val-fraction must be in [0, 1)")

    source = Path(args.source_data_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    source_rows = load_rows(source / "manifest.jsonl")
    metadata = json.loads((source / "metadata.json").read_text())
    cameras = tuple(metadata.get("cameras") or [metadata["camera"]])
    shutil.copytree(source / "images", output / "images", copy_function=os.link)

    env, task_name, init_states = create_rollout_env_libero(
        suite_name=metadata["suite"],
        task_id=int(metadata["task_id"]),
        camera_names=cameras,
        camera_size=int(metadata["camera_size"]),
        render_gpu_device_id=args.render_gpu_device_id,
        control_freq=20,
        env_image_hflip=True,
        env_image_vflip=True,
        env_image_rotate180=True,
    )
    added_rows = []
    try:
        init_index = int(metadata["init_state_index"]) % len(init_states)
        env.set_init_state(init_states[init_index])
        default = np.asarray(metadata["default_world_pose"], dtype=np.float32)
        env.set_robot_base_world_pose(default)
        if np.max(np.abs(robot_root_world_pose(env) - default)) > 1e-5:
            raise AssertionError("Live simulator default does not match source metadata")

        groups = (
            ("near", args.near_samples, args.near_radius, args.near_yaw_degrees),
            ("micro", args.micro_samples, args.micro_radius, args.micro_yaw_degrees),
            ("zero", args.zero_samples, 0.0, 0.0),
        )
        sample_index = max(int(row["sample_index"]) for row in source_rows) + 1
        added_index = 0
        for group, count, radius, yaw_degrees in groups:
            validation_count = int(round(int(count) * args.extra_val_fraction))
            for group_index in range(int(count)):
                sample_seed = int(args.seed + added_index * 1000003)
                if group == "zero":
                    pose_info = env.set_robot_base_world_pose(default)
                    pose_info.update({"attempts": 1, "distance_m": 0.0, "yaw_degrees": 0.0})
                else:
                    pose_info = env.randomize_robot_base_pose(
                        radius=float(radius),
                        yaw_range_degrees=float(yaw_degrees),
                        seed=sample_seed,
                        max_attempts=args.max_attempts,
                    )
                current = robot_root_world_pose(env)
                delta = world_target_to_robot_delta(current, default)
                reconstructed = apply_robot_delta_to_world(current, delta)
                xy_roundtrip = float(np.linalg.norm(reconstructed[:2] - default[:2]))
                yaw_roundtrip = abs(
                    math.atan2(
                        math.sin(float(reconstructed[2] - default[2])),
                        math.cos(float(reconstructed[2] - default[2])),
                    )
                )
                if xy_roundtrip > 1e-5 or yaw_roundtrip > 1e-5:
                    raise AssertionError("Robot-frame SE(2) target failed round-trip check")
                if group == "zero" and np.max(np.abs(delta)) > 1e-6:
                    raise AssertionError(f"Exact-default target is not zero: {delta}")

                obs = env.get_observation()
                image_name = f"{sample_index:06d}.jpg"
                image_paths = {}
                for camera in cameras:
                    relative = Path("images") / camera / image_name
                    Image.fromarray(np.asarray(obs[f"{camera}_image"], dtype=np.uint8)).save(
                        output / relative, quality=95, subsampling=0
                    )
                    image_paths[camera] = str(relative)
                added_rows.append(
                    {
                        "sample_index": sample_index,
                        "split": "val" if group_index < validation_count else "train",
                        "sample_group": group,
                        "image": image_paths[cameras[0]],
                        "images": image_paths,
                        "cameras": list(cameras),
                        "sample_seed": sample_seed,
                        "current_world_pose": current.tolist(),
                        "default_world_pose": default.tolist(),
                        "target_delta_robot": delta.tolist(),
                        "collision_free": bool(pose_info["collision_free"]),
                        "sampling_attempts": int(pose_info["attempts"]),
                        "sampled_distance_m": float(pose_info["distance_m"]),
                        "sampled_yaw_degrees": float(pose_info["yaw_degrees"]),
                    }
                )
                sample_index += 1
                added_index += 1
                if added_index % 100 == 0 or added_index == 1:
                    print(f"added near/zero samples {added_index}", flush=True)
    finally:
        env.close()

    combined = source_rows + added_rows
    with (output / "manifest.jsonl").open("w") as handle:
        for row in combined:
            handle.write(json.dumps(row) + "\n")
    metadata.update(
        {
            "schema_version": 3,
            "num_samples": len(combined),
            "split_counts": {
                split: sum(row["split"] == split for row in combined)
                for split in ("train", "val", "test")
            },
            "augmentation_source": str(source),
            "near_zero_augmentation": {
                "near": {
                    "samples": args.near_samples,
                    "radius_m": args.near_radius,
                    "yaw_degrees": args.near_yaw_degrees,
                },
                "micro": {
                    "samples": args.micro_samples,
                    "radius_m": args.micro_radius,
                    "yaw_degrees": args.micro_yaw_degrees,
                },
                "zero": {"samples": args.zero_samples},
                "extra_val_fraction": args.extra_val_fraction,
                "seed": args.seed,
            },
            "manifest": str(output / "manifest.jsonl"),
            "task_name": task_name,
        }
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
