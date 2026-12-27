"""Collect paired onboard RGB to robot-frame default-pose deltas."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GAM_ROOT = ROOT / "vendor" / "Geometric-Action-Model"
for path in (GAM_ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from nwmm.gam_delta_pose import apply_robot_delta_to_world, world_target_to_robot_delta
from robot.evaluation.rollout_env import create_rollout_env_libero


def robot_root_world_pose(env) -> np.ndarray:
    inner = getattr(env.env, "env", env.env)
    robot = inner.robots[0]
    body_name = robot.robot_model.root_body
    position = np.asarray(inner.sim.data.get_body_xpos(body_name), dtype=np.float64)
    rotation = np.asarray(inner.sim.data.get_body_xmat(body_name), dtype=np.float64).reshape(3, 3)
    yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    return np.asarray([position[0], position[1], yaw], dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--radius", type=float, default=0.5)
    parser.add_argument("--yaw-degrees", type=float, default=90.0)
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=2)
    parser.add_argument("--init-state-index", type=int, default=0)
    parser.add_argument("--camera", default=None, help="Deprecated single-camera alias")
    parser.add_argument(
        "--cameras",
        default="robot0_eye_in_hand",
        help="Comma-separated onboard camera names",
    )
    parser.add_argument("--camera-size", type=int, default=224)
    parser.add_argument("--render-gpu-device-id", type=int, default=7)
    parser.add_argument("--max-attempts", type=int, default=256)
    args = parser.parse_args()
    cameras = tuple(
        name.strip() for name in (args.camera or args.cameras).split(",") if name.strip()
    )
    if not cameras:
        raise ValueError("At least one camera is required")

    if args.num_samples < 1:
        raise ValueError("--num-samples must be positive")
    output_dir = Path(args.output_dir).expanduser().resolve()
    image_dirs = {camera: output_dir / "images" / camera for camera in cameras}
    for image_dir in image_dirs.values():
        image_dir.mkdir(parents=True, exist_ok=True)

    env, task_name, init_states = create_rollout_env_libero(
        suite_name=args.suite,
        task_id=args.task_id,
        camera_names=cameras,
        camera_size=args.camera_size,
        render_gpu_device_id=args.render_gpu_device_id,
        control_freq=20,
        env_image_hflip=True,
        env_image_vflip=True,
        env_image_rotate180=True,
    )
    try:
        init_index = int(args.init_state_index) % len(init_states)
        env.set_init_state(init_states[init_index])
        default_world_pose = robot_root_world_pose(env)
        split_rng = np.random.default_rng(args.seed + 991)
        split_order = split_rng.permutation(args.num_samples)
        split_by_index = np.empty(args.num_samples, dtype=object)
        train_end = int(round(0.8 * args.num_samples))
        val_end = int(round(0.9 * args.num_samples))
        split_by_index[split_order[:train_end]] = "train"
        split_by_index[split_order[train_end:val_end]] = "val"
        split_by_index[split_order[val_end:]] = "test"

        rows = []
        manifest_path = output_dir / "manifest.jsonl"
        with manifest_path.open("w", buffering=1) as manifest:
            for sample_index in range(args.num_samples):
                sample_seed = int(args.seed + sample_index * 1000003)
                pose_info = env.randomize_robot_base_pose(
                    radius=args.radius,
                    yaw_range_degrees=args.yaw_degrees,
                    seed=sample_seed,
                    max_attempts=args.max_attempts,
                )
                current_world_pose = robot_root_world_pose(env)
                delta_robot = world_target_to_robot_delta(current_world_pose, default_world_pose)
                reconstructed = apply_robot_delta_to_world(current_world_pose, delta_robot)
                xy_error = float(np.linalg.norm(reconstructed[:2] - default_world_pose[:2]))
                yaw_error = abs(
                    math.atan2(
                        math.sin(float(reconstructed[2] - default_world_pose[2])),
                        math.cos(float(reconstructed[2] - default_world_pose[2])),
                    )
                )
                if xy_error > 1e-5 or yaw_error > 1e-5:
                    raise AssertionError(
                        f"SE(2) round trip failed: xy={xy_error}, yaw={yaw_error}"
                    )

                obs = env.get_observation()
                image_name = f"{sample_index:06d}.jpg"
                image_paths = {}
                for camera in cameras:
                    image_key = f"{camera}_image"
                    if image_key not in obs:
                        raise KeyError(
                            f"Missing robot RGB observation {image_key}; keys={sorted(obs)}"
                        )
                    image = np.asarray(obs[image_key], dtype=np.uint8)
                    Image.fromarray(image).save(
                        image_dirs[camera] / image_name,
                        quality=95,
                        subsampling=0,
                    )
                    image_paths[camera] = f"images/{camera}/{image_name}"
                row = {
                    "sample_index": sample_index,
                    "split": str(split_by_index[sample_index]),
                    "images": image_paths,
                    "cameras": list(cameras),
                    "sample_seed": sample_seed,
                    "current_world_pose": current_world_pose.tolist(),
                    "default_world_pose": default_world_pose.tolist(),
                    "target_delta_robot": delta_robot.tolist(),
                    "collision_free": bool(pose_info["collision_free"]),
                    "sampling_attempts": int(pose_info["attempts"]),
                    "sampled_distance_m": float(pose_info["distance_m"]),
                    "sampled_yaw_degrees": float(pose_info["yaw_degrees"]),
                }
                manifest.write(json.dumps(row) + "\n")
                rows.append(row)
                if (sample_index + 1) % 100 == 0 or sample_index == 0:
                    print(f"collected {sample_index + 1}/{args.num_samples}", flush=True)

        metadata = {
            "schema_version": 2,
            "suite": args.suite,
            "task_id": args.task_id,
            "task_name": task_name,
            "init_state_index": init_index,
            "cameras": list(cameras),
            "camera_size": args.camera_size,
            "num_samples": len(rows),
            "split_counts": {
                split: sum(row["split"] == split for row in rows)
                for split in ("train", "val", "test")
            },
            "radius_m": args.radius,
            "yaw_degrees": args.yaw_degrees,
            "default_world_pose": default_world_pose.tolist(),
            "target_frame": "current_robot",
            "target_formula": "R(current_yaw)^T * (default_xy-current_xy), wrap(default_yaw-current_yaw)",
            "image_preprocess": "LIBERO natural vflip plus checkpoint-compatible hflip",
            "seed": args.seed,
            "manifest": str(manifest_path),
        }
        (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(metadata, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
