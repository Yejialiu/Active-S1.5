"""Collect a grouped multi-suite dataset for seen- and held-out-task pose refinement."""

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

from nwmm.gam_delta_pose import apply_robot_delta_to_world, world_target_to_robot_delta  # noqa: E402
from scripts.collect_gam_delta_pose_rgb import robot_root_world_pose  # noqa: E402
from robot.evaluation.rollout_env import create_rollout_env_libero  # noqa: E402


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(",") if item.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--suites", default="libero_spatial,libero_object,libero_goal,libero_10"
    )
    parser.add_argument("--seen-task-ids", default="0,2,4,6,8")
    parser.add_argument("--heldout-task-ids", default="1,3,5,7,9")
    parser.add_argument("--wide-train", type=int, default=100)
    parser.add_argument("--wide-val", type=int, default=20)
    parser.add_argument("--wide-test", type=int, default=20)
    parser.add_argument("--heldout-test", type=int, default=40)
    parser.add_argument("--near-train", type=int, default=20)
    parser.add_argument("--near-val", type=int, default=3)
    parser.add_argument("--micro-train", type=int, default=15)
    parser.add_argument("--micro-val", type=int, default=2)
    parser.add_argument("--zero-train", type=int, default=10)
    parser.add_argument("--zero-val", type=int, default=2)
    parser.add_argument(
        "--cameras",
        default="robot0_robotview,robot0_eye_in_hand",
        help="Comma-separated live RGB cameras; defaults to Robotview plus wrist camera",
    )
    parser.add_argument("--camera-size", type=int, default=224)
    parser.add_argument("--render-gpu-device-id", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--max-attempts", type=int, default=512)
    parser.add_argument("--wide-radius", type=float, default=1.0)
    parser.add_argument("--wide-yaw-degrees", type=float, default=180.0)
    args = parser.parse_args()

    output = Path(args.output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.mkdir(parents=True)
    suites = tuple(item.strip() for item in args.suites.split(",") if item.strip())
    seen_task_ids = parse_ints(args.seen_task_ids)
    heldout_task_ids = parse_ints(args.heldout_task_ids)
    cameras = tuple(item.strip() for item in args.cameras.split(",") if item.strip())
    if "robot0_robotview" not in cameras:
        raise ValueError("Multi-task pose data must include robot0_robotview")
    if set(seen_task_ids) & set(heldout_task_ids):
        raise ValueError("Seen and held-out task IDs must be disjoint")

    manifest_path = output / "manifest.jsonl"
    rows = []
    sample_index = 0
    task_metadata = []
    with manifest_path.open("w", buffering=1) as manifest:
        for suite_index, suite in enumerate(suites):
            for task_id in seen_task_ids + heldout_task_ids:
                heldout = task_id in heldout_task_ids
                env, task_name, init_states = create_rollout_env_libero(
                    suite_name=suite,
                    task_id=task_id,
                    camera_names=cameras,
                    camera_size=args.camera_size,
                    render_gpu_device_id=args.render_gpu_device_id,
                    control_freq=20,
                    env_image_hflip=True,
                    env_image_vflip=True,
                    env_image_rotate180=True,
                )
                try:
                    env.set_init_state(init_states[0])
                    default = robot_root_world_pose(env)
                    default_collision_info = env.set_robot_base_world_pose(default)
                    if not default_collision_info["collision_free"]:
                        raise RuntimeError(
                            "Canonical target pose is not collision-free; refusing to "
                            f"collect {suite}/task_{task_id}: {default_collision_info}"
                        )
                    task_metadata.append(
                        {
                            "suite": suite,
                            "task_id": task_id,
                            "task_name": task_name,
                            "generalization_split": "heldout_task" if heldout else "seen_task",
                            "default_world_pose": default.tolist(),
                            "default_collision_check": "contact_plus_mj_geom_distance",
                        }
                    )
                    if heldout:
                        groups = (("wide", "test", args.heldout_test, args.wide_radius, args.wide_yaw_degrees),)
                    else:
                        groups = (
                            ("wide", "train", args.wide_train, args.wide_radius, args.wide_yaw_degrees),
                            ("wide", "val", args.wide_val, args.wide_radius, args.wide_yaw_degrees),
                            ("wide", "test", args.wide_test, args.wide_radius, args.wide_yaw_degrees),
                            ("near", "train", args.near_train, 0.15, 15.0),
                            ("near", "val", args.near_val, 0.15, 15.0),
                            ("micro", "train", args.micro_train, 0.05, 5.0),
                            ("micro", "val", args.micro_val, 0.05, 5.0),
                            ("zero", "train", args.zero_train, 0.0, 0.0),
                            ("zero", "val", args.zero_val, 0.0, 0.0),
                        )
                    task_local_index = 0
                    image_dir = output / "images" / suite / f"task_{task_id:02d}"
                    image_dir.mkdir(parents=True, exist_ok=True)
                    for group, split, count, radius, yaw_degrees in groups:
                        for _ in range(int(count)):
                            sample_seed = int(
                                args.seed
                                + suite_index * 1000000007
                                + task_id * 10000019
                                + task_local_index * 100003
                            )
                            if group == "zero":
                                pose_info = env.set_robot_base_world_pose(default)
                                pose_info.update(
                                    {"attempts": 1, "distance_m": 0.0, "yaw_degrees": 0.0}
                                )
                            else:
                                pose_info = env.randomize_robot_base_pose(
                                    radius=radius,
                                    yaw_range_degrees=yaw_degrees,
                                    seed=sample_seed,
                                    max_attempts=args.max_attempts,
                                )
                            current = robot_root_world_pose(env)
                            delta = world_target_to_robot_delta(current, default)
                            reconstructed = apply_robot_delta_to_world(current, delta)
                            if np.linalg.norm(reconstructed[:2] - default[:2]) > 1e-5:
                                raise AssertionError("SE(2) position round trip failed")
                            yaw_error = abs(
                                math.atan2(
                                    math.sin(float(reconstructed[2] - default[2])),
                                    math.cos(float(reconstructed[2] - default[2])),
                                )
                            )
                            if yaw_error > 1e-5 or (group == "zero" and np.max(np.abs(delta)) > 1e-6):
                                raise AssertionError("SE(2) yaw/zero target check failed")
                            observation = env.get_observation()
                            image_paths = {}
                            for camera in cameras:
                                camera_dir = image_dir / camera
                                camera_dir.mkdir(parents=True, exist_ok=True)
                                relative = (
                                    Path("images") / suite / f"task_{task_id:02d}"
                                    / camera / f"{sample_index:07d}.jpg"
                                )
                                image = np.asarray(observation[f"{camera}_image"], dtype=np.uint8)
                                Image.fromarray(image).save(
                                    output / relative, quality=95, subsampling=0
                                )
                                image_paths[camera] = str(relative)
                            row = {
                                "sample_index": sample_index,
                                "split": split,
                                "sample_group": group,
                                "generalization_split": "heldout_task" if heldout else "seen_task",
                                "suite": suite,
                                "task_id": task_id,
                                "task_name": task_name,
                                "init_state_index": 0,
                                "image": image_paths[cameras[0]],
                                "images": image_paths,
                                "cameras": list(cameras),
                                "proprio": {
                                    key: np.asarray(observation[key], dtype=np.float32).tolist()
                                    for key in (
                                        "robot0_eef_pos",
                                        "robot0_eef_quat",
                                        "robot0_gripper_qpos",
                                    )
                                },
                                "sample_seed": sample_seed,
                                "current_world_pose": current.tolist(),
                                "default_world_pose": default.tolist(),
                                "target_delta_robot": delta.tolist(),
                                "collision_free": bool(pose_info["collision_free"]),
                                "sampling_attempts": int(pose_info["attempts"]),
                                "contact_rejections": int(
                                    pose_info.get("contact_rejections", 0)
                                ),
                                "geometry_rejections": int(
                                    pose_info.get("geometry_rejections", 0)
                                ),
                                "collision_check": pose_info.get(
                                    "collision_check", "contact_plus_mj_geom_distance"
                                ),
                                "sampled_distance_m": float(pose_info["distance_m"]),
                                "sampled_yaw_degrees": float(pose_info["yaw_degrees"]),
                            }
                            manifest.write(json.dumps(row) + "\n")
                            rows.append(row)
                            sample_index += 1
                            task_local_index += 1
                    print(
                        f"collected {suite} task={task_id} heldout={heldout} total={sample_index}",
                        flush=True,
                    )
                finally:
                    env.close()

    metadata = {
        "schema_version": 4,
        "protocol": "multi_suite_even_task_train_odd_task_heldout",
        "suites": list(suites),
        "seen_task_ids": list(seen_task_ids),
        "heldout_task_ids": list(heldout_task_ids),
        "camera": cameras[0],
        "cameras": list(cameras),
        "camera_size": args.camera_size,
        "num_samples": len(rows),
        "split_counts": {
            split: sum(row["split"] == split for row in rows)
            for split in ("train", "val", "test")
        },
        "generalization_counts": {
            group: sum(row["generalization_split"] == group for row in rows)
            for group in ("seen_task", "heldout_task")
        },
        "radius_m": args.wide_radius,
        "yaw_degrees": args.wide_yaw_degrees,
        "target_frame": "current_robot",
        "target_formula": "R(current_yaw)^T * (default_xy-current_xy), wrap(default_yaw-current_yaw)",
        "collision_check": "contact_plus_mj_geom_distance",
        "collision_contract": (
            "Reject MuJoCo contacts and explicit robot/environment geom penetration; "
            "the geom-distance check covers world-welded static-static pairs."
        ),
        "seed": args.seed,
        "manifest": str(manifest_path),
        "tasks": task_metadata,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({key: metadata[key] for key in ("num_samples", "split_counts", "generalization_counts")}, indent=2))


if __name__ == "__main__":
    main()
