"""Run closed-loop one- versus two-step GAM base-pose refinement in LIBERO."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
GAM_ROOT = ROOT / "vendor" / "Geometric-Action-Model"
for path in (GAM_ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from nwmm.gam_delta_pose import (  # noqa: E402
    GAMSpatialRGBBackbone,
    apply_robot_delta_to_world,
    load_delta_pose_checkpoint,
)
from scripts.collect_gam_delta_pose_rgb import robot_root_world_pose  # noqa: E402
from scripts.train_gam_delta_pose_head import load_rows  # noqa: E402
from robot.evaluation.rollout_env import create_rollout_env_libero  # noqa: E402


def angle_error(first: float, second: float) -> float:
    return abs(math.atan2(math.sin(first - second), math.cos(first - second)))


def pose_error(pose: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    return (
        float(np.linalg.norm(pose[:2] - target[:2])),
        float(math.degrees(angle_error(float(pose[2]), float(target[2])))),
    )


def summarize(records: list[dict], step: int) -> dict[str, float]:
    xy = np.asarray([row[f"step_{step}_xy_m"] for row in records])
    yaw = np.asarray([row[f"step_{step}_yaw_deg"] for row in records])
    return {
        "refine_steps": step,
        "num_samples": len(records),
        "xy_mean_m": float(xy.mean()),
        "xy_median_m": float(np.median(xy)),
        "yaw_mean_deg": float(yaw.mean()),
        "yaw_median_deg": float(np.median(yaw)),
        "within_5cm_10deg": float(np.mean((xy <= 0.05) & (yaw <= 10.0))),
        "within_10cm_20deg": float(np.mean((xy <= 0.10) & (yaw <= 20.0))),
    }


def summarize_conditional_second(records: list[dict], threshold_m: float) -> dict[str, float]:
    apply_second = np.asarray(
        [np.linalg.norm(np.asarray(row["delta_2_robot"])[:2]) >= threshold_m for row in records]
    )
    xy_1 = np.asarray([row["step_1_xy_m"] for row in records])
    xy_2 = np.asarray([row["step_2_xy_m"] for row in records])
    yaw_1 = np.asarray([row["step_1_yaw_deg"] for row in records])
    yaw_2 = np.asarray([row["step_2_yaw_deg"] for row in records])
    xy = np.where(apply_second, xy_2, xy_1)
    yaw = np.where(apply_second, yaw_2, yaw_1)
    return {
        "policy": "apply step 2 only when predicted translation norm reaches threshold",
        "translation_threshold_m": float(threshold_m),
        "second_step_applied": int(apply_second.sum()),
        "num_samples": len(records),
        "xy_mean_m": float(xy.mean()),
        "xy_median_m": float(np.median(xy)),
        "yaw_mean_deg": float(yaw.mean()),
        "yaw_median_deg": float(np.median(yaw)),
        "within_5cm_10deg": float(np.mean((xy <= 0.05) & (yaw <= 10.0))),
        "within_10cm_20deg": float(np.mean((xy <= 0.10) & (yaw <= 20.0))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--render-gpu-device-id", type=int, default=7)
    parser.add_argument("--second-step-min-translation-m", type=float, default=0.15)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head, checkpoint = load_delta_pose_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    manifest = Path(config["manifest"]).expanduser().resolve()
    data_dir = Path(args.data_dir).expanduser().resolve() if args.data_dir else manifest.parent
    all_rows = load_rows(data_dir / "manifest.jsonl")
    rows = [row for row in all_rows if row["split"] == args.split]
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    metadata = json.loads((data_dir / "metadata.json").read_text())
    cameras = tuple(config.get("cameras") or [config.get("camera", "robot0_eye_in_hand")])

    backbone = GAMSpatialRGBBackbone(
        gam_repo_dir=config["gam_root"],
        da3_ckpt_path=config["da3_ckpt"],
        gam_policy_ckpt_path=config["gam_policy_ckpt"],
        level=int(config["gam_da3_level"]),
        output_mode=config["feature_mode"],
        spatial_grid_size=int(config["spatial_grid_size"]),
        spatial_projection_dim=int(config["spatial_projection_dim"]),
        spatial_projection_seed=int(config["seed"]),
    ).to(device).eval()
    scales = torch.tensor(config["target_scales"], dtype=torch.float32, device=device)

    def predict(obs: dict) -> np.ndarray:
        arrays = [np.asarray(obs[f"{camera}_image"], dtype=np.float32) / 255.0 for camera in cameras]
        images = torch.from_numpy(np.stack(arrays).transpose(0, 3, 1, 2).copy()).to(device)
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            features = backbone(images).reshape(1, len(cameras), -1).flatten(1)
        with torch.inference_mode():
            prediction = head(features.float()) * scales
        return prediction.squeeze(0).detach().cpu().numpy()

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
    records = []
    try:
        init_index = int(metadata["init_state_index"]) % len(init_states)
        env.set_init_state(init_states[init_index])
        live_default = np.asarray(metadata["default_world_pose"], dtype=np.float32)
        env.set_robot_base_world_pose(live_default)
        actual_default = robot_root_world_pose(env)
        if max(pose_error(actual_default, live_default)) > 1e-4:
            raise AssertionError(f"Live default pose mismatch: {actual_default} vs {live_default}")

        for row_index, row in enumerate(rows):
            initial = np.asarray(row["current_world_pose"], dtype=np.float32)
            target = np.asarray(row["default_world_pose"], dtype=np.float32)
            initial_info = env.set_robot_base_world_pose(initial)
            actual_0 = robot_root_world_pose(env)
            delta_1 = predict(env.get_observation())
            commanded_1 = apply_robot_delta_to_world(actual_0, delta_1)
            step_1_info = env.set_robot_base_world_pose(commanded_1)
            actual_1 = robot_root_world_pose(env)
            delta_2 = predict(env.get_observation())
            commanded_2 = apply_robot_delta_to_world(actual_1, delta_2)
            step_2_info = env.set_robot_base_world_pose(commanded_2)
            actual_2 = robot_root_world_pose(env)
            error_0 = pose_error(actual_0, target)
            error_1 = pose_error(actual_1, target)
            error_2 = pose_error(actual_2, target)
            records.append(
                {
                    "sample_index": int(row["sample_index"]),
                    "initial_world_pose": actual_0.tolist(),
                    "delta_1_robot": delta_1.tolist(),
                    "step_1_world_pose": actual_1.tolist(),
                    "delta_2_robot": delta_2.tolist(),
                    "step_2_world_pose": actual_2.tolist(),
                    "step_0_xy_m": error_0[0],
                    "step_0_yaw_deg": error_0[1],
                    "step_1_xy_m": error_1[0],
                    "step_1_yaw_deg": error_1[1],
                    "step_2_xy_m": error_2[0],
                    "step_2_yaw_deg": error_2[1],
                    "collision_free": [
                        bool(initial_info["collision_free"]),
                        bool(step_1_info["collision_free"]),
                        bool(step_2_info["collision_free"]),
                    ],
                }
            )
            if (row_index + 1) % 10 == 0 or row_index == 0:
                print(f"iterative refine {row_index + 1}/{len(rows)}", flush=True)
    finally:
        env.close()

    metrics = {
        "task_name": task_name,
        "split": args.split,
        "cameras": list(cameras),
        "steps": {str(step): summarize(records, step) for step in (0, 1, 2)},
        "conditional_step_2": summarize_conditional_second(
            records, args.second_step_min_translation_m
        ),
        "collision_free_all_steps": float(
            np.mean([all(row["collision_free"]) for row in records])
        ),
    }
    output = Path(
        args.output or Path(args.checkpoint).with_suffix(f".{args.split}_iterative2.jsonl")
    ).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        for row in records:
            handle.write(json.dumps(row) + "\n")
    output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"records: {output}")


if __name__ == "__main__":
    main()
