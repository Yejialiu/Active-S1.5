"""Evaluate one-step GAM RGB delta-pose refinement without a feature cache."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nwmm.gam_delta_pose import (  # noqa: E402
    GAMSpatialRGBBackbone,
    apply_robot_delta_to_world,
    load_delta_pose_checkpoint,
)
from scripts.train_gam_delta_pose_head import RGBDeltaDataset, load_rows  # noqa: E402


def angle_error(first: float, second: float) -> float:
    return abs(math.atan2(math.sin(first - second), math.cos(first - second)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--output", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head, checkpoint = load_delta_pose_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    manifest = Path(config["manifest"]).expanduser().resolve()
    data_dir = Path(args.data_dir).expanduser().resolve() if args.data_dir else manifest.parent
    rows = load_rows(data_dir / "manifest.jsonl")
    if args.split != "all":
        rows = [row for row in rows if row["split"] == args.split]
    cameras = tuple(config.get("cameras") or [config.get("camera", "robot0_eye_in_hand")])
    dataset = RGBDeltaDataset(data_dir, rows, cameras)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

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
    rows_by_index = {int(row["sample_index"]): row for row in rows}
    predictions = []

    with torch.inference_mode():
        for images, targets, sample_indices in loader:
            images = images.to(device)
            batch_size_actual, num_cameras = images.shape[:2]
            images = images.flatten(0, 1)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                features = backbone(images).reshape(batch_size_actual, num_cameras, -1).flatten(1)
            predicted = (head(features.float()) * scales).cpu().numpy()
            for pred_delta, target_delta, sample_index in zip(
                predicted, targets.numpy(), sample_indices.numpy()
            ):
                row = rows_by_index[int(sample_index)]
                current = np.asarray(row["current_world_pose"], dtype=np.float32)
                default = np.asarray(row["default_world_pose"], dtype=np.float32)
                refined = apply_robot_delta_to_world(current, pred_delta)
                predictions.append(
                    {
                        "sample_index": int(sample_index),
                        "predicted_delta_robot": pred_delta.tolist(),
                        "target_delta_robot": target_delta.tolist(),
                        "refined_world_pose": refined.tolist(),
                        "default_world_pose": default.tolist(),
                        "residual_xy_m": float(np.linalg.norm(refined[:2] - default[:2])),
                        "residual_yaw_deg": float(math.degrees(angle_error(float(refined[2]), float(default[2])))),
                    }
                )

    xy = np.asarray([row["residual_xy_m"] for row in predictions])
    yaw = np.asarray([row["residual_yaw_deg"] for row in predictions])
    metrics = {
        "split": args.split,
        "num_samples": len(predictions),
        "refined_xy_mean_m": float(xy.mean()),
        "refined_xy_median_m": float(np.median(xy)),
        "refined_yaw_mean_deg": float(yaw.mean()),
        "refined_yaw_median_deg": float(np.median(yaw)),
        "within_5cm_10deg": float(np.mean((xy <= 0.05) & (yaw <= 10.0))),
        "within_10cm_20deg": float(np.mean((xy <= 0.10) & (yaw <= 20.0))),
    }
    output = Path(args.output or Path(args.checkpoint).with_suffix(f".{args.split}_predictions.jsonl"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        for row in predictions:
            handle.write(json.dumps(row) + "\n")
    output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"predictions: {output.resolve()}")


if __name__ == "__main__":
    main()
