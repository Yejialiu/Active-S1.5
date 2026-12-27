#!/usr/bin/env python
"""Offline per-scene pose accuracy for delta-pose plug-in checkpoints."""

import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from nwmm.pose_world_model import build_pose_world_model
from scripts.train_pose_jepa import WorldMobiJEPADataset


def wrap_angle(x):
    return np.arctan2(np.sin(x), np.cos(x))


def angular_distance(a, b):
    return np.abs(wrap_angle(a - b))


def layout_style_from_path(path):
    match = re.search(r"layout(\d+)_style(\d+)", str(path))
    if match is None:
        return None, None
    return int(match.group(1)), int(match.group(2))


def robot_delta_to_global(delta_poses, context_pose):
    delta_poses = np.asarray(delta_poses, dtype=np.float32)
    context_pose = np.asarray(context_pose, dtype=np.float32)
    c = np.cos(context_pose[2])
    s = np.sin(context_pose[2])
    global_x = context_pose[0] + c * delta_poses[:, 0] - s * delta_poses[:, 1]
    global_y = context_pose[1] + s * delta_poses[:, 0] + c * delta_poses[:, 1]
    global_theta = wrap_angle(context_pose[2] + delta_poses[:, 2])
    return np.stack([global_x, global_y, global_theta], axis=1).astype(np.float32)


def load_oracle_poses(path):
    with open(path, "r") as f:
        data = json.load(f)
    rows = data["rows"] if isinstance(data, dict) and "rows" in data else data
    out = {}
    for row in rows:
        out[(int(row["layout_id"]), int(row.get("style_id", row["layout_id"])))] = np.asarray(
            row["pose"], dtype=np.float32
        )
    return out


def select_pose(candidates, mode):
    candidates = np.asarray(candidates, dtype=np.float32)
    if mode == "first":
        return candidates[0]
    mean_pose = np.array(
        [
            candidates[:, 0].mean(),
            candidates[:, 1].mean(),
            np.arctan2(np.sin(candidates[:, 2]).mean(), np.cos(candidates[:, 2]).mean()),
        ],
        dtype=np.float32,
    )
    if mode == "mean":
        return mean_pose
    if mode == "medoid":
        dist = np.linalg.norm(candidates[:, :2] - mean_pose[:2][None], axis=1)
        dist += 0.25 * angular_distance(candidates[:, 2], mean_pose[2])
        return candidates[int(np.argmin(dist))]
    raise ValueError(f"Unsupported select mode: {mode}")


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    config = ckpt["config"]
    model = build_pose_world_model(config).to(device)
    state = ckpt["model_state_dict"]
    if ckpt.get("head_only"):
        missing, unexpected = model.load_state_dict(state, strict=False)
        unexpected = list(unexpected)
        bad_missing = [k for k in missing if not k.startswith("context_encoder.jepa_model.")]
        if bad_missing or unexpected:
            raise RuntimeError(f"Failed to load head-only checkpoint: missing={bad_missing}, unexpected={unexpected}")
    else:
        model.load_state_dict(state)
    model.eval()
    return model, config


def summarize(rows):
    by_scene = defaultdict(list)
    for row in rows:
        by_scene[row["scene"]].append(row)
    summary = {}
    for scene, items in sorted(by_scene.items()):
        def mean(key):
            return float(np.mean([x[key] for x in items]))

        summary[scene] = {
            "n": len(items),
            "delta_xy_err_mean": mean("delta_xy_err"),
            "delta_theta_err_deg_mean": mean("delta_theta_err_deg"),
            "one_step_xy_err_mean": mean("one_step_xy_err"),
            "one_step_theta_err_deg_mean": mean("one_step_theta_err_deg"),
            "dist_to_oracle_before_mean": mean("dist_to_oracle_before"),
            "dist_to_oracle_after_mean": mean("dist_to_oracle_after"),
            "dist_to_oracle_improvement_mean": mean("dist_to_oracle_improvement"),
            "improved_fraction": float(np.mean([x["dist_to_oracle_improvement"] > 0 for x in items])),
        }
    all_items = [item for items in by_scene.values() for item in items]
    summary["ALL"] = {
        "n": len(all_items),
        "delta_xy_err_mean": float(np.mean([x["delta_xy_err"] for x in all_items])),
        "delta_theta_err_deg_mean": float(np.mean([x["delta_theta_err_deg"] for x in all_items])),
        "one_step_xy_err_mean": float(np.mean([x["one_step_xy_err"] for x in all_items])),
        "one_step_theta_err_deg_mean": float(np.mean([x["one_step_theta_err_deg"] for x in all_items])),
        "dist_to_oracle_before_mean": float(np.mean([x["dist_to_oracle_before"] for x in all_items])),
        "dist_to_oracle_after_mean": float(np.mean([x["dist_to_oracle_after"] for x in all_items])),
        "dist_to_oracle_improvement_mean": float(np.mean([x["dist_to_oracle_improvement"] for x in all_items])),
        "improved_fraction": float(np.mean([x["dist_to_oracle_improvement"] > 0 for x in all_items])),
    }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", required=True, help="Comma-separated name=path entries.")
    parser.add_argument("--local-log-dir", required=True)
    parser.add_argument("--mobipi-log-dir", default=None)
    parser.add_argument("--success-pose-json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--select-mode", choices=["first", "mean", "medoid"], default="first")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    oracle = load_oracle_poses(args.success_pose_json)
    results = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_entries = []
    for entry in args.checkpoints.split(","):
        name, path = entry.split("=", 1)
        ckpt_entries.append((name, path))

    for name, ckpt_path in ckpt_entries:
        model, config = load_model(ckpt_path, device)
        dataset = WorldMobiJEPADataset(
            args.local_log_dir,
            args.mobipi_log_dir or args.local_log_dir,
            input_modality=config.get("input_modality", "image"),
            pointnum=config.get("pointnum", 8192),
            image_size=config.get("image_size", 256),
            top_k=config.get("top_k", 4),
            repeat=1,
            seed=1,
            target_local_radius=config.get("target_local_radius"),
            target_frame=config.get("target_frame", "robot_delta"),
            score_weight_temperature=config.get("score_weight_temperature", 0.05),
            teacher_pose_source=config.get("teacher_pose_source", "first"),
            delta_max_xy_step=config.get("delta_max_xy_step"),
            delta_max_theta_step=config.get("delta_max_theta_step"),
            success_pose_json=args.success_pose_json,
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        rows = []
        item_offset = 0
        with torch.no_grad():
            for batch in loader:
                wm_input = batch["wm_input"].to(device).float()
                pred_delta = model.propose(wm_input).detach().cpu().numpy()
                target_delta = batch["target_poses"].numpy()
                context_pose = batch["context_pose"].numpy()
                bsz = len(wm_input)
                for j in range(bsz):
                    item = dataset.items[item_offset + j]
                    local_path = item[-1]
                    layout_id, style_id = layout_style_from_path(local_path)
                    scene = f"layout{layout_id}_style{style_id}"
                    pred = select_pose(pred_delta[j], args.select_mode)
                    target = target_delta[j, 0]
                    ctx = context_pose[j]
                    pred_global = robot_delta_to_global(pred[None], ctx)[0]
                    target_global = robot_delta_to_global(target[None], ctx)[0]
                    oracle_pose = oracle[(layout_id, style_id)]
                    before = float(np.linalg.norm(ctx[:2] - oracle_pose[:2]))
                    after = float(np.linalg.norm(pred_global[:2] - oracle_pose[:2]))
                    rows.append(
                        {
                            "scene": scene,
                            "local_path": local_path,
                            "context_pose": ctx.tolist(),
                            "pred_delta": pred.tolist(),
                            "target_delta": target.tolist(),
                            "pred_global": pred_global.tolist(),
                            "target_global": target_global.tolist(),
                            "oracle_pose": oracle_pose.tolist(),
                            "delta_xy_err": float(np.linalg.norm(pred[:2] - target[:2])),
                            "delta_theta_err_deg": float(np.rad2deg(angular_distance(pred[2], target[2]))),
                            "one_step_xy_err": float(np.linalg.norm(pred_global[:2] - target_global[:2])),
                            "one_step_theta_err_deg": float(
                                np.rad2deg(angular_distance(pred_global[2], target_global[2]))
                            ),
                            "dist_to_oracle_before": before,
                            "dist_to_oracle_after": after,
                            "dist_to_oracle_improvement": before - after,
                        }
                    )
                item_offset += bsz
        results[name] = {
            "checkpoint": ckpt_path,
            "config": config,
            "select_mode": args.select_mode,
            "summary": summarize(rows),
            "rows": rows,
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    for name, result in results.items():
        print(f"\n== {name} ==")
        for scene, row in result["summary"].items():
            print(
                f"{scene:16s} n={row['n']:2d} "
                f"delta_xy={row['delta_xy_err_mean']:.3f}m "
                f"delta_th={row['delta_theta_err_deg_mean']:.1f}deg "
                f"step_xy={row['one_step_xy_err_mean']:.3f}m "
                f"oracle_improve={row['dist_to_oracle_improvement_mean']:.3f}m "
                f"improved={row['improved_fraction']:.2f}"
            )
    print(f"\nsaved {args.output}")


if __name__ == "__main__":
    main()
