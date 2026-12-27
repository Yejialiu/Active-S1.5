"""Train a one-step robot-frame delta-pose head on frozen spatial GAM RGB features."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nwmm.gam_delta_pose import (
    ContinueGateHead,
    DeltaPoseHead,
    GAMSpatialRGBBackbone,
    apply_robot_delta_to_world,
)


class RGBDeltaDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict], cameras: tuple[str, ...] | None = None) -> None:
        self.root = root
        self.rows = rows
        first = rows[0] if rows else {}
        default_cameras = tuple(first.get("cameras") or ([first["camera"]] if "camera" in first else []))
        self.cameras = tuple(cameras or default_cameras)
        if not self.cameras:
            raise ValueError("Dataset has no camera metadata; pass --cameras")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image_paths = row.get("images")
        if image_paths is None:
            image_paths = {row["camera"]: row["image"]}
        images = []
        for camera in self.cameras:
            image = np.asarray(
                Image.open(self.root / image_paths[camera]).convert("RGB"), dtype=np.float32
            ) / 255.0
            images.append(torch.from_numpy(np.transpose(image, (2, 0, 1)).copy()))
        target = torch.tensor(row["target_delta_robot"], dtype=torch.float32)
        return torch.stack(images), target, int(row["sample_index"])


def load_rows(manifest: Path) -> list[dict]:
    with manifest.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_checkpoint_map(value: str | None) -> dict[str, str]:
    if not value:
        return {}
    result = {}
    for item in value.split(","):
        suite, separator, checkpoint = item.partition("=")
        if not separator or not suite.strip() or not checkpoint.strip():
            raise ValueError(
                "--gam-policy-ckpt-map must contain comma-separated suite=/path entries"
            )
        result[suite.strip()] = str(Path(checkpoint.strip()).expanduser().resolve())
    return result


def extract_features(
    backbone: GAMSpatialRGBBackbone,
    dataset: RGBDeltaDataset,
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    features = []
    targets = []
    indices = []
    backbone.eval()
    with torch.inference_mode():
        for batch_index, (images, target, sample_index) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            batch_size_actual, num_cameras = images.shape[:2]
            images = images.flatten(0, 1)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                feature = backbone(images).reshape(batch_size_actual, num_cameras, -1).flatten(1)
            features.append(feature.float().cpu())
            targets.append(target)
            indices.append(sample_index)
            if (batch_index + 1) % 10 == 0 or batch_index == 0:
                print(f"feature batches {batch_index + 1}/{len(loader)}", flush=True)
    return torch.cat(features), torch.cat(targets), torch.cat(indices)


def append_task_language_features(
    features: torch.Tensor,
    indices: torch.Tensor,
    rows_by_index: dict[int, dict],
    *,
    model_path: str,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    from robot.modeling.conditioning import TextConditioner

    descriptions = sorted({str(row["task_name"]) for row in rows_by_index.values()})
    encoder = TextConditioner(
        encoder_type="t5",
        t5_model=model_path,
        proj_dim=768,
    ).to(device).eval()
    encoded = {}
    with torch.inference_mode():
        for start in range(0, len(descriptions), 16):
            batch = descriptions[start : start + 16]
            tokens = encoder.encode_tokens(batch, pad_to=77)
            hidden = tokens["last_hidden_state"]
            mask = tokens["attention_mask"].to(hidden.dtype).unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)
            encoded.update({text: value.float().cpu() for text, value in zip(batch, pooled)})
    language = torch.stack(
        [encoded[str(rows_by_index[int(index)]["task_name"])] for index in indices]
    )
    language_dim = int(language.shape[1])
    # GAM projected visual tokens and raw T5 states differ by roughly three
    # orders of magnitude. Normalize each modality before fusion so language
    # is not erased by the pose head's joint LayerNorm.
    language = F.layer_norm(language.float(), (language_dim,))
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat((features.float(), language), dim=1), language_dim


def canonical_proprio_7d(row: dict) -> torch.Tensor:
    raw = row.get("proprio")
    if raw is None:
        raise KeyError(f"Sample {row.get('sample_index')} has no proprio observation")
    pos = torch.as_tensor(raw["robot0_eef_pos"], dtype=torch.float32).flatten()[:3]
    quat = torch.as_tensor(raw["robot0_eef_quat"], dtype=torch.float32).flatten()[:4]
    quat = quat / quat.norm().clamp_min(1e-12)
    xyz = quat[:3]
    qw = quat[3].clamp(-1.0, 1.0)
    denominator = torch.sqrt((1.0 - qw * qw).clamp_min(0.0))
    angle = 2.0 * torch.acos(qw)
    axis_angle = xyz * angle / denominator.clamp_min(1e-12)
    if denominator <= 1e-8:
        axis_angle = torch.zeros_like(axis_angle)
    qpos = torch.as_tensor(raw["robot0_gripper_qpos"], dtype=torch.float32).flatten()
    grip_width = qpos[0:1] - qpos[1:2]
    return torch.cat((pos, axis_angle, grip_width))


def append_proprio_features(
    features: torch.Tensor,
    indices: torch.Tensor,
    rows_by_index: dict[int, dict],
) -> tuple[torch.Tensor, list[float], list[float]]:
    train_values = torch.stack(
        [canonical_proprio_7d(row) for row in rows_by_index.values() if row["split"] == "train"]
    )
    mean = train_values.mean(0)
    std = train_values.std(0).clamp_min(1e-6)
    values = torch.stack(
        [canonical_proprio_7d(rows_by_index[int(index)]) for index in indices]
    )
    normalized = (values - mean) / std
    return torch.cat((features.float(), normalized), dim=1), mean.tolist(), std.tolist()


def evaluate(
    head: DeltaPoseHead,
    features: torch.Tensor,
    targets: torch.Tensor,
    rows_by_index: dict[int, dict],
    indices: torch.Tensor,
    scales: torch.Tensor,
    gate: ContinueGateHead | None = None,
    gate_stop_xy_m: float = 0.02,
    gate_stop_yaw_degrees: float = 2.0,
) -> dict[str, float]:
    head.eval()
    with torch.no_grad():
        pred_norm = head(features)
        target_norm = targets / scales
        pred = pred_norm * scales
        normalized_l1 = torch.mean(torch.abs(pred_norm - target_norm)).item()
        delta_l1 = torch.mean(torch.abs(pred - targets), dim=0)

    residual_xy = []
    residual_yaw = []
    baseline_xy = []
    baseline_yaw = []
    for pred_delta, sample_index in zip(pred.cpu().numpy(), indices.cpu().numpy()):
        row = rows_by_index[int(sample_index)]
        current = np.asarray(row["current_world_pose"], dtype=np.float32)
        target_world = np.asarray(row["default_world_pose"], dtype=np.float32)
        refined = apply_robot_delta_to_world(current, pred_delta)
        residual_xy.append(float(np.linalg.norm(refined[:2] - target_world[:2])))
        residual_yaw.append(
            abs(math.atan2(math.sin(float(refined[2] - target_world[2])), math.cos(float(refined[2] - target_world[2]))))
        )
        baseline_xy.append(float(np.linalg.norm(current[:2] - target_world[:2])))
        baseline_yaw.append(
            abs(math.atan2(math.sin(float(current[2] - target_world[2])), math.cos(float(current[2] - target_world[2]))))
        )
    residual_xy_np = np.asarray(residual_xy)
    residual_yaw_np = np.asarray(residual_yaw)
    baseline_xy_np = np.asarray(baseline_xy)
    baseline_yaw_np = np.asarray(baseline_yaw)
    metrics = {
        "normalized_l1": normalized_l1,
        "delta_x_mae_m": float(delta_l1[0]),
        "delta_y_mae_m": float(delta_l1[1]),
        "delta_yaw_mae_deg": float(np.rad2deg(float(delta_l1[2]))),
        "baseline_xy_mean_m": float(baseline_xy_np.mean()),
        "baseline_yaw_mean_deg": float(np.rad2deg(baseline_yaw_np.mean())),
        "refined_xy_mean_m": float(residual_xy_np.mean()),
        "refined_xy_median_m": float(np.median(residual_xy_np)),
        "refined_yaw_mean_deg": float(np.rad2deg(residual_yaw_np.mean())),
        "refined_yaw_median_deg": float(np.rad2deg(np.median(residual_yaw_np))),
        "within_5cm_10deg": float(np.mean((residual_xy_np <= 0.05) & (residual_yaw_np <= np.deg2rad(10.0)))),
        "within_10cm_20deg": float(np.mean((residual_xy_np <= 0.10) & (residual_yaw_np <= np.deg2rad(20.0)))),
        "num_samples": int(len(residual_xy_np)),
    }
    if gate is not None:
        with torch.no_grad():
            continue_target = (
                (torch.linalg.vector_norm(targets[:, :2], dim=1) > gate_stop_xy_m)
                | (torch.abs(targets[:, 2]) > math.radians(gate_stop_yaw_degrees))
            )
            continue_probability = torch.sigmoid(gate(features))
            continue_prediction = continue_probability >= 0.5
            metrics.update(
                {
                    "gate_accuracy": float((continue_prediction == continue_target).float().mean()),
                    "gate_continue_rate": float(continue_prediction.float().mean()),
                    "gate_target_continue_rate": float(continue_target.float().mean()),
                    "gate_stop_xy_m": float(gate_stop_xy_m),
                    "gate_stop_yaw_degrees": float(gate_stop_yaw_degrees),
                }
            )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--feature-cache", default=None)
    parser.add_argument(
        "--visual-feature-cache",
        default=None,
        help="Reuse an existing visual-only cache before appending task language features",
    )
    parser.add_argument("--gam-root", default=str(ROOT / "vendor" / "Geometric-Action-Model"))
    parser.add_argument("--da3-ckpt", default=None)
    parser.add_argument("--gam-policy-ckpt", default=None)
    parser.add_argument(
        "--gam-policy-ckpt-map",
        default=None,
        help="Optional comma-separated suite=/path mapping for suite-specific GAM backbones",
    )
    parser.add_argument(
        "--task-language-model",
        default=None,
        help="Optional local T5 model path; appends frozen pooled task-language features",
    )
    parser.add_argument(
        "--include-proprio",
        action="store_true",
        help="Append official GAM canonical 7D EEF/gripper proprioception",
    )
    parser.add_argument("--cameras", default=None, help="Comma-separated camera subset")
    parser.add_argument("--level", type=int, default=3)
    parser.add_argument("--feature-mode", choices=["pooled", "spatial_grid"], default="spatial_grid")
    parser.add_argument("--spatial-grid-size", type=int, default=4)
    parser.add_argument("--spatial-projection-dim", type=int, default=128)
    parser.add_argument("--extract-batch-size", type=int, default=8)
    parser.add_argument("--train-batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--train-continue-gate", action="store_true")
    parser.add_argument("--gate-hidden-dim", type=int, default=128)
    parser.add_argument("--gate-loss-weight", type=float, default=0.25)
    parser.add_argument("--gate-stop-xy-m", type=float, default=0.02)
    parser.add_argument("--gate-stop-yaw-degrees", type=float, default=2.0)
    parser.add_argument("--target-xy-scale", type=float, default=0.5)
    parser.add_argument("--target-yaw-scale-degrees", type=float, default=90.0)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260726)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir).expanduser().resolve()
    manifest = data_dir / "manifest.jsonl"
    rows = load_rows(manifest)
    metadata_path = data_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    available_cameras = tuple(
        metadata.get("cameras")
        or ([metadata["camera"]] if "camera" in metadata else [])
        or rows[0].get("cameras", [])
        or ([rows[0]["camera"]] if "camera" in rows[0] else [])
    )
    cameras = tuple(
        name.strip() for name in args.cameras.split(",") if name.strip()
    ) if args.cameras else available_cameras
    if not cameras or any(camera not in available_cameras for camera in cameras):
        raise ValueError(f"Requested cameras {cameras}; available cameras are {available_cameras}")
    rows_by_index = {int(row["sample_index"]): row for row in rows}
    gam_root = Path(args.gam_root).expanduser().resolve()
    da3_ckpt = Path(args.da3_ckpt or gam_root / "checkpoints" / "track4world_da3.pth").resolve()
    gam_policy_ckpt = Path(
        args.gam_policy_ckpt
        or gam_root / "checkpoints_hf" / "3da-libero-gam" / "spatial" / "gam.pt"
    ).resolve()
    gam_policy_ckpt_map = parse_checkpoint_map(args.gam_policy_ckpt_map)
    dataset_suites = {str(row.get("suite")) for row in rows if row.get("suite")}
    if gam_policy_ckpt_map and dataset_suites - set(gam_policy_ckpt_map):
        raise ValueError(
            f"Checkpoint map is missing suites: {sorted(dataset_suites - set(gam_policy_ckpt_map))}"
        )
    for checkpoint in gam_policy_ckpt_map.values():
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
    camera_tag = "_".join(camera.replace("robot0_", "") for camera in cameras)
    default_cache_name = (
        f"gam_{camera_tag}_spatial_features.pt"
        if args.feature_mode == "pooled"
        else f"gam_{camera_tag}_spatial_grid{args.spatial_grid_size}_proj{args.spatial_projection_dim}_features.pt"
    )
    if gam_policy_ckpt_map:
        default_cache_name = default_cache_name.replace("_features.pt", "_suiteaware_features.pt")
    cache_path = Path(args.feature_cache or data_dir / default_cache_name).resolve()
    task_language_model = (
        str(Path(args.task_language_model).expanduser().resolve())
        if args.task_language_model
        else None
    )

    if cache_path.exists():
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        cached_map = cache.get("gam_policy_ckpt_map") or {}
        if cached_map != gam_policy_ckpt_map:
            raise ValueError(
                f"Feature cache checkpoint map mismatch: cached={cached_map}, requested={gam_policy_ckpt_map}"
            )
        if not gam_policy_ckpt_map and str(cache.get("gam_policy_ckpt")) != str(gam_policy_ckpt):
            raise ValueError(
                "Feature cache GAM checkpoint mismatch: "
                f"cached={cache.get('gam_policy_ckpt')}, requested={gam_policy_ckpt}"
            )
        if cache.get("task_language_model") != task_language_model:
            raise ValueError(
                "Feature cache task-language model mismatch: "
                f"cached={cache.get('task_language_model')}, requested={task_language_model}"
            )
        if bool(cache.get("include_proprio", False)) != bool(args.include_proprio):
            raise ValueError(
                "Feature cache proprio setting mismatch: "
                f"cached={cache.get('include_proprio', False)}, requested={args.include_proprio}"
            )
        features = cache["features"].float()
        targets = cache["targets"].float()
        indices = cache["sample_indices"].long()
        feature_dim = int(features.shape[1])
        language_dim = int(cache.get("language_feature_dim", 0))
        proprio_mean = cache.get("proprio_mean")
        proprio_std = cache.get("proprio_std")
        print(f"loaded feature cache {cache_path}: {tuple(features.shape)}")
    else:
        if args.visual_feature_cache:
            visual_cache_path = Path(args.visual_feature_cache).expanduser().resolve()
            visual_cache = torch.load(visual_cache_path, map_location="cpu", weights_only=False)
            features = visual_cache["features"].float()
            targets = visual_cache["targets"].float()
            indices = visual_cache["sample_indices"].long()
            print(f"loaded visual feature cache {visual_cache_path}: {tuple(features.shape)}")
        else:
            checkpoint_groups = (
            [(suite, checkpoint, [row for row in rows if row.get("suite") == suite])
             for suite, checkpoint in gam_policy_ckpt_map.items()]
            if gam_policy_ckpt_map
            else [("all", str(gam_policy_ckpt), rows)]
            )
            feature_parts = []
            target_parts = []
            index_parts = []
            for suite, checkpoint, group_rows in checkpoint_groups:
                if not group_rows:
                    continue
                print(f"extracting {suite} features with {checkpoint}", flush=True)
                backbone = GAMSpatialRGBBackbone(
                    gam_repo_dir=str(gam_root),
                    da3_ckpt_path=str(da3_ckpt),
                    gam_policy_ckpt_path=checkpoint,
                    level=args.level,
                    output_mode=args.feature_mode,
                    spatial_grid_size=args.spatial_grid_size,
                    spatial_projection_dim=args.spatial_projection_dim,
                    spatial_projection_seed=args.seed,
                ).to(device)
                print(f"GAM load info: {backbone.encoder.gam_policy_load_info}")
                dataset = RGBDeltaDataset(data_dir, group_rows, cameras)
                group_features, group_targets, group_indices = extract_features(
                    backbone,
                    dataset,
                    device=device,
                    batch_size=args.extract_batch_size,
                )
                feature_parts.append(group_features)
                target_parts.append(group_targets)
                index_parts.append(group_indices)
                del backbone
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            features = torch.cat(feature_parts)
            targets = torch.cat(target_parts)
            indices = torch.cat(index_parts)
        proprio_mean = None
        proprio_std = None
        if args.include_proprio or args.task_language_model:
            features = F.layer_norm(features.float(), (features.shape[1],))
        if args.include_proprio:
            features, proprio_mean, proprio_std = append_proprio_features(
                features, indices, rows_by_index
            )
        language_dim = 0
        if args.task_language_model:
            features, language_dim = append_task_language_features(
                features,
                indices,
                rows_by_index,
                model_path=str(Path(args.task_language_model).expanduser().resolve()),
                device=device,
            )
        feature_dim = int(features.shape[1])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "features": features.half(),
                "targets": targets,
                "sample_indices": indices,
                "feature_dim": feature_dim,
                "manifest": str(manifest),
                "gam_policy_ckpt": str(gam_policy_ckpt),
                "gam_policy_ckpt_map": gam_policy_ckpt_map,
                "da3_ckpt": str(da3_ckpt),
                "level": args.level,
                "feature_mode": args.feature_mode,
                "spatial_grid_size": args.spatial_grid_size,
                "spatial_projection_dim": args.spatial_projection_dim,
                "cameras": list(cameras),
                "task_language_model": task_language_model,
                "language_feature_dim": language_dim,
                "modality_pre_normalized": bool(args.task_language_model or args.include_proprio),
                "include_proprio": args.include_proprio,
                "proprio_mean": proprio_mean,
                "proprio_std": proprio_std,
            },
            cache_path,
        )

    split_masks = {
        split: torch.tensor([rows_by_index[int(index)]["split"] == split for index in indices], dtype=torch.bool)
        for split in ("train", "val", "test")
    }
    scales = torch.tensor(
        [
            args.target_xy_scale,
            args.target_xy_scale,
            math.radians(args.target_yaw_scale_degrees),
        ],
        dtype=torch.float32,
    )
    head = DeltaPoseHead(feature_dim, hidden_dim=args.hidden_dim).to(device)
    gate = (
        ContinueGateHead(feature_dim, hidden_dim=args.gate_hidden_dim).to(device)
        if args.train_continue_gate
        else None
    )
    parameters = list(head.parameters()) + (list(gate.parameters()) if gate is not None else [])
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed)
    train_indices = torch.where(split_masks["train"])[0]
    gate_pos_weight = None
    if gate is not None:
        train_raw_targets = targets[train_indices]
        train_continue = (
            (torch.linalg.vector_norm(train_raw_targets[:, :2], dim=1) > args.gate_stop_xy_m)
            | (torch.abs(train_raw_targets[:, 2]) > math.radians(args.gate_stop_yaw_degrees))
        )
        continue_count = int(train_continue.sum())
        stop_count = int((~train_continue).sum())
        if continue_count == 0 or stop_count == 0:
            raise ValueError("Continue gate training requires both continue and stop samples")
        gate_pos_weight = torch.tensor(stop_count / continue_count, device=device)
        print(
            f"gate class balance: continue={continue_count} stop={stop_count} "
            f"pos_weight={float(gate_pos_weight):.6f}"
        )
    best_val = float("inf")
    best_state = None
    stale_epochs = 0
    scales_device = scales.to(device)

    for epoch in range(args.epochs):
        head.train()
        if gate is not None:
            gate.train()
        permutation = train_indices[torch.randperm(len(train_indices), generator=generator)]
        train_loss_sum = 0.0
        train_count = 0
        for start in range(0, len(permutation), args.train_batch_size):
            batch_indices = permutation[start : start + args.train_batch_size]
            batch_features = features[batch_indices].to(device)
            batch_targets = targets[batch_indices].to(device) / scales_device
            prediction = head(batch_features)
            pose_loss = F.smooth_l1_loss(prediction, batch_targets, beta=0.05)
            loss = pose_loss
            if gate is not None:
                raw_target = batch_targets * scales_device
                continue_target = (
                    (torch.linalg.vector_norm(raw_target[:, :2], dim=1) > args.gate_stop_xy_m)
                    | (torch.abs(raw_target[:, 2]) > math.radians(args.gate_stop_yaw_degrees))
                ).float()
                gate_loss = F.binary_cross_entropy_with_logits(
                    gate(batch_features), continue_target, pos_weight=gate_pos_weight
                )
                loss = loss + args.gate_loss_weight * gate_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            train_loss_sum += float(loss.detach()) * len(batch_indices)
            train_count += len(batch_indices)

        head.eval()
        if gate is not None:
            gate.eval()
        val_indices = torch.where(split_masks["val"])[0]
        with torch.no_grad():
            val_prediction = head(features[val_indices].to(device))
            val_target = targets[val_indices].to(device) / scales_device
            val_loss_tensor = F.smooth_l1_loss(val_prediction, val_target, beta=0.05)
            if gate is not None:
                val_raw_target = val_target * scales_device
                val_continue_target = (
                    (torch.linalg.vector_norm(val_raw_target[:, :2], dim=1) > args.gate_stop_xy_m)
                    | (torch.abs(val_raw_target[:, 2]) > math.radians(args.gate_stop_yaw_degrees))
                ).float()
                val_loss_tensor = val_loss_tensor + args.gate_loss_weight * F.binary_cross_entropy_with_logits(
                    gate(features[val_indices].to(device)),
                    val_continue_target,
                    pos_weight=gate_pos_weight,
                )
            val_loss = float(val_loss_tensor)
        if val_loss < best_val - 1e-7:
            best_val = val_loss
            best_state = {
                "pose_head": {
                    key: value.detach().cpu().clone() for key, value in head.state_dict().items()
                },
                "continue_gate": None
                if gate is None
                else {
                    key: value.detach().cpu().clone() for key, value in gate.state_dict().items()
                },
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        if epoch % 25 == 0 or epoch == args.epochs - 1:
            print(
                f"epoch={epoch:04d} train={train_loss_sum / max(1, train_count):.6f} "
                f"val={val_loss:.6f} best={best_val:.6f} stale={stale_epochs}",
                flush=True,
            )
        if stale_epochs >= args.patience:
            print(f"early stop at epoch {epoch}")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    head.load_state_dict(best_state["pose_head"])
    head.cpu()
    if gate is not None:
        gate.load_state_dict(best_state["continue_gate"])
        gate.cpu()
    metrics = {}
    for split in ("train", "val", "test"):
        mask = split_masks[split]
        metrics[split] = evaluate(
            head,
            features[mask],
            targets[mask],
            rows_by_index,
            indices[mask],
            scales,
            gate=gate,
            gate_stop_xy_m=args.gate_stop_xy_m,
            gate_stop_yaw_degrees=args.gate_stop_yaw_degrees,
        )
        print(split, json.dumps(metrics[split], sort_keys=True))

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "model": "gam_spatial_rgb_delta_pose",
        "feature_dim": feature_dim,
        "hidden_dim": args.hidden_dim,
        "target_scales": scales.tolist(),
        "target_frame": "current_robot",
        "cameras": list(cameras),
        "gam_root": str(gam_root),
        "da3_ckpt": str(da3_ckpt),
        "gam_policy_ckpt": str(gam_policy_ckpt),
        "gam_policy_ckpt_map": gam_policy_ckpt_map,
        "task_language_model": task_language_model,
        "language_feature_dim": language_dim,
        "modality_pre_normalized": bool(task_language_model or args.include_proprio),
        "include_proprio": args.include_proprio,
        "proprio_mean": proprio_mean,
        "proprio_std": proprio_std,
        "gam_da3_level": args.level,
        "feature_mode": args.feature_mode,
        "spatial_grid_size": args.spatial_grid_size,
        "spatial_projection_dim": args.spatial_projection_dim,
        "manifest": str(manifest),
        "feature_cache": str(cache_path),
        "seed": args.seed,
        "has_continue_gate": gate is not None,
        "gate_hidden_dim": args.gate_hidden_dim,
        "gate_stop_xy_m": args.gate_stop_xy_m,
        "gate_stop_yaw_degrees": args.gate_stop_yaw_degrees,
        "gate_continue_pos_weight": None if gate_pos_weight is None else float(gate_pos_weight),
    }
    torch.save(
        {
            "pose_head": head.state_dict(),
            **({"continue_gate": gate.state_dict()} if gate is not None else {}),
            "config": config,
            "metrics": metrics,
            "best_val_loss": best_val,
        },
        output,
    )
    output.with_suffix(".json").write_text(
        json.dumps({"checkpoint": str(output), "config": config, "metrics": metrics}, indent=2) + "\n"
    )
    print(f"saved {output}")


if __name__ == "__main__":
    main()
