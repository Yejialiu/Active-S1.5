"""Train an image pose-JEPA world model on GAM delta-pose manifests."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nwmm.gam_delta_pose import apply_robot_delta_to_world  # noqa: E402
from nwmm.pose_world_model import build_pose_world_model, jepa_pose_loss  # noqa: E402


def load_rows(manifest: Path) -> list[dict]:
    with manifest.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def wrap_angle(value: float) -> float:
    return float(math.atan2(math.sin(value), math.cos(value)))


class GAMManifestPoseJEPADataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        rows: list[dict],
        *,
        camera: str = "robot0_robotview",
        image_size: int = 224,
        top_k: int = 1,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.rows = rows
        self.camera = camera
        self.image_size = int(image_size)
        self.top_k = int(top_k)
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        image_rel = row.get("images", {}).get(self.camera, row.get("image"))
        if image_rel is None:
            raise KeyError(f"row has no image for camera {self.camera}")
        image = Image.open(self.data_dir / image_rel).convert("RGB").resize(
            (self.image_size, self.image_size)
        )
        image_array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        target_delta = np.asarray(row["target_delta_robot"], dtype=np.float32).reshape(1, 3)
        targets = np.repeat(target_delta, self.top_k, axis=0)
        weights = np.zeros(self.top_k, dtype=np.float32)
        weights[0] = 1.0
        return {
            "image": torch.from_numpy(image_array.copy()),
            "target_poses": torch.from_numpy(targets.astype(np.float32)),
            "target_weights": torch.from_numpy(weights),
            "target_delta": torch.from_numpy(target_delta[0].copy()),
            "sample_index": torch.tensor(int(row["sample_index"]), dtype=torch.long),
        }


def evaluate_model(
    model,
    loader: DataLoader,
    rows_by_index: dict[int, dict],
    *,
    device: torch.device,
    theta_weight: float,
    latent_weight: float,
) -> dict[str, float]:
    model.eval()
    pred_first = []
    pred_best = []
    targets = []
    sample_indices = []
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device).float()
            target = batch["target_delta"].to(device).float()
            poses, _, _ = model(images)
            scores = model.score_candidates(
                images,
                poses,
                theta_weight=theta_weight,
                latent_weight=latent_weight,
            )
            best = poses[torch.arange(poses.shape[0], device=device), scores.argmax(dim=1)]
            pred_first.append(poses[:, 0].detach().cpu())
            pred_best.append(best.detach().cpu())
            targets.append(target.detach().cpu())
            sample_indices.extend(int(value) for value in batch["sample_index"].tolist())
    first = torch.cat(pred_first).numpy()
    best = torch.cat(pred_best).numpy()
    target_np = torch.cat(targets).numpy()

    def delta_metrics(pred: np.ndarray, prefix: str) -> dict[str, float]:
        delta_abs = np.abs(pred - target_np)
        residual_xy = []
        residual_yaw = []
        baseline_xy = []
        baseline_yaw = []
        for pred_delta, sample_index in zip(pred, sample_indices):
            row = rows_by_index[int(sample_index)]
            current = np.asarray(row["current_world_pose"], dtype=np.float32)
            default = np.asarray(row["default_world_pose"], dtype=np.float32)
            refined = apply_robot_delta_to_world(current, pred_delta)
            residual_xy.append(float(np.linalg.norm(refined[:2] - default[:2])))
            residual_yaw.append(abs(wrap_angle(float(refined[2] - default[2]))))
            baseline_xy.append(float(np.linalg.norm(current[:2] - default[:2])))
            baseline_yaw.append(abs(wrap_angle(float(current[2] - default[2]))))
        residual_xy_np = np.asarray(residual_xy)
        residual_yaw_np = np.asarray(residual_yaw)
        baseline_xy_np = np.asarray(baseline_xy)
        baseline_yaw_np = np.asarray(baseline_yaw)
        return {
            f"{prefix}_delta_x_mae_m": float(delta_abs[:, 0].mean()),
            f"{prefix}_delta_y_mae_m": float(delta_abs[:, 1].mean()),
            f"{prefix}_delta_yaw_mae_deg": float(np.rad2deg(delta_abs[:, 2].mean())),
            f"{prefix}_baseline_xy_mean_m": float(baseline_xy_np.mean()),
            f"{prefix}_baseline_yaw_mean_deg": float(np.rad2deg(baseline_yaw_np.mean())),
            f"{prefix}_refined_xy_mean_m": float(residual_xy_np.mean()),
            f"{prefix}_refined_yaw_mean_deg": float(np.rad2deg(residual_yaw_np.mean())),
            f"{prefix}_within_5cm_10deg": float(
                np.mean((residual_xy_np <= 0.05) & (residual_yaw_np <= np.deg2rad(10.0)))
            ),
            f"{prefix}_within_10cm_20deg": float(
                np.mean((residual_xy_np <= 0.10) & (residual_yaw_np <= np.deg2rad(20.0)))
            ),
        }

    metrics = {"num_samples": int(len(target_np))}
    metrics.update(delta_metrics(first, "first"))
    metrics.update(delta_metrics(best, "best"))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--camera", default="robot0_robotview")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--image-encoder", choices=["scratch", "jepa_wm_droid", "vjepa2_ac_droid", "gam_da3"], default="vjepa2_ac_droid")
    parser.add_argument("--pretrained-model-name", default="vjepa2_ac_droid")
    parser.add_argument("--pretrained-feature-dim", type=int, default=1408)
    parser.add_argument("--freeze-pretrained-image-encoder", action="store_true")
    parser.add_argument("--jepa-hub-repo", default="facebookresearch/jepa-wms")
    parser.add_argument("--gam-repo-dir", default=None)
    parser.add_argument("--gam-da3-ckpt-path", default=None)
    parser.add_argument("--gam-da3-model-name", default="da3-giant")
    parser.add_argument("--gam-da3-level", type=int, default=3)
    parser.add_argument("--gam-policy-ckpt-path", default=None)
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--theta-weight", type=float, default=0.25)
    parser.add_argument("--latent-loss-weight", type=float, default=0.05)
    parser.add_argument("--diversity-loss-weight", type=float, default=0.02)
    parser.add_argument("--diversity-temperature", type=float, default=0.10)
    parser.add_argument("--best-pose-loss-weight", type=float, default=0.5)
    parser.add_argument("--first-pose-loss-weight", type=float, default=1.0)
    parser.add_argument("--latent-score-weight", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-eval-rows", type=int, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data_dir = Path(args.data_dir).expanduser().resolve()
    rows = load_rows(data_dir / "manifest.jsonl")
    train_rows = [row for row in rows if row.get("split") == "train" and row.get("collision_free", True)]
    eval_rows = [row for row in rows if row.get("split") != "train" and row.get("collision_free", True)]
    if not eval_rows:
        eval_rows = train_rows[: min(len(train_rows), 64)]
    if args.max_train_rows is not None:
        train_rows = train_rows[: int(args.max_train_rows)]
    if args.max_eval_rows is not None:
        eval_rows = eval_rows[: int(args.max_eval_rows)]
    rows_by_index = {int(row["sample_index"]): row for row in rows}

    train_dataset = GAMManifestPoseJEPADataset(
        data_dir,
        train_rows,
        camera=args.camera,
        image_size=args.image_size,
        top_k=args.top_k,
    )
    eval_dataset = GAMManifestPoseJEPADataset(
        data_dir,
        eval_rows,
        camera=args.camera,
        image_size=args.image_size,
        top_k=args.top_k,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {
        "input_modality": "image",
        "image_size": args.image_size,
        "num_candidates": args.num_candidates,
        "top_k": args.top_k,
        "target_frame": "robot_delta",
        "latent_dim": 256,
        "hidden_dim": 256,
        "in_channels": 3,
        "image_encoder": args.image_encoder,
        "pretrained_model_name": args.pretrained_model_name,
        "pretrained_feature_dim": args.pretrained_feature_dim,
        "freeze_pretrained_encoder": args.freeze_pretrained_image_encoder,
        "jepa_hub_repo": args.jepa_hub_repo,
        "gam_repo_dir": args.gam_repo_dir,
        "gam_da3_ckpt_path": args.gam_da3_ckpt_path,
        "gam_da3_model_name": args.gam_da3_model_name,
        "gam_da3_level": args.gam_da3_level,
        "gam_policy_ckpt_path": args.gam_policy_ckpt_path,
        "camera": args.camera,
    }
    model = build_pose_world_model(config).to(device)
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.lr,
        weight_decay=1e-4,
    )

    last_train = None
    for epoch in range(args.epochs):
        model.train()
        totals: dict[str, float] = {}
        batches = 0
        for batch in train_loader:
            image = batch["image"].to(device).float()
            target = batch["target_poses"].to(device).float()
            weights = batch["target_weights"].to(device).float()
            loss, metrics = jepa_pose_loss(
                model,
                image,
                target,
                target_weights=weights,
                theta_weight=args.theta_weight,
                latent_loss_weight=args.latent_loss_weight,
                diversity_loss_weight=args.diversity_loss_weight,
                diversity_temperature=args.diversity_temperature,
                best_pose_loss_weight=args.best_pose_loss_weight,
                first_pose_loss_weight=args.first_pose_loss_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value)
            batches += 1
        last_train = {key: value / max(batches, 1) for key, value in totals.items()}
        if epoch == 0 or epoch == args.epochs - 1 or epoch % 5 == 4:
            print(
                f"epoch={epoch:04d} "
                + " ".join(f"{key}={value:.5f}" for key, value in last_train.items()),
                flush=True,
            )

    eval_metrics = evaluate_model(
        model,
        eval_loader,
        rows_by_index,
        device=device,
        theta_weight=args.theta_weight,
        latent_weight=args.latent_score_weight,
    )
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": config,
        "train_metrics": last_train,
        "eval_metrics": eval_metrics,
        "context_encoder_info": getattr(model.context_encoder, "gam_policy_load_info", None),
        "data_dir": str(data_dir),
        "num_train_rows": len(train_rows),
        "num_eval_rows": len(eval_rows),
    }
    torch.save(checkpoint, output)
    output.with_suffix(".json").write_text(
        json.dumps({key: value for key, value in checkpoint.items() if key != "model_state_dict"}, indent=2)
    )
    print(json.dumps(eval_metrics, indent=2))
    print(f"saved {output}")


if __name__ == "__main__":
    main()
