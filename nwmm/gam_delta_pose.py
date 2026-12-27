"""GAM spatial-backbone regressor for one-step robot-frame SE(2) correction."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nwmm.pose_world_model import GAMDA3ContextEncoder


def wrap_angle(value: float | np.ndarray) -> float | np.ndarray:
    return np.arctan2(np.sin(value), np.cos(value))


def world_target_to_robot_delta(
    current_world_pose: np.ndarray,
    target_world_pose: np.ndarray,
) -> np.ndarray:
    """Express world-frame target minus current pose in current robot axes."""
    current = np.asarray(current_world_pose, dtype=np.float64).reshape(3)
    target = np.asarray(target_world_pose, dtype=np.float64).reshape(3)
    world_delta = target[:2] - current[:2]
    c = math.cos(float(current[2]))
    s = math.sin(float(current[2]))
    robot_xy = np.asarray(
        [c * world_delta[0] + s * world_delta[1], -s * world_delta[0] + c * world_delta[1]],
        dtype=np.float64,
    )
    return np.asarray(
        [robot_xy[0], robot_xy[1], wrap_angle(target[2] - current[2])],
        dtype=np.float32,
    )


def apply_robot_delta_to_world(
    current_world_pose: np.ndarray,
    robot_delta: np.ndarray,
) -> np.ndarray:
    """Apply a robot-frame SE(2) delta and return the resulting world pose."""
    current = np.asarray(current_world_pose, dtype=np.float64).reshape(3)
    delta = np.asarray(robot_delta, dtype=np.float64).reshape(3)
    c = math.cos(float(current[2]))
    s = math.sin(float(current[2]))
    world_xy = current[:2] + np.asarray(
        [c * delta[0] - s * delta[1], s * delta[0] + c * delta[1]],
        dtype=np.float64,
    )
    return np.asarray(
        [world_xy[0], world_xy[1], wrap_angle(current[2] + delta[2])],
        dtype=np.float32,
    )


class DeltaPoseHead(nn.Module):
    """Predict one normalized robot-frame dx, dy, dyaw correction."""

    def __init__(self, input_dim: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(int(input_dim)),
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 3),
            nn.Tanh(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class ContinueGateHead(nn.Module):
    """Predict whether another closed-loop base-pose correction is required."""

    def __init__(self, input_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(int(input_dim)),
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


class GAMSpatialRGBBackbone(nn.Module):
    """Raw pooled DA3 features initialized from the official spatial GAM ckpt."""

    def __init__(
        self,
        *,
        gam_repo_dir: str,
        da3_ckpt_path: str,
        gam_policy_ckpt_path: str,
        level: int = 3,
        output_mode: str = "pooled",
        spatial_grid_size: int = 4,
        spatial_projection_dim: int = 128,
        spatial_projection_seed: int = 20260726,
    ) -> None:
        super().__init__()
        self.encoder = GAMDA3ContextEncoder(
            latent_dim=256,
            feature_dim=3072,
            freeze_encoder=True,
            repo_dir=gam_repo_dir,
            ckpt_path=da3_ckpt_path,
            image_size=224,
            level=level,
            gam_policy_ckpt_path=gam_policy_ckpt_path,
        )
        self.output_mode = str(output_mode)
        self.spatial_grid_size = int(spatial_grid_size)
        self.spatial_projection_dim = int(spatial_projection_dim)
        # DA3-Giant concatenates local and global tokens (cat_token=True), so
        # encode_single returns hidden_size rather than the transformer width.
        token_dim = int(self.encoder.da3.hidden_size)
        if self.output_mode == "pooled":
            self.feature_dim = token_dim
            self.register_buffer("spatial_projection", None)
        elif self.output_mode == "spatial_grid":
            generator = torch.Generator(device="cpu").manual_seed(int(spatial_projection_seed))
            projection = torch.randn(
                token_dim,
                self.spatial_projection_dim,
                generator=generator,
                dtype=torch.float32,
            ) / math.sqrt(float(self.spatial_projection_dim))
            self.register_buffer("spatial_projection", projection, persistent=True)
            self.feature_dim = self.spatial_grid_size**2 * self.spatial_projection_dim
        else:
            raise ValueError(f"Unsupported GAM RGB backbone output_mode: {self.output_mode}")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if self.output_mode == "pooled":
                return self.encoder._encode_visual(images)
            if images.dtype != torch.float32:
                images = images.float()
            if images.max() > 2.0:
                images = images / 255.0
            if images.shape[-2:] != (self.encoder.image_size, self.encoder.image_size):
                images = F.interpolate(
                    images,
                    size=(self.encoder.image_size, self.encoder.image_size),
                    mode="bilinear",
                    align_corners=False,
                )
            normalized = self.encoder.da3.normalize_images(images)
            patches, _ = self.encoder.da3.encode_single(
                normalized,
                level=self.encoder.level,
                return_cls=True,
            )
            batch, num_patches, channels = patches.shape
            side = int(round(math.sqrt(num_patches)))
            if side * side != num_patches:
                raise ValueError(f"Expected square DA3 patch grid, got {num_patches} patches")
            grid = patches.transpose(1, 2).reshape(batch, channels, side, side)
            grid = F.adaptive_avg_pool2d(
                grid,
                (self.spatial_grid_size, self.spatial_grid_size),
            )
            tokens = grid.flatten(2).transpose(1, 2)
            projected = torch.matmul(tokens.float(), self.spatial_projection.float())
            return projected.flatten(1)


def load_delta_pose_checkpoint(path: str | Path, device: torch.device) -> tuple[DeltaPoseHead, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = dict(checkpoint["config"])
    head = DeltaPoseHead(
        input_dim=int(config["feature_dim"]),
        hidden_dim=int(config.get("hidden_dim", 512)),
    )
    head.load_state_dict(checkpoint["pose_head"])
    head.to(device).eval()
    return head, checkpoint


def load_continue_gate_checkpoint(
    checkpoint: dict[str, Any], device: torch.device
) -> ContinueGateHead:
    if "continue_gate" not in checkpoint:
        raise KeyError("Checkpoint does not contain a trained continue_gate")
    config = checkpoint["config"]
    gate = ContinueGateHead(
        input_dim=int(config["feature_dim"]),
        hidden_dim=int(config.get("gate_hidden_dim", 128)),
    )
    gate.load_state_dict(checkpoint["continue_gate"])
    return gate.to(device).eval()
