"""Candidate-conditioned outcome critic for policy mobilization."""

from __future__ import annotations

import torch
import torch.nn as nn

from .pose_world_model import ImageContextEncoder, JepaWMSContextEncoder


def candidate_pose_features(poses):
    return torch.cat(
        [poses[..., :2], torch.cos(poses[..., 2:3]), torch.sin(poses[..., 2:3])],
        dim=-1,
    )


class CandidateSuccessCritic(nn.Module):
    """Scores candidate SE(2) poses conditioned on one context RGB image.

    The joint-success head is used for selection.  The validity, navigation,
    and manipulation-given-navigation heads are auxiliary diagnostics that
    preserve the distinct meanings of Mobi-pi sentinels and rollout outcomes.
    """

    def __init__(
        self,
        latent_dim=256,
        hidden_dim=256,
        image_encoder="scratch",
        pretrained_model_name="vjepa2_ac_droid",
        pretrained_feature_dim=1408,
        freeze_pretrained_encoder=True,
        jepa_hub_repo="facebookresearch/jepa-wms",
    ):
        super().__init__()
        self.image_encoder = image_encoder
        if image_encoder == "scratch":
            self.context_encoder = ImageContextEncoder(latent_dim=latent_dim)
        elif image_encoder in JepaWMSContextEncoder._MODEL_CONFIGS:
            model_name = pretrained_model_name
            if image_encoder != "jepa_wm_droid" and pretrained_model_name == "jepa_wm_droid":
                model_name = image_encoder
            self.context_encoder = JepaWMSContextEncoder(
                model_name=model_name,
                latent_dim=latent_dim,
                feature_dim=pretrained_feature_dim,
                freeze_encoder=freeze_pretrained_encoder,
                hub_repo=jepa_hub_repo,
            )
        else:
            raise ValueError(f"Unsupported image_encoder: {image_encoder}")
        self.pose_encoder = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(
            nn.Linear(latent_dim + 64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.heads = nn.Linear(hidden_dim, 4)

    def forward(self, images, candidate_poses):
        squeeze = candidate_poses.ndim == 2
        if squeeze:
            candidate_poses = candidate_poses[:, None, :]
        if candidate_poses.ndim != 3 or candidate_poses.shape[-1] != 3:
            raise ValueError("candidate_poses must have shape [B,3] or [B,N,3]")
        context = self.context_encoder(images)
        pose_features = self.pose_encoder(candidate_pose_features(candidate_poses))
        context = context[:, None, :].expand(-1, candidate_poses.shape[1], -1)
        logits = self.heads(self.trunk(torch.cat([context, pose_features], dim=-1)))
        output = {
            "valid_logit": logits[..., 0],
            "nav_logit": logits[..., 1],
            "manip_logit": logits[..., 2],
            "success_logit": logits[..., 3],
        }
        if squeeze:
            output = {key: value[:, 0] for key, value in output.items()}
        return output

    @torch.no_grad()
    def score(self, images, candidate_poses):
        self.eval()
        output = self(images, candidate_poses)
        return torch.sigmoid(output["success_logit"])


def build_success_critic(config):
    return CandidateSuccessCritic(
        latent_dim=int(config.get("latent_dim", 256)),
        hidden_dim=int(config.get("hidden_dim", 256)),
        image_encoder=config.get("image_encoder", "scratch"),
        pretrained_model_name=config.get("pretrained_model_name", "vjepa2_ac_droid"),
        pretrained_feature_dim=int(config.get("pretrained_feature_dim", 1408)),
        freeze_pretrained_encoder=bool(config.get("freeze_pretrained_encoder", True)),
        jepa_hub_repo=config.get("jepa_hub_repo", "facebookresearch/jepa-wms"),
    )
