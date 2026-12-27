"""Candidate scoring with GAM's native future predictor."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml


def _repo_paths(repo_dir: str | os.PathLike) -> None:
    repo = Path(repo_dir).expanduser().resolve()
    for item in (repo / "src", repo):
        if str(item) not in sys.path:
            sys.path.insert(0, str(item))
    os.environ.setdefault("DA3_ROOT", str(repo))


def base_delta_to_gam_action(delta: torch.Tensor) -> torch.Tensor:
    """Map robot-frame base delta [dx, dy, dyaw] into a 7D GAM action proxy."""
    if delta.ndim != 2 or delta.shape[-1] != 3:
        raise ValueError("delta must have shape [N,3]")
    action = delta.new_zeros(delta.shape[0], 7)
    action[:, 0] = delta[:, 0]
    action[:, 1] = delta[:, 1]
    action[:, 5] = delta[:, 2]
    return action


def base_delta_to_pose_condition(delta: torch.Tensor) -> torch.Tensor:
    """Continuous SE(2) pose token without the +/-pi yaw discontinuity."""
    if delta.ndim != 2 or delta.shape[-1] != 3:
        raise ValueError("delta must have shape [N,3]")
    dx = delta[:, 0] / 0.5
    dy = delta[:, 1] / 0.5
    yaw = delta[:, 2]
    scale = torch.sqrt(dx.square() + dy.square() + (yaw / torch.pi).square())
    return torch.stack((dx, dy, torch.sin(yaw), torch.cos(yaw), scale), dim=1)


class GAMFutureValueHead(torch.nn.Module):
    """Predict larger-is-better task progress from frozen GAM rollout features."""

    def __init__(self, input_dim: int, hidden_dim: int = 512, pose_tail_dim: int = 0) -> None:
        super().__init__()
        self.pose_tail_dim = int(pose_tail_dim)
        if self.pose_tail_dim > 0:
            latent_dim = input_dim - self.pose_tail_dim
            self.latent_net = torch.nn.Sequential(
                torch.nn.LayerNorm(latent_dim),
                torch.nn.Linear(latent_dim, hidden_dim),
                torch.nn.GELU(),
            )
            self.pose_net = torch.nn.Sequential(
                torch.nn.Linear(self.pose_tail_dim, 64),
                torch.nn.GELU(),
                torch.nn.Linear(64, 64),
                torch.nn.GELU(),
            )
            self.net = torch.nn.Sequential(
                torch.nn.Linear(hidden_dim + 64, hidden_dim // 2),
                torch.nn.GELU(),
                torch.nn.Linear(hidden_dim // 2, 1),
            )
        else:
            self.latent_net = None
            self.pose_net = None
            self.net = torch.nn.Sequential(
                torch.nn.LayerNorm(input_dim),
                torch.nn.Linear(input_dim, hidden_dim),
                torch.nn.GELU(),
                torch.nn.Linear(hidden_dim, hidden_dim // 2),
                torch.nn.GELU(),
                torch.nn.Linear(hidden_dim // 2, 1),
            )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if self.pose_tail_dim > 0:
            latent = self.latent_net(features[:, : -self.pose_tail_dim])
            pose = self.pose_net(features[:, -self.pose_tail_dim :])
            features = torch.cat((latent, pose), dim=1)
        return self.net(features).squeeze(-1)


class GAMFutureLatentScorer(torch.nn.Module):
    """Thin adapter around GAM student_da3 + future_predictor.

    This does not use the external JEPA-WM/VJEPA checkpoints. It loads the GAM
    policy checkpoint's `student_da3` and `future_predictor` modules, then scores
    candidate base deltas by running an action-conditioned future-latent rollout.
    """

    def __init__(
        self,
        repo_dir: str,
        config_path: str,
        checkpoint_path: str,
        da3_ckpt_path: str,
        image_size: int = 224,
        model_name: str = "da3-giant",
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        _repo_paths(repo_dir)
        from robot.modeling.da3_giant_encoder import DA3GiantEncoder
        from robot.modeling.future_predictor import build_future_predictor

        self.repo_dir = str(Path(repo_dir).expanduser().resolve())
        self.config_path = str(Path(config_path).expanduser().resolve())
        self.checkpoint_path = str(Path(checkpoint_path).expanduser().resolve())
        self.da3_ckpt_path = str(Path(da3_ckpt_path).expanduser().resolve())
        self.image_size = int(image_size)
        self.device_ref = torch.device(device)
        cfg = yaml.safe_load(Path(self.config_path).read_text())
        ckpt = torch.load(self.checkpoint_path, map_location="cpu")
        stage_cfg = cfg.get("stage_1", {})
        pred_cfg = cfg.get("predictor", {})
        action_cfg = cfg.get("action_head", {})
        proprio_cfg = cfg.get("proprioception", {})
        da3_cfg = cfg.get("da3_finetune", {})

        self.student_da3 = DA3GiantEncoder(
            ckpt_path=self.da3_ckpt_path,
            model_name=model_name,
            encoder_input_size=int(stage_cfg.get("encoder_input_size", self.image_size)),
            freeze_backbone=True,
            n_action_steps=int(da3_cfg.get("n_action_steps", 1)),
            views_per_timestep=int(da3_cfg.get("n_views", 1)),
            action_input_rate=float(da3_cfg.get("action_input_rate", 0.4)),
            action_steps_per_token=int(action_cfg.get("chunk_size", 8)),
            use_temporal_embed=bool(da3_cfg.get("use_temporal_embed", False)),
        )
        student_load = self.student_da3.load_state_dict(
            {k.replace("_orig_mod.", ""): v for k, v in ckpt["student_da3"].items()},
            strict=False,
        )
        predictor_build_cfg = {
            "type": "gam",
            "d_da3": int(self.student_da3.embed_dim),
            "d_model": int(pred_cfg.get("d_model", 1024)),
            "depth": int(pred_cfg.get("depth", 12)),
            "num_heads": int(pred_cfg.get("num_heads", 16)),
            "ffn_ratio": float(pred_cfg.get("ffn_ratio", 4.0)),
            "dropout": float(pred_cfg.get("dropout", 0.0)),
            "num_patches_per_view": int(pred_cfg.get("num_patches_per_view", self.student_da3.num_patches)),
            "use_language": bool(pred_cfg.get("use_language", True)),
            "language_dim": int(pred_cfg.get("language_dim", 768)),
            "language_len": int(pred_cfg.get("language_len", 77)),
            "proprio_dim": int(proprio_cfg.get("proprio_dim", 7)),
            "action_dim": int(action_cfg.get("n_dims", 7)),
            "action_chunk_size": int(action_cfg.get("chunk_size", 8)),
            "pose_condition_dim": 5,
            "num_register_tokens": int(pred_cfg.get("num_register_tokens", 0)),
            "sigreg_proj_dim": int(pred_cfg.get("sigreg_proj_dim", 256)),
            "sigreg_pool_mode": str(pred_cfg.get("sigreg_pool_mode", "cls")),
            "condition_mode": str(pred_cfg.get("condition_mode", "concat")),
            "input_proj_norm": str(pred_cfg.get("input_proj_norm", "ln")),
            "gradient_checkpointing": False,
        }
        self.future_predictor = build_future_predictor(predictor_build_cfg)
        predictor_load = self.future_predictor.load_state_dict(
            {k.replace("_orig_mod.", ""): v for k, v in ckpt["future_predictor"].items()},
            strict=False,
        )
        self.action_chunk_size = int(action_cfg.get("chunk_size", 8))
        self.action_steps_per_token = max(1, int(self.action_chunk_size))
        self.load_info = {
            "student_missing": list(student_load.missing_keys),
            "student_unexpected": list(student_load.unexpected_keys),
            "future_missing": list(predictor_load.missing_keys),
            "future_unexpected": list(predictor_load.unexpected_keys),
            "checkpoint_has_future_predictor": "future_predictor" in ckpt,
        }
        self.value_head: GAMFutureValueHead | None = None
        self.text_conditioner = None
        self.text_config = {
            "encoder_type": str(pred_cfg.get("language_encoder_type", "t5")),
            "clip_model": str(pred_cfg.get("clip_model", "openai/clip-vit-large-patch14")),
            "t5_model": str(pred_cfg.get("t5_model", "google-t5/t5-base")),
            "proj_dim": int(pred_cfg.get("language_dim", 768)),
        }
        self.eval()

    def enable_text_conditioner(self) -> None:
        if self.text_conditioner is not None:
            return
        from robot.modeling.conditioning import TextConditioner
        self.text_conditioner = TextConditioner(**self.text_config).to(
            next(self.future_predictor.parameters()).device
        ).eval()
        self.text_conditioner.set_token_cache(enabled=True, max_entries=256, cache_device="cpu")

    @torch.no_grad()
    def encode_prompts(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        self.enable_text_conditioner()
        tokens = self.text_conditioner.encode_tokens(
            prompts, pad_to=int(self.future_predictor.language_len)
        )
        return tokens["last_hidden_state"], tokens["attention_mask"]

    def load_value_head(self, checkpoint_path: str | os.PathLike) -> dict:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        config = checkpoint["config"]
        head = GAMFutureValueHead(
            input_dim=int(config["input_dim"]),
            hidden_dim=int(config.get("hidden_dim", 512)),
            pose_tail_dim=int(config.get("pose_tail_dim", 0)),
        )
        head.load_state_dict(checkpoint["model_state_dict"])
        self.value_head = head.to(next(self.future_predictor.parameters()).device).eval()
        return config

    def load_finetuned_future_predictor(self, checkpoint_path: str | os.PathLike) -> dict:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        load = self.future_predictor.load_state_dict(checkpoint["model_state_dict"], strict=False)
        if load.unexpected_keys:
            raise ValueError(f"unexpected fine-tuned predictor keys: {load.unexpected_keys}")
        return checkpoint.get("config", {})

    def encode_current(self, images: torch.Tensor, *, num_views: int) -> torch.Tensor:
        if images.dtype != torch.float32:
            images = images.float()
        if images.max() > 2.0:
            images = images / 255.0
        if images.ndim != 5:
            raise ValueError("images must have shape [B,V,3,H,W]")
        b, v = images.shape[:2]
        if v != int(num_views):
            raise ValueError(f"expected {num_views} views, got {v}")
        flat = images.reshape(b * v, *images.shape[2:])
        if flat.shape[-2:] != (self.image_size, self.image_size):
            flat = F.interpolate(flat, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        norm = self.student_da3.normalize_images(flat).reshape(b, v, 3, self.image_size, self.image_size)
        shallow = self.student_da3.encode_shallow_visual_slots(norm, T=1, V=v)
        return shallow["visual_tokens"]

    @torch.no_grad()
    def rollout_features(
        self,
        images: torch.Tensor,
        candidate_deltas: torch.Tensor,
        proprio: torch.Tensor | None = None,
        prompts: list[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pooled GAM rollout features and latent-change magnitude.

        images: [1,V,3,H,W], candidate_deltas: [N,3].
        """
        if images.shape[0] != 1:
            raise ValueError("GAM future scorer currently expects batch size 1")
        device = next(self.future_predictor.parameters()).device
        images = images.to(device)
        candidate_deltas = candidate_deltas.to(device).float()
        n = candidate_deltas.shape[0]
        v = int(images.shape[1])
        visual = self.encode_current(images, num_views=v)
        visual = visual.expand(n, -1, -1, -1, -1).contiguous()
        action_hist = torch.zeros(
            n, 1, self.action_steps_per_token, 7, device=device, dtype=candidate_deltas.dtype
        )
        pose_condition = base_delta_to_pose_condition(candidate_deltas)[:, None, :]
        if proprio is None:
            proprio_now = torch.zeros(n, 7, device=device, dtype=visual.dtype)
            proprio_hist = proprio_now[:, None, :]
        else:
            proprio_now = proprio.to(device).float().reshape(1, 7).expand(n, -1).contiguous()
            proprio_hist = proprio_now[:, None, :]
        lang_feats = None
        lang_mask = None
        if prompts is not None:
            if len(prompts) == 1:
                prompts = prompts * n
            if len(prompts) != n:
                raise ValueError(f"expected 1 or {n} prompts, got {len(prompts)}")
            lang_feats, lang_mask = self.encode_prompts(prompts)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = self.future_predictor(
                past_visual_tokens=visual,
                proprio=proprio_now,
                proprio_history=proprio_hist,
                past_action_history=action_hist,
                pose_condition=pose_condition,
                lang_feats=lang_feats,
                lang_padding_mask=lang_mask,
            )
        future = pred["predicted_next_visual_tokens"].float()
        current = visual.float()
        current = current.expand_as(future)
        diff = future - current
        reduce_dims = tuple(range(1, future.ndim - 1))
        current_pool = current.mean(dim=reduce_dims)
        future_pool = future.mean(dim=reduce_dims)
        diff_energy = diff.square().mean(dim=reduce_dims).sqrt()
        latent_motion = torch.linalg.vector_norm(diff.flatten(1), dim=1)
        features = torch.cat(
            [current_pool, future_pool, diff_energy, candidate_deltas, latent_motion[:, None]],
            dim=1,
        )
        return features, latent_motion

    @torch.no_grad()
    def score(
        self,
        images: torch.Tensor,
        candidate_deltas: torch.Tensor,
        proprio: torch.Tensor | None = None,
        prompts: list[str] | None = None,
        score_mode: str = "latent_change",
        hybrid_progress_weight: float = 0.5,
        value_fallback_margin: float = 0.01,
    ) -> torch.Tensor:
        """Return larger-is-better scores for candidates."""
        features, latent_motion = self.rollout_features(images, candidate_deltas, proprio, prompts)
        if score_mode == "latent_change":
            # Backward-compatible diagnostic score. This favors no-op actions.
            return -latent_motion
        if score_mode == "progress":
            # Progress proxy: prefer candidates that induce a meaningful predicted
            # world change. This removes the pathological zero-motion optimum;
            # a learned goal/value head should replace this proxy for final use.
            return latent_motion
        if score_mode == "value":
            if self.value_head is None:
                raise RuntimeError("score_mode=value requires a loaded GAM future value head")
            return self.value_head(features.float())
        if score_mode == "hybrid":
            if self.value_head is None:
                raise RuntimeError("score_mode=hybrid requires a loaded GAM future value head")
            value = self.value_head(features.float())
            value = (value - value.mean()) / value.std(unbiased=False).clamp_min(1e-6)
            progress = (latent_motion - latent_motion.mean()) / latent_motion.std(
                unbiased=False
            ).clamp_min(1e-6)
            return value + float(hybrid_progress_weight) * progress
        if score_mode == "value_fallback":
            if self.value_head is None:
                raise RuntimeError("score_mode=value_fallback requires a loaded GAM future value head")
            value = self.value_head(features.float())
            best = int(torch.argmax(value))
            margin = value[best] - value[0]
            if best == 0 or float(margin) < float(value_fallback_margin):
                return latent_motion
            return value
        raise ValueError(f"unknown score_mode: {score_mode}")
