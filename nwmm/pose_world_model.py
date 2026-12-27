import math
import os
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F


def wrap_angle_torch(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


class PointCloudContextEncoder(nn.Module):
    def __init__(self, in_dim=6, hidden_dim=256, latent_dim=256):
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.ReLU(inplace=True),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, point_cloud):
        feat = self.point_mlp(point_cloud)
        pooled_max = feat.max(dim=1).values
        pooled_mean = feat.mean(dim=1)
        return self.out(torch.cat([pooled_max, pooled_mean], dim=-1))


class ImageContextEncoder(nn.Module):
    def __init__(self, in_channels=3, latent_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.out = nn.Linear(256, latent_dim)

    def forward(self, images):
        if images.dtype != torch.float32:
            images = images.float()
        if images.max() > 2.0:
            images = images / 255.0
        if images.ndim != 4:
            raise ValueError("Image world model expects [B, C, H, W] input.")
        return self.out(self.net(images).flatten(1))


class JepaWMSContextEncoder(nn.Module):
    """Context encoder backed by Meta/FAIR JEPA-WMs torch hub models."""

    _MODEL_CONFIGS = {
        "jepa_wm_droid": (
            "configs/evals/simu_env_planning/droid/jepa-wm/droid_L2_cem_sourcedset_H3_nas3_maxnorm01_ctxt2_gH3_r256_alpha0_ep64_decode.yaml",
            "jepa_wm_droid",
        ),
        "vjepa2_ac_droid": (
            "configs/evals/simu_env_planning/droid/vj2ac/droid_L2_cem_sourcedset_H3_nas3_maxnorm01_ctxt2_gH3_r256_alpha0_ep64_decode.yaml",
            "vjepa2_ac_droid",
        ),
    }
    _MODEL_URLS = {
        "jepa_wm_droid": "https://dl.fbaipublicfiles.com/jepa-wms/droid_jepa-wm_noprop.pth.tar",
        "vjepa2_ac_droid": "https://dl.fbaipublicfiles.com/jepa-wms/droid_vj2ac_noprop.pth.tar",
    }
    _MODEL_FEATURE_DIMS = {
        "jepa_wm_droid": 1024,
        "vjepa2_ac_droid": 1408,
    }

    def __init__(
        self,
        model_name="jepa_wm_droid",
        latent_dim=256,
        feature_dim=1024,
        freeze_encoder=False,
        hub_repo="facebookresearch/jepa-wms",
    ):
        super().__init__()
        self.model_name = model_name
        self.freeze_encoder = bool(freeze_encoder)
        try:
            self.jepa_model, self.preprocessor = self._load_jepa_wm_direct(
                hub_repo=hub_repo,
                model_name=model_name,
                device="cpu",
            )
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Loading facebook/jepa-wms requires its Python dependencies. "
                f"Missing package: {exc.name}. Install it in the active env, e.g. "
                f"`/home/yjliu/miniconda3/envs/mobipi/bin/pip install {exc.name}`."
            ) from exc
        feature_dim = self._MODEL_FEATURE_DIMS.get(model_name, feature_dim)
        self.out = nn.Sequential(
            nn.Linear(feature_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU(inplace=True),
        )
        if self.freeze_encoder:
            for param in self.jepa_model.parameters():
                param.requires_grad_(False)

    @classmethod
    def _load_repo_dir(cls, hub_repo):
        hub_dir = torch.hub.get_dir()
        owner, repo = hub_repo.split("/", 1)
        repo_dir = os.path.join(hub_dir, f"{owner}_{repo}_main")
        if os.path.isdir(repo_dir):
            return repo_dir
        return torch.hub._get_cache_or_reload(
            hub_repo,
            force_reload=False,
            trust_repo=True,
            calling_fn="load",
            verbose=True,
            skip_validation=False,
        )

    @classmethod
    def _checkpoint_path(cls, model_name):
        if model_name == "vjepa2_ac_droid":
            return cls._MODEL_URLS[model_name]
        try:
            from huggingface_hub import hf_hub_download

            return hf_hub_download(
                repo_id="facebook/jepa-wms",
                filename=f"{model_name}.pth.tar",
            )
        except Exception:
            return cls._MODEL_URLS[model_name]

    @classmethod
    def _load_jepa_wm_direct(cls, hub_repo, model_name, device):
        import yaml

        if model_name not in cls._MODEL_CONFIGS:
            raise ValueError(
                f"Unsupported JEPA-WM model {model_name}. "
                f"Supported: {sorted(cls._MODEL_CONFIGS)}"
            )

        repo_dir = cls._load_repo_dir(hub_repo)
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        os.environ.setdefault("JEPAWM_HOME", os.path.expanduser("~"))
        default_ckpt_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "vendor", "pretrained")
        )
        os.environ.setdefault("JEPAWM_OSSCKPT", default_ckpt_root)
        if model_name == "jepa_wm_droid":
            cls._check_dinov3_assets()
        if "torch.nn.attention" not in sys.modules and hasattr(
            torch.backends.cuda, "sdp_kernel"
        ):
            attention_mod = types.ModuleType("torch.nn.attention")
            class SDPBackendCompat:
                MATH = torch.backends.cuda.SDPBackend.MATH
                FLASH_ATTENTION = torch.backends.cuda.SDPBackend.FLASH_ATTENTION
                EFFICIENT_ATTENTION = torch.backends.cuda.SDPBackend.EFFICIENT_ATTENTION
                CUDNN_ATTENTION = torch.backends.cuda.SDPBackend.EFFICIENT_ATTENTION

            attention_mod.SDPBackend = SDPBackendCompat
            attention_mod.sdpa_kernel = torch.backends.cuda.sdp_kernel
            sys.modules["torch.nn.attention"] = attention_mod

        from app.plan_common.datasets import get_data_stats
        from app.plan_common.datasets.preprocessor import Preprocessor
        from app.plan_common.datasets.transforms import (
            make_inverse_transforms,
            make_transforms,
        )
        from evals.simu_env_planning.eval import init_module
        from src.utils.yaml_utils import expand_env_vars

        config_rel_path, weight_key = cls._MODEL_CONFIGS[model_name]
        config_path = os.path.join(repo_dir, config_rel_path)
        with open(config_path, "r") as f:
            args_eval = expand_env_vars(yaml.safe_load(f))

        model_kwargs = args_eval["model_kwargs"]
        cfgs_data = model_kwargs.get("data", {})
        cfgs_data_aug = model_kwargs.get("data_aug", {})
        wrapper_kwargs = model_kwargs.get("wrapper_kwargs", {})
        pretrain_kwargs = model_kwargs.get("pretrain_kwargs", {})
        module_name = model_kwargs.get("module_name")

        data_stats = get_data_stats("droid")
        transform = make_transforms(
            img_size=cfgs_data.get("img_size", 256),
            normalize=cfgs_data_aug.get(
                "normalize",
                [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]],
            ),
            random_horizontal_flip=False,
            random_resize_aspect_ratio=(1.0, 1.0),
            random_resize_scale=(1.0, 1.0),
            reprob=0.0,
            auto_augment=False,
            motion_shift=False,
        )
        inverse_transform = make_inverse_transforms(
            img_size=cfgs_data.get("img_size", 256),
            **cfgs_data_aug,
        )
        preprocessor = Preprocessor(
            action_mean=torch.tensor(data_stats["action_mean"]),
            action_std=torch.tensor(data_stats["action_std"]),
            state_mean=torch.tensor(data_stats["state_mean"]),
            state_std=torch.tensor(data_stats["state_std"]),
            proprio_mean=torch.tensor(data_stats["proprio_mean"]),
            proprio_std=torch.tensor(data_stats["proprio_std"]),
            transform=transform,
            inverse_transform=inverse_transform,
        )

        model = init_module(
            folder=args_eval.get("folder", None),
            checkpoint=cls._checkpoint_path(weight_key),
            module_name=module_name,
            model_kwargs=pretrain_kwargs,
            wrapper_kwargs=wrapper_kwargs,
            cfgs_data=cfgs_data,
            device=torch.device(device),
            action_dim=data_stats["action_dim"],
            proprio_dim=data_stats["proprio_dim"],
            preprocessor=preprocessor,
        )
        return model, preprocessor

    @staticmethod
    def _check_dinov3_assets():
        dinov3_repo = os.path.join(
            os.environ.get("JEPAWM_HOME", os.path.expanduser("~")),
            "dinov3",
        )
        if not os.path.exists(os.path.join(dinov3_repo, "hubconf.py")):
            raise FileNotFoundError(
                "jepa_wm_droid requires the official DINOv3 repo. "
                f"Expected {dinov3_repo}. Clone it with "
                "`git clone https://github.com/facebookresearch/dinov3.git "
                f"{dinov3_repo}`."
            )
        ckpt_root = os.environ["JEPAWM_OSSCKPT"]
        weight_path = os.path.join(
            ckpt_root,
            "dinov3",
            "dinov3_vitl16_pretrain_lvd1689m-7c1da9a5.pth",
        )
        if not os.path.exists(weight_path) or os.path.getsize(weight_path) == 0:
            raise FileNotFoundError(
                "jepa_wm_droid requires gated DINOv3 ViT-L/16 weights. "
                f"Expected non-empty file at {weight_path}. "
                "JEPA-WM currently expects the raw PyTorch .pth file name "
                "`dinov3_vitl16_pretrain_lvd1689m-7c1da9a5.pth`; the public "
                "Transformers safetensors file is not enough for this DINO hub "
                "path. After accepting the gated DINOv3 terms, run "
                "`python scripts/prepare_dinov3_vitl16.py --source-file /path/to/raw.pth` "
                "or `python scripts/prepare_dinov3_vitl16.py --url <Meta emailed .pth URL>`, "
                "or set `JEPAWM_OSSCKPT` to a directory containing the same `dinov3/` subpath."
            )

    def _encode_visual(self, images):
        if images.dtype != torch.float32:
            images = images.float()
        if images.max() > 2.0:
            images = images / 255.0
        if images.ndim != 4:
            raise ValueError("JEPA-WM image encoder expects [B, C, H, W] input.")

        wm = self.jepa_model.model
        b = images.shape[0]
        t = 1
        visual = images.unsqueeze(1)
        visual = self.preprocessor.transform(visual)

        if wm.batchify_video:
            visual = visual.reshape(b * t, *visual.shape[2:])
        if wm.dup_image:
            if wm.batchify_video:
                visual = visual.unsqueeze(2).repeat(1, 1, 2, 1, 1)
            else:
                visual = visual.repeat_interleave(2, dim=1)
        elif wm.enc_type == "vjepa":
            visual = visual.repeat(1, wm.tubelet_size_enc, 1, 1, 1)

        if wm.enc_type == "dino":
            visual_embs = wm.encoder(visual)
            visual_embs = visual_embs.reshape(b, t, 1, wm.grid_size, wm.grid_size, -1)
        elif wm.enc_type == "vjepa":
            if not wm.batchify_video:
                visual = visual.permute(0, 2, 1, 3, 4)
            visual_embs = wm.encoder(visual)
            if wm.batchify_video:
                visual_embs = visual_embs.reshape(b, t, 1, wm.grid_size, wm.grid_size, -1)
            else:
                visual_embs = visual_embs.reshape(b, t, 1, wm.grid_size, wm.grid_size, -1)
        else:
            raise ValueError(f"Unsupported JEPA-WM encoder type: {wm.enc_type}")

        if wm.normalize_reps:
            visual_embs = F.layer_norm(visual_embs, (visual_embs.size(-1),))
        return visual_embs.mean(dim=(1, 2, 3, 4))

    def forward(self, images):
        with torch.set_grad_enabled(self.training and not self.freeze_encoder):
            features = self._encode_visual(images)
        return self.out(features)


class GAMDA3ContextEncoder(nn.Module):
    """Context encoder backed by GAM's DA3 geometric backbone.

    GAM is released as a LIBERO manipulation policy, but its DA3-Giant backbone
    is a reusable geometric visual encoder. This adapter exposes that backbone
    through the same latent interface used by the pose world model.
    """

    def __init__(
        self,
        latent_dim=256,
        feature_dim=1536,
        freeze_encoder=True,
        repo_dir=None,
        ckpt_path=None,
        model_name="da3-giant",
        image_size=224,
        level=3,
        gam_policy_ckpt_path=None,
    ):
        super().__init__()
        self.freeze_encoder = bool(freeze_encoder)
        self.image_size = int(image_size)
        self.level = int(level)
        self.repo_dir = repo_dir or os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "vendor", "Geometric-Action-Model")
        )
        if self.repo_dir not in sys.path:
            sys.path.insert(0, os.path.join(self.repo_dir, "src"))
            sys.path.insert(0, self.repo_dir)
        os.environ.setdefault("DA3_ROOT", self.repo_dir)
        ckpt_path = ckpt_path or os.environ.get(
            "DA3_BASE_CKPT",
            os.path.join(self.repo_dir, "checkpoints", "track4world_da3.pth"),
        )
        da3_src = os.path.join(self.repo_dir, "src", "Depth-Anything-3", "src")
        if not os.path.isdir(da3_src):
            raise FileNotFoundError(
                "GAM DA3 encoder requires Depth-Anything-3 sources. "
                f"Expected {da3_src}. Run "
                "`cd vendor/Geometric-Action-Model && bash scripts/setup_sources.sh`."
            )
        if not os.path.exists(ckpt_path) or os.path.getsize(ckpt_path) == 0:
            raise FileNotFoundError(
                "GAM DA3 encoder requires the Track4World/DA3 base checkpoint. "
                f"Expected {ckpt_path}. Download with "
                "`hf download SeonghuJeon/3da-libero-training-assets --repo-type dataset "
                "--local-dir vendor/Geometric-Action-Model` or set DA3_BASE_CKPT."
            )

        from robot.modeling.da3_giant_encoder import DA3GiantEncoder

        self.da3 = DA3GiantEncoder(
            ckpt_path=ckpt_path,
            model_name=model_name,
            encoder_input_size=self.image_size,
            freeze_backbone=self.freeze_encoder,
        )
        self.gam_policy_ckpt_path = gam_policy_ckpt_path
        self.gam_policy_load_info = None
        if gam_policy_ckpt_path:
            if not os.path.exists(gam_policy_ckpt_path):
                raise FileNotFoundError(
                    f"GAM policy checkpoint does not exist: {gam_policy_ckpt_path}"
                )
            policy_ckpt = torch.load(
                gam_policy_ckpt_path,
                map_location="cpu",
                weights_only=False,
            )
            if "student_da3" not in policy_ckpt:
                raise KeyError(
                    f"{gam_policy_ckpt_path} does not contain student_da3 weights."
                )
            state = {
                key.replace("_orig_mod.", ""): value
                for key, value in policy_ckpt["student_da3"].items()
            }
            current_state = self.da3.state_dict()
            mismatched_keys = {
                key: {
                    "checkpoint": list(value.shape),
                    "model": list(current_state[key].shape),
                }
                for key, value in state.items()
                if key in current_state and tuple(value.shape) != tuple(current_state[key].shape)
            }
            compatible_state = {
                key: value
                for key, value in state.items()
                if key not in mismatched_keys
            }
            load_info = self.da3.load_state_dict(compatible_state, strict=False)
            self.gam_policy_load_info = {
                "missing_keys": list(load_info.missing_keys),
                "unexpected_keys": list(load_info.unexpected_keys),
                "mismatched_keys": mismatched_keys,
            }
            del state, compatible_state, current_state, policy_ckpt
        self.out = nn.Sequential(
            nn.Linear(int(feature_dim), latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU(inplace=True),
        )
        if self.freeze_encoder:
            for param in self.da3.parameters():
                param.requires_grad_(False)

    def _encode_visual(self, images):
        if images.dtype != torch.float32:
            images = images.float()
        if images.max() > 2.0:
            images = images / 255.0
        if images.ndim != 4:
            raise ValueError("GAM DA3 image encoder expects [B, C, H, W] input.")
        if images.shape[-2:] != (self.image_size, self.image_size):
            images = F.interpolate(
                images,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        images = self.da3.normalize_images(images)
        patches, cls_token = self.da3.encode_single(
            images,
            level=self.level,
            return_cls=True,
        )
        patch_feat = patches.mean(dim=1)
        if cls_token.shape[-1] == patch_feat.shape[-1]:
            return 0.5 * (patch_feat + cls_token)
        return patch_feat

    def forward(self, images):
        with torch.set_grad_enabled(self.training and not self.freeze_encoder):
            features = self._encode_visual(images)
        return self.out(features)


class PoseTargetEncoder(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, latent_dim),
        )

    def forward(self, poses):
        pose_feat = torch.cat(
            [poses[..., :2], torch.cos(poses[..., 2:3]), torch.sin(poses[..., 2:3])],
            dim=-1,
        )
        return self.net(pose_feat)


class PoseJEPAWorldModel(nn.Module):
    """Lightweight JEPA-style local world model for base-pose proposals.

    The context encoder embeds a local RGB-D point cloud. The predictor maps the
    context latent to multiple candidate base poses and latent target embeddings.
    A target encoder embeds high-score pose targets for JEPA-style latent loss.
    """

    def __init__(self, num_candidates=32, latent_dim=256, hidden_dim=256):
        super().__init__()
        self.num_candidates = int(num_candidates)
        self.context_encoder = PointCloudContextEncoder(
            in_dim=6, hidden_dim=hidden_dim, latent_dim=latent_dim
        )
        self.target_encoder = PoseTargetEncoder(latent_dim=latent_dim)
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.pose_head = nn.Linear(hidden_dim, self.num_candidates * 3)
        self.latent_head = nn.Linear(hidden_dim, self.num_candidates * latent_dim)
        self.latent_dim = latent_dim

    def forward(self, point_cloud):
        context = self.context_encoder(point_cloud)
        hidden = self.predictor(context)
        poses = self.pose_head(hidden).view(-1, self.num_candidates, 3)
        target_latents = self.latent_head(hidden).view(
            -1, self.num_candidates, self.latent_dim
        )
        return poses, target_latents, context

    @torch.no_grad()
    def propose(self, point_cloud):
        self.eval()
        poses, _, _ = self.forward(point_cloud)
        return poses

    @torch.no_grad()
    def score_candidates(self, wm_input, candidate_poses, theta_weight=0.25, latent_weight=0.05):
        """Score candidate poses against the JEPA-predicted pose/world latent set.

        The model predicts a set of plausible target poses and target latents
        from the current world observation. Candidate pose inputs are embedded
        by the same target encoder used by the JEPA loss, then scored by their
        closest pose+latent match. Larger scores are better.
        """
        self.eval()
        pred_poses, pred_latents, _ = self.forward(wm_input)
        squeeze = candidate_poses.ndim == 2
        if squeeze:
            candidate_poses = candidate_poses[None]
        if candidate_poses.ndim != 3 or candidate_poses.shape[-1] != 3:
            raise ValueError("candidate_poses must have shape [N,3] or [B,N,3]")
        if candidate_poses.shape[0] == 1 and pred_poses.shape[0] > 1:
            candidate_poses = candidate_poses.expand(pred_poses.shape[0], -1, -1)
        if candidate_poses.shape[0] != pred_poses.shape[0]:
            raise ValueError("candidate batch size must match world-model input batch size")
        pose_dist = pose_pairwise_distance(candidate_poses, pred_poses, theta_weight=theta_weight)
        candidate_latents = self.target_encoder(candidate_poses)
        latent_dist = torch.cdist(candidate_latents, pred_latents, p=2)
        score = -(pose_dist + float(latent_weight) * latent_dist).min(dim=2).values
        return score[0] if squeeze else score


class ImagePoseJEPAWorldModel(PoseJEPAWorldModel):
    """RGB-image variant of the pose JEPA world model.

    This keeps the same pose/latent heads as the point-cloud model but replaces
    the local point-cloud context encoder with an RGB image encoder. It is the
    intended adapter point for general pretrained visual JEPA world-model
    encoders.
    """

    input_modality = "image"

    def __init__(
        self,
        num_candidates=32,
        latent_dim=256,
        hidden_dim=256,
        in_channels=3,
        image_encoder="scratch",
        pretrained_model_name="jepa_wm_droid",
        pretrained_feature_dim=1024,
        freeze_pretrained_encoder=False,
        jepa_hub_repo="facebookresearch/jepa-wms",
        gam_repo_dir=None,
        gam_da3_ckpt_path=None,
        gam_da3_model_name="da3-giant",
        gam_da3_level=3,
        gam_policy_ckpt_path=None,
    ):
        super().__init__(
            num_candidates=num_candidates,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
        )
        self.image_encoder = image_encoder
        if image_encoder == "scratch":
            self.context_encoder = ImageContextEncoder(
                in_channels=in_channels,
                latent_dim=latent_dim,
            )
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
        elif image_encoder == "gam_da3":
            if int(pretrained_feature_dim) in (1024, 1536):
                pretrained_feature_dim = 3072
            self.context_encoder = GAMDA3ContextEncoder(
                latent_dim=latent_dim,
                feature_dim=pretrained_feature_dim,
                freeze_encoder=freeze_pretrained_encoder,
                repo_dir=gam_repo_dir,
                ckpt_path=gam_da3_ckpt_path,
                model_name=gam_da3_model_name,
                image_size=224,
                level=gam_da3_level,
                gam_policy_ckpt_path=gam_policy_ckpt_path,
            )
        else:
            raise ValueError(f"Unsupported image_encoder: {image_encoder}")


def build_pose_world_model(config):
    input_modality = config.get("input_modality", "point_cloud")
    kwargs = {
        "num_candidates": config.get("num_candidates", 32),
        "latent_dim": config.get("latent_dim", 256),
        "hidden_dim": config.get("hidden_dim", 256),
    }
    if input_modality == "image":
        return ImagePoseJEPAWorldModel(
            **kwargs,
            in_channels=config.get("in_channels", 3),
            image_encoder=config.get("image_encoder", "scratch"),
            pretrained_model_name=config.get("pretrained_model_name", "jepa_wm_droid"),
            pretrained_feature_dim=config.get("pretrained_feature_dim", 1024),
            freeze_pretrained_encoder=config.get("freeze_pretrained_encoder", False),
            jepa_hub_repo=config.get("jepa_hub_repo", "facebookresearch/jepa-wms"),
            gam_repo_dir=config.get("gam_repo_dir"),
            gam_da3_ckpt_path=config.get("gam_da3_ckpt_path"),
            gam_da3_model_name=config.get("gam_da3_model_name", "da3-giant"),
            gam_da3_level=config.get("gam_da3_level", 3),
            gam_policy_ckpt_path=config.get("gam_policy_ckpt_path"),
        )
    if input_modality == "point_cloud":
        return PoseJEPAWorldModel(**kwargs)
    raise ValueError(f"Unsupported pose WM input_modality: {input_modality}")


def pose_pairwise_distance(pred, target, theta_weight=0.25):
    dxy = torch.cdist(pred[..., :2], target[..., :2], p=2)
    dtheta = torch.abs(
        wrap_angle_torch(pred[..., 2:3] - target[..., 2].unsqueeze(1))
    )
    return dxy + float(theta_weight) * dtheta


def jepa_pose_loss(
    model,
    point_cloud,
    target_poses,
    target_weights=None,
    theta_weight=0.25,
    latent_loss_weight=0.05,
    diversity_loss_weight=0.02,
    diversity_temperature=0.10,
    best_pose_loss_weight=0.0,
    first_pose_loss_weight=0.0,
):
    pred_poses, pred_latents, _ = model(point_cloud)
    target_latents = model.target_encoder(target_poses).detach()

    dist = pose_pairwise_distance(pred_poses, target_poses, theta_weight=theta_weight)
    target_min = dist.min(dim=1).values
    if target_weights is not None:
        weights = target_weights.to(target_min.device).float()
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        target_to_pred = (target_min * weights).sum(dim=1).mean()
    else:
        target_to_pred = target_min.mean()
    pred_to_target = dist.min(dim=2).values.mean()
    pose_loss = target_to_pred + 0.25 * pred_to_target

    if best_pose_loss_weight:
        best_target = target_poses[:, :1]
        best_dist = pose_pairwise_distance(
            pred_poses,
            best_target,
            theta_weight=theta_weight,
        ).min(dim=1).values.mean()
    else:
        best_dist = torch.zeros((), device=point_cloud.device)
    if first_pose_loss_weight:
        first_dist = pose_pairwise_distance(
            pred_poses[:, :1],
            target_poses[:, :1],
            theta_weight=theta_weight,
        ).mean()
    else:
        first_dist = torch.zeros((), device=point_cloud.device)

    latent_dist = torch.cdist(pred_latents, target_latents, p=2)
    latent_loss = latent_dist.min(dim=1).values.mean()

    if pred_poses.shape[1] > 1:
        diversity_dist = pose_pairwise_distance(pred_poses, pred_poses, theta_weight)
        eye = torch.eye(pred_poses.shape[1], device=pred_poses.device).bool()
        diversity_dist = diversity_dist.masked_fill(eye.unsqueeze(0), 1e3)
        diversity_loss = torch.exp(
            -diversity_dist.min(dim=2).values / float(diversity_temperature)
        ).mean()
    else:
        diversity_loss = torch.zeros((), device=point_cloud.device)

    loss = (
        pose_loss
        + float(latent_loss_weight) * latent_loss
        + float(diversity_loss_weight) * diversity_loss
        + float(best_pose_loss_weight) * best_dist
        + float(first_pose_loss_weight) * first_dist
    )
    metrics = {
        "loss": float(loss.detach().cpu()),
        "pose_loss": float(pose_loss.detach().cpu()),
        "best_pose_loss": float(best_dist.detach().cpu()),
        "first_pose_loss": float(first_dist.detach().cpu()),
        "latent_loss": float(latent_loss.detach().cpu()),
        "diversity_loss": float(diversity_loss.detach().cpu()),
        "theta_weight": float(theta_weight),
        "latent_loss_weight": float(latent_loss_weight),
        "diversity_loss_weight": float(diversity_loss_weight),
        "diversity_temperature": float(diversity_temperature),
        "best_pose_loss_weight": float(best_pose_loss_weight),
        "first_pose_loss_weight": float(first_pose_loss_weight),
    }
    return loss, metrics
