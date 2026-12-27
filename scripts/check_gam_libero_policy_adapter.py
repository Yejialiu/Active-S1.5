import argparse
import os
import sys

import numpy as np

_NWMM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_LOCAL_MOBIPI_ROOT = os.path.join(_NWMM_ROOT, "vendor", "mobipi")
if _LOCAL_MOBIPI_ROOT not in sys.path:
    sys.path.insert(0, _LOCAL_MOBIPI_ROOT)

from mobipi.utils.gam_policy_utils import build_gam_libero_rollout_policy


def _dummy_obs(image_size=256):
    image = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    image[..., 0] = 64
    image[..., 1] = 96
    image[..., 2] = 128
    return {
        "robot0_agentview_right_image": image,
        "robot0_eye_in_hand_image": image.copy(),
        "robot0_eef_pos": np.array([0.4, 0.0, 0.8], dtype=np.float32),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "robot0_gripper_qpos": np.array([0.02, -0.02], dtype=np.float32),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gam-repo-dir", default="vendor/Geometric-Action-Model")
    parser.add_argument("--ckpt", default="vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/gam.pt")
    parser.add_argument("--config", default="vendor/Geometric-Action-Model/checkpoints_hf/3da-libero-gam/spatial/config.yaml")
    parser.add_argument("--da3-ckpt", default="vendor/Geometric-Action-Model/checkpoints/track4world_da3.pth")
    parser.add_argument("--task-desc", default="close the single door")
    args = parser.parse_args()

    for label, path in (
        ("gam repo", args.gam_repo_dir),
        ("checkpoint", args.ckpt),
        ("config", args.config),
        ("da3 checkpoint", args.da3_ckpt),
    ):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{label} missing: {path}")

    policy, info = build_gam_libero_rollout_policy(
        gam_repo_dir=args.gam_repo_dir,
        ckpt_path=args.ckpt,
        config_path=args.config,
        da3_ckpt_path=args.da3_ckpt,
        task_desc=args.task_desc,
        history_horizon=1,
        rollout_decode_horizon=1,
    )
    policy.start_episode(lang=args.task_desc)
    action = policy(ob=_dummy_obs(), goal=None)
    print("loaded_stage:", info.get("stage"))
    print("rollout_camera_keys:", info.get("rollout_camera_keys"))
    print("action_frame:", info.get("action_frame"))
    print("proprio_orientation:", info.get("proprio_orientation"))
    print("action_shape:", tuple(action.shape))
    print("action:", np.array2string(action, precision=4, suppress_small=True))


if __name__ == "__main__":
    main()
