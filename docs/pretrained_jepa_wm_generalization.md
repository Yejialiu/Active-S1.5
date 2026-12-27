# Pretrained JEPA-WM Generalization Experiment

## Search Result

The best current public match for "pretrained JEPA world model with general physical knowledge" is Meta/FAIR `facebook/jepa-wms`.

- Model hub: https://huggingface.co/facebook/jepa-wms
- Code: https://github.com/facebookresearch/jepa-wms
- V-JEPA 2 page: https://ai.meta.com/research/vjepa/
- V-JEPA 2 paper: https://arxiv.org/abs/2506.09985

Most relevant checkpoints:

- `jepa_wm_droid.pth.tar`: trained for DROID & RoboCasa, 256x256 image input, DINOv3 ViT-L/16 encoder.
- `vjepa2_ac_droid.pth.tar`: action-conditioned V-JEPA-2 baseline for DROID & RoboCasa.
- `vjepa2_ac_oss.pth.tar`: V-JEPA-2-AC baseline tied to the official V-JEPA2 release.

The Hugging Face model card says checkpoints contain `encoder`, `predictor`, and `heads` state dicts and recommends loading through `torch.hub.load('facebookresearch/jepa-wms', 'jepa_wm_droid')`.

## Compatibility With This NWMM Repo

Original NWMM is a pose-level point-cloud JEPA:

- Input: local RGB-D point cloud with shape `[N, 6]`.
- Output: 32 candidate base poses `[x, y, theta]`.
- Training target: top-scoring Mobi-pi poses from local logs.

The repo now also supports an RGB-image pose JEPA:

- Checkpoint config: `"input_modality": "image"`.
- Input: first realtime RGB camera image saved as `ep*_local_realtime.png`.
- Output/loss: same pose candidate head and JEPA latent target loss as the point-cloud baseline.
- Evaluation: `eval_mobipi.py` automatically feeds RGB when the checkpoint config says `image`; point-cloud checkpoints continue to use the old path.
- Pretrained encoder: set `"image_encoder": "jepa_wm_droid"` to initialize the RGB context encoder from `torch.hub.load("facebookresearch/jepa-wms", "jepa_wm_droid")`.

The public JEPA-WM checkpoints are image/video latent world models, not point-cloud base-pose proposal models. Their weights should not be loaded directly into the old point-cloud context encoder; use the RGB path as the adapter surface.

Recommended integration is therefore:

1. Keep the current point-cloud `PoseJEPAWorldModel` as the scratch baseline.
2. Use the RGB `ImagePoseJEPAWorldModel` as the interface for pretrained visual JEPA features.
3. Initialize the RGB context encoder from `facebook/jepa-wms` with `jepa_wm_droid`.
4. Fine-tune the pretrained encoder plus NWMM projection/predictor/pose heads; use `FREEZE_PRETRAINED_IMAGE_ENCODER=1` only when doing a head-only ablation.

## RGB Fine-Tuning

After running a realtime evaluation once with the updated evaluator, each episode log includes:

- `ep*_local_realtime.pcd`
- `ep*_local_realtime.png`
- `ep*_info.npz`

Fine-tune the RGB pose WM:

```bash
/data/yjliu/robot/NWMM/scripts/train_image_pose_jepa_close_single_door.sh
```

This defaults to:

- `IMAGE_ENCODER=jepa_wm_droid`
- `IMAGE_SIZE=256`
- `OUTPUT=checkpoints/close_single_door_scene1/jepa_wm_droid_image_pose_world_model.pt`
- full fine-tuning of the pretrained JEPA-WM encoder

Dependency note: `facebookresearch/jepa-wms` imports `tensordict`. If it is missing in the `mobipi` conda env, install it once:

```bash
/home/yjliu/miniconda3/envs/mobipi/bin/pip install \
  omegaconf tensordict pymunk nevergrad lpips seaborn decord datasets pyarrow ruamel.yaml
```

This workspace already has those Python packages installed in the `mobipi` env. `nevergrad` briefly upgraded `numpy`, and it was restored to `numpy==1.23.3` to keep RoboCasa/robomimic compatible.

DINOv3 asset note:

- `jepa_wm_droid` uses DINOv3 ViT-L/16 as its visual encoder.
- The DINOv3 repo is expected at `/home/yjliu/dinov3`.
- The gated DINOv3 weight file is expected at:
  `/data/yjliu/robot/NWMM/vendor/pretrained/dinov3/dinov3_vitl16_pretrain_lvd1689m-7c1da9a5.pth`
- Current machine access to `facebook/dinov3-vitl16-pretrain-lvd1689m` was rejected by Hugging Face, and the fbaipublicfiles URL returned 403. After DINOv3 access is granted, place the `.pth` file at the path above, or set `JEPAWM_OSSCKPT` to a directory containing the same `dinov3/` subpath.

Head-only ablation:

```bash
FREEZE_PRETRAINED_IMAGE_ENCODER=1 \
/data/yjliu/robot/NWMM/scripts/train_image_pose_jepa_close_single_door.sh
```

Equivalent direct command:

```bash
/home/yjliu/miniconda3/envs/mobipi/bin/python /data/yjliu/robot/NWMM/scripts/train_pose_jepa.py \
  --input-modality image \
  --image-encoder jepa_wm_droid \
  --pretrained-model-name jepa_wm_droid \
  --image-size 256 \
  --local-log-dir /path/to/layout1_style1_seed1 \
  --mobipi-log-dir /path/to/layout1_style1_seed1 \
  --output /data/yjliu/robot/NWMM/checkpoints/close_single_door_scene1/jepa_wm_droid_image_pose_world_model.pt
```

## Evaluation Protocol

Train/fine-tune on `CloseSingleDoor` scene 1, then evaluate on held-out scene ids. Use the same frozen manipulation policy, same number of episodes, same seed, and same WM pose selection mode.

Baseline:

- `checkpoints/close_single_door_scene1/pose_jepa_world_model.pt`
- This is trained from scratch on the local pose JEPA architecture.

Pretrained condition:

- A new image checkpoint produced by fine-tuning a `facebook/jepa-wms`-initialized visual JEPA model on the same scene-1 supervision.

Run:

```bash
PRETRAINED_CKPT=/path/to/pretrained_finetuned_pose_wm.pt \
SCENE_IDS=1,2,3,4,5 \
NUM_EPISODES=10 \
/data/yjliu/robot/NWMM/scripts/run_v3wm_scene_generalization_eval.sh
```

The script writes:

- Scratch logs: `runs/generalization_scratch`
- Pretrained logs: `runs/generalization_pretrained`
- Comparison JSON: `results/generalization/pretrained_vs_scratch_summary.json`

## Current Known Baseline

Existing scene-1 scratch result in this repo:

- `CloseSingleDoor`, layout/style `1/1`
- success: `10/10`
- success rate: `1.0`

The real test is whether the pretrained branch improves held-out scenes, not scene 1 where the current scratch model is already saturated.
