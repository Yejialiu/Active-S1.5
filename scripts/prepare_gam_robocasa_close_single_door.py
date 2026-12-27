#!/usr/bin/env python3
"""Convert Mobipi/RoboCasa CloseSingleDoor demos into GAM libero_hdf5 format.

The public GAM release does not ship a RoboCasa finetuning loader. This script
keeps the conversion small by emitting the subset of the LIBERO-style HDF5
schema that GAM's existing LiberoHDF5SequenceDataset already reads.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import h5py
import numpy as np


DEFAULT_SOURCE = (
    "vendor/mobipi/data/v0.1/single_stage/kitchen_doors/CloseSingleDoor/mg/"
    "2024-05-04-22-34-56/demo_im128_fixview.hdf5"
)
DEFAULT_OUTPUT = "data/gam_robocasa/CloseSingleDoor/close_single_door_gam.hdf5"


def _decode_demo_key(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _selected_demos(src: h5py.File, filter_key: str | None, limit: int | None) -> list[str]:
    demos = sorted(src["data"].keys(), key=lambda name: int(name.rsplit("_", 1)[-1]))
    if filter_key:
        if "mask" not in src or filter_key not in src["mask"]:
            raise KeyError(f"Source HDF5 missing mask/{filter_key}")
        allowed = {_decode_demo_key(item) for item in np.asarray(src["mask"][filter_key]).tolist()}
        demos = [demo for demo in demos if demo in allowed]
    if limit is not None:
        demos = demos[: int(limit)]
    if not demos:
        raise ValueError("No demos selected.")
    return demos


def _canonical7_action(demo: h5py.Group) -> np.ndarray:
    if "action_dict" in demo and {"rel_pos", "rel_rot_axis_angle", "gripper"}.issubset(demo["action_dict"].keys()):
        pos = np.asarray(demo["action_dict/rel_pos"], dtype=np.float32)
        rot = np.asarray(demo["action_dict/rel_rot_axis_angle"], dtype=np.float32)
        grip = np.asarray(demo["action_dict/gripper"], dtype=np.float32)
        if grip.ndim == 1:
            grip = grip[:, None]
        canonical = np.concatenate([pos, rot, grip[:, :1]], axis=-1).astype(np.float32)
        if "actions" in demo:
            raw = np.asarray(demo["actions"], dtype=np.float32)
            if raw.shape[-1] >= 7 and not np.allclose(
                canonical,
                raw[:, :7],
                rtol=1e-5,
                atol=1e-6,
            ):
                max_error = float(np.max(np.abs(canonical - raw[:, :7])))
                raise ValueError(
                    "action_dict canonical7 does not match RoboCasa actions[:, :7]; "
                    f"max_abs_error={max_error:.6g}"
                )
        return canonical

    raw = np.asarray(demo["actions"], dtype=np.float32)
    if raw.shape[-1] < 7:
        raise ValueError(f"Expected at least 7D RoboCasa actions, got {raw.shape}")
    return raw[:, :7].astype(np.float32)


def _decode_attr_text(value) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def _source_task_info(
    demo: h5py.Group,
    fallback_description: str,
    force_description: bool,
) -> tuple[str, str, str]:
    ep_meta_raw = _decode_attr_text(demo.attrs.get("ep_meta", "{}"))
    try:
        ep_meta = json.loads(ep_meta_raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        ep_meta = {}

    source_description = str(ep_meta.get("lang", "")).strip()
    task_description = (
        str(fallback_description).strip()
        if force_description or not source_description
        else source_description
    )
    fixture_refs = ep_meta.get("fixture_refs", {}) or {}
    fixture = str(fixture_refs.get("door_fxtr", ""))
    category_text = f"{source_description} {fixture}".lower()
    if "microwave" in category_text:
        category = "microwave"
    elif "cabinet" in category_text or "cab_" in category_text:
        category = "cabinet"
    else:
        category = "other"
    return task_description, category, ep_meta_raw


def _copy_dataset(dst_group: h5py.Group, name: str, value: np.ndarray, compression: str | None) -> None:
    kwargs = {}
    if compression and value.ndim > 0:
        kwargs.update(compression=compression, shuffle=True)
    dst_group.create_dataset(name, data=value, **kwargs)


def convert(args: argparse.Namespace) -> dict:
    source = Path(args.source).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    camera_keys = [key.strip() for key in args.cameras.split(",") if key.strip()]
    if not camera_keys:
        raise ValueError("--cameras must contain at least one source obs key.")
    if len(camera_keys) != len(args.output_cameras):
        raise ValueError("--output-cameras must have the same count as --cameras.")

    summary = {
        "source": str(source),
        "output": str(output),
        "filter_key": args.filter_key,
        "force_task_description": bool(args.force_task_description),
        "fallback_task_description": args.task_description,
        "scene_holdout_layout": args.scene_holdout_layout,
        "camera_map": dict(zip(camera_keys, args.output_cameras)),
        "demos": 0,
        "frames": 0,
        "action_dim": 7,
        "proprio_dim": 7,
    }

    temporary_output = output.with_suffix(".tmp.hdf5")
    temporary_output.unlink(missing_ok=True)
    task_counts: collections.Counter[str] = collections.Counter()
    category_counts: collections.Counter[str] = collections.Counter()
    mask_members: dict[str, list[str]] = collections.defaultdict(list)

    with h5py.File(source, "r") as src, h5py.File(temporary_output, "w") as dst:
        selected = _selected_demos(src, args.filter_key, args.limit_demos)
        data_out = dst.create_group("data")
        data_out.attrs["problem_info"] = json.dumps(
            {"language_instruction": args.task_description},
            sort_keys=True,
        )

        for out_idx, demo_key in enumerate(selected):
            src_demo = src["data"][demo_key]
            out_key = f"demo_{out_idx}"
            out_demo = data_out.create_group(out_key)
            out_obs = out_demo.create_group("obs")
            task_description, task_category, ep_meta_raw = _source_task_info(
                src_demo,
                args.task_description,
                args.force_task_description,
            )

            actions = _canonical7_action(src_demo)
            n = int(actions.shape[0])
            _copy_dataset(out_demo, "actions", actions, args.compression)

            if "dones" in src_demo:
                dones = np.asarray(src_demo["dones"], dtype=np.int64)
            else:
                dones = np.zeros(n, dtype=np.int64)
                dones[-1] = 1
            _copy_dataset(out_demo, "dones", dones[:n], args.compression)

            if "rewards" in src_demo:
                rewards = np.asarray(src_demo["rewards"], dtype=np.float32)
            else:
                rewards = np.zeros(n, dtype=np.float32)
                rewards[-1] = 1.0
            _copy_dataset(out_demo, "rewards", rewards[:n], args.compression)

            if "states" in src_demo:
                _copy_dataset(out_demo, "states", np.asarray(src_demo["states"][:n]), args.compression)

            src_obs = src_demo["obs"]
            for in_key, out_cam in zip(camera_keys, args.output_cameras):
                if in_key not in src_obs:
                    raise KeyError(f"{demo_key}/obs missing camera {in_key}")
                _copy_dataset(out_obs, out_cam, np.asarray(src_obs[in_key][:n]), args.compression)

            pos = np.asarray(src_obs["robot0_base_to_eef_pos"][:n], dtype=np.float32)
            quat = np.asarray(src_obs["robot0_base_to_eef_quat"][:n], dtype=np.float32)
            euler = _quat_xyzw_to_rpy(quat)
            ee_states = np.concatenate([pos, euler], axis=-1).astype(np.float32)
            _copy_dataset(out_obs, "ee_states", ee_states, args.compression)
            _copy_dataset(out_obs, "gripper_states", np.asarray(src_obs["robot0_gripper_qpos"][:n], dtype=np.float32), args.compression)

            out_demo.attrs["num_samples"] = n
            out_demo.attrs["task_description"] = task_description
            out_demo.attrs["task_category"] = task_category
            out_demo.attrs["source_demo_key"] = demo_key
            out_demo.attrs["source_ep_meta"] = ep_meta_raw
            try:
                scene_meta = json.loads(ep_meta_raw)
            except (TypeError, ValueError, json.JSONDecodeError):
                scene_meta = {}
            layout_id = scene_meta.get("layout_id")
            style_id = scene_meta.get("style_id")
            fixture = str((scene_meta.get("fixture_refs") or {}).get("door_fxtr", ""))
            if layout_id is not None:
                out_demo.attrs["layout_id"] = int(layout_id)
            if style_id is not None:
                out_demo.attrs["style_id"] = int(style_id)
            if fixture:
                out_demo.attrs["door_fixture"] = fixture
            mask_members["all"].append(out_key)
            if args.filter_key:
                mask_members[str(args.filter_key)].append(out_key)
            mask_members[task_category].append(out_key)
            if layout_id is not None:
                layout_id = int(layout_id)
                mask_members[f"{task_category}_layout_{layout_id}"].append(out_key)
                mask_members[f"close_single_door_layout_{layout_id}"].append(out_key)
                if args.scene_holdout_layout is not None:
                    if layout_id == int(args.scene_holdout_layout):
                        mask_members[
                            f"{task_category}_eval_layout_{int(args.scene_holdout_layout)}"
                        ].append(out_key)
                        mask_members[
                            f"close_single_door_eval_layout_{int(args.scene_holdout_layout)}"
                        ].append(out_key)
                    else:
                        mask_members[
                            f"{task_category}_train_without_layout_{int(args.scene_holdout_layout)}"
                        ].append(out_key)
                        mask_members[
                            f"close_single_door_train_without_layout_{int(args.scene_holdout_layout)}"
                        ].append(out_key)
            task_counts[task_description] += 1
            category_counts[task_category] += 1
            summary["demos"] += 1
            summary["frames"] += n

        mask_out = dst.create_group("mask")
        mask_dtype = h5py.string_dtype(encoding="utf-8")
        for mask_name, output_demo_keys in sorted(mask_members.items()):
            mask_out.create_dataset(
                mask_name,
                data=np.asarray(output_demo_keys, dtype=mask_dtype),
            )

        data_out.attrs["total"] = summary["demos"]
        dst.attrs["env_name"] = "CloseSingleDoor"
        dst.attrs["task_description"] = args.task_description
        summary["task_description_counts"] = dict(sorted(task_counts.items()))
        summary["task_category_counts"] = dict(sorted(category_counts.items()))
        summary["masks"] = {
            key: len(value)
            for key, value in sorted(mask_members.items())
        }
        dst.attrs["conversion_summary"] = json.dumps(summary, sort_keys=True)

    temporary_output.replace(output)
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def _quat_xyzw_to_rpy(quat: np.ndarray) -> np.ndarray:
    q = quat.astype(np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norm, 1e-12)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = np.where(np.abs(sinp) >= 1.0, np.sign(sinp) * (np.pi / 2.0), np.arcsin(sinp))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.stack([roll, pitch, yaw], axis=-1).astype(np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--filter-key", default="300_demos")
    parser.add_argument("--limit-demos", type=int, default=None)
    parser.add_argument(
        "--cameras",
        default="robot0_agentview_left_image,robot0_agentview_right_image,robot0_eye_in_hand_image",
        help="Comma-separated source obs camera keys.",
    )
    parser.add_argument(
        "--output-cameras",
        nargs="+",
        default=["agentview_left_rgb", "agentview_right_rgb", "eye_in_hand_rgb"],
        help="Output obs camera keys consumed by GAM config.",
    )
    parser.add_argument("--compression", default="gzip", choices=["gzip", "lzf", "none"])
    parser.add_argument(
        "--task-description",
        default="close the cabinet door",
        help="Fallback description when source ep_meta has no language.",
    )
    parser.add_argument(
        "--force-task-description",
        action="store_true",
        help="Replace every per-demo source language with --task-description.",
    )
    parser.add_argument(
        "--scene-holdout-layout",
        type=int,
        default=6,
        help=(
            "Create cabinet_train_without_layout_N and cabinet_eval_layout_N "
            "masks for scene-disjoint generalization evaluation."
        ),
    )
    args = parser.parse_args()
    if args.compression == "none":
        args.compression = None
    return args


def main() -> None:
    summary = convert(parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
