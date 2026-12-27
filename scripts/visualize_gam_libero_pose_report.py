"""Render simulator-grounded figures for the GAM LIBERO pose report."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
GAM_ROOT = ROOT / "vendor" / "Geometric-Action-Model"
for path in (GAM_ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from robot.evaluation.rollout_env import create_rollout_env_libero  # noqa: E402


CAMERAS = ("robot0_robotview", "robot0_eye_in_hand", "birdview", "galleryview")
COLORS = {
    "ink": "#17202A",
    "blue": "#2563EB",
    "cyan": "#0891B2",
    "green": "#16803C",
    "amber": "#D97706",
    "red": "#C2413B",
    "gray": "#667085",
    "light": "#EEF2F6",
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.edgecolor": "#C8CED8",
            "axes.linewidth": 0.8,
            "xtick.color": COLORS["gray"],
            "ytick.color": COLORS["gray"],
            "text.color": COLORS["ink"],
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def short_task(name: str, max_chars: int = 46) -> str:
    return name if len(name) <= max_chars else name[: max_chars - 3] + "..."


def make_env(suite: str, task_id: int, gpu: int):
    return create_rollout_env_libero(
        suite_name=suite,
        task_id=task_id,
        camera_names=CAMERAS,
        camera_size=224,
        render_gpu_device_id=gpu,
        control_freq=20,
        env_image_hflip=True,
        env_image_vflip=True,
        env_image_rotate180=True,
    )


def image(obs: dict, camera: str) -> np.ndarray:
    return np.asarray(obs[f"{camera}_image"], dtype=np.uint8)


def set_collision_free_pose(env, pose: np.ndarray, context: str) -> None:
    info = env.set_robot_base_world_pose(pose)
    if not info["collision_free"]:
        raise ValueError(f"Refusing to visualize colliding pose ({context}): {info}")


def save(fig: plt.Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"saved {output}", flush=True)


def render_task_montage(metadata: dict, output: Path, gpu: int) -> None:
    tasks = metadata["tasks"]
    columns = 3
    rows = int(math.ceil(len(tasks) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(13.2, 3.7 * rows), squeeze=False)
    for ax, task in zip(axes.flat, tasks):
        env, name, states = make_env(task["suite"], int(task["task_id"]), gpu)
        try:
            obs = env.set_init_state(states[0])
            set_collision_free_pose(
                env,
                np.asarray(task["default_world_pose"], dtype=np.float32),
                f"{task['suite']}/task_{task['task_id']} default",
            )
            obs = env.get_observation()
            ax.imshow(image(obs, "galleryview"))
            ax.set_title(f"Task {task['task_id']}: {short_task(name)}", loc="left", pad=7)
            ax.text(
                0.02,
                0.04,
                "unseen suite: LIBERO-90",
                transform=ax.transAxes,
                color="white",
                fontsize=8,
                bbox={"facecolor": "black", "alpha": 0.62, "pad": 3, "edgecolor": "none"},
            )
            ax.axis("off")
        finally:
            env.close()
    for ax in axes.flat[len(tasks) :]:
        ax.axis("off")
    fig.suptitle(
        f"Cross-suite evaluation scenes: {len(tasks)} safe LIBERO-90 tasks never used in training",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.005,
        "Gallery-view renders at each task's canonical manipulation pose",
        ha="center",
        color=COLORS["gray"],
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.97))
    save(fig, output)


def draw_pose(ax, pose: np.ndarray, color: str, label: str, marker: str = "o") -> None:
    x, y, yaw = [float(v) for v in pose]
    ax.scatter([x], [y], s=70, color=color, marker=marker, label=label, zorder=4)
    length = 0.075
    ax.arrow(
        x,
        y,
        length * math.cos(yaw),
        length * math.sin(yaw),
        width=0.005,
        head_width=0.025,
        color=color,
        length_includes_head=True,
        zorder=3,
    )


def render_setting(
    metadata: dict,
    manifest_rows: list[dict],
    output_setting: Path,
    output_poses: Path,
    gpu: int,
    task_id: int = 20,
) -> None:
    task = next(row for row in metadata["tasks"] if int(row["task_id"]) == task_id)
    rows = [row for row in manifest_rows if int(row["task_id"]) == task_id]
    env, name, states = make_env(task["suite"], task_id, gpu)
    try:
        env.set_init_state(states[0])
        default = np.asarray(task["default_world_pose"], dtype=np.float32)
        set_collision_free_pose(env, default, f"task_{task_id} default")
        default_obs = env.get_observation()

        fig = plt.figure(figsize=(14.2, 4.8))
        gs = fig.add_gridspec(1, 3, width_ratios=(1, 1, 1.25), wspace=0.16)
        ax = fig.add_subplot(gs[0, 0])
        ax.imshow(image(default_obs, "galleryview"))
        ax.set_title("Task scene (gallery view)", loc="left", fontweight="bold")
        ax.axis("off")
        ax = fig.add_subplot(gs[0, 1])
        ax.imshow(image(default_obs, "birdview"))
        ax.set_title("Canonical pose (bird view)", loc="left", fontweight="bold")
        ax.axis("off")
        ax = fig.add_subplot(gs[0, 2])
        ax.add_patch(
            Circle(
                default[:2],
                float(metadata["radius_m"]),
                facecolor="#DBEAFE",
                edgecolor=COLORS["blue"],
                alpha=0.45,
                linewidth=1.5,
                label="sampling disk (0.5 m)",
            )
        )
        draw_pose(ax, default, COLORS["green"], "canonical target", marker="*")
        for index, row in enumerate(rows):
            pose = np.asarray(row["current_world_pose"], dtype=np.float32)
            draw_pose(ax, pose, COLORS["amber"], "sampled pose" if index == 0 else "")
            ax.text(pose[0] + 0.018, pose[1] + 0.018, f"P{index + 1}", fontsize=8)
        ax.set_aspect("equal")
        ax.set_xlabel("world x (m)")
        ax.set_ylabel("world y (m)")
        ax.grid(color="#DDE3EA", linewidth=0.7)
        ax.legend(loc="upper right", frameon=False)
        ax.set_title("Base-pose evaluation setting", loc="left", fontweight="bold")
        fig.suptitle(
            f"Setting example - LIBERO-90 task {task_id}: {name}",
            fontsize=15,
            fontweight="bold",
            y=1.02,
        )
        fig.text(
            0.5,
            -0.015,
            "XY is sampled uniformly by area; yaw is uniform in [-90 deg, 90 deg]; collision poses are rejected.",
            ha="center",
            color=COLORS["gray"],
        )
        save(fig, output_setting)

        fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.4))
        render_rows = [("Target", default, None)] + [
            (f"P{index + 1}", np.asarray(row["current_world_pose"], dtype=np.float32), row)
            for index, row in enumerate(rows)
        ]
        for ax, (label, pose, row) in zip(axes.flat, render_rows):
            set_collision_free_pose(env, pose, f"task_{task_id} {label}")
            obs = env.get_observation()
            ax.imshow(image(obs, "birdview"))
            if row is None:
                subtitle = "canonical target"
            else:
                subtitle = f"{100 * row['sampled_distance_m']:.1f} cm, {row['sampled_yaw_degrees']:+.1f} deg"
            ax.set_title(f"{label} | {subtitle}", loc="left")
            ax.axis("off")
        fig.suptitle(
            "Same task, multiple collision-free base poses (bird view)",
            fontsize=16,
            fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.965))
        save(fig, output_poses)
    finally:
        env.close()


def render_refinement(record: dict, output: Path, gpu: int, label: str) -> None:
    env, name, states = make_env(record["suite"], int(record["task_id"]), gpu)
    trajectory = record["trajectory"]
    try:
        env.set_init_state(states[0])
        frames = []
        for step in trajectory:
            set_collision_free_pose(
                env,
                np.asarray(step["world_pose"], dtype=np.float32),
                f"sample_{record['sample_index']} refine_{step['refine_index']}",
            )
            frames.append(env.get_observation())
        columns = len(frames)
        fig, axes = plt.subplots(4, columns, figsize=(3.0 * columns, 10.4), squeeze=False)
        camera_rows = (
            ("birdview", "Top-down setting"),
            ("galleryview", "Task scene"),
            ("robot0_robotview", "Model RGB 1: robot view"),
            ("robot0_eye_in_hand", "Model RGB 2: wrist view"),
        )
        for col, (obs, step) in enumerate(zip(frames, trajectory)):
            for row_index, (camera, row_label) in enumerate(camera_rows):
                ax = axes[row_index, col]
                ax.imshow(image(obs, camera))
                ax.axis("off")
                if col == 0:
                    ax.set_ylabel(row_label, fontsize=10, labelpad=8)
            axes[0, col].set_title(
                f"step {col}\n{100 * step['xy_error_m']:.1f} cm, {step['yaw_error_deg']:.1f} deg",
                fontsize=10,
                color=COLORS["green"] if col == columns - 1 else COLORS["ink"],
            )
        fig.suptitle(
            f"{label}: {name}\nFresh robot RGB after every pose correction",
            fontsize=15,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.35, w_pad=0.15)
        save(fig, output)
    finally:
        env.close()


def plot_pose_trajectories(records: list[dict], metadata: dict, output: Path) -> None:
    selected = [
        next(row for row in records if int(row["sample_index"]) == 12),
        next(row for row in records if int(row["sample_index"]) == 5),
    ]
    targets = {
        int(task["task_id"]): np.asarray(task["default_world_pose"], dtype=np.float32)
        for task in metadata["tasks"]
    }
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.0))
    for row_index, record in enumerate(selected):
        poses = np.asarray([step["world_pose"] for step in record["trajectory"]])
        xy = np.asarray([step["xy_error_m"] for step in record["trajectory"]]) * 100
        yaw = np.asarray([step["yaw_error_deg"] for step in record["trajectory"]])
        ax = axes[row_index, 0]
        ax.plot(poses[:, 0], poses[:, 1], "o-", color=COLORS["blue"], linewidth=2)
        for index, pose in enumerate(poses):
            draw_pose(ax, pose, COLORS["amber"] if index < len(poses) - 1 else COLORS["green"], str(index))
            ax.text(pose[0] + 0.012, pose[1] + 0.012, str(index), fontsize=8)
        target = targets[int(record["task_id"])]
        draw_pose(ax, target, COLORS["red"], "target", marker="*")
        ax.set_aspect("equal")
        ax.grid(color="#DDE3EA")
        ax.set_xlabel("world x (m)")
        ax.set_ylabel("world y (m)")
        ax.set_title(f"Task {record['task_id']} world-pose trajectory", loc="left", fontweight="bold")

        ax = axes[row_index, 1]
        steps = np.arange(len(xy))
        ax.plot(steps, xy, "o-", color=COLORS["blue"], label="XY error (cm)", linewidth=2)
        ax.axhline(5, color=COLORS["green"], linestyle="--", linewidth=1, label="5 cm threshold")
        ax.set_xlabel("refinement step")
        ax.set_ylabel("XY error (cm)", color=COLORS["blue"])
        ax.tick_params(axis="y", labelcolor=COLORS["blue"])
        ax2 = ax.twinx()
        ax2.plot(steps, yaw, "s-", color=COLORS["amber"], label="yaw error (deg)")
        ax2.axhline(10, color=COLORS["amber"], linestyle=":", linewidth=1)
        ax2.set_ylabel("yaw error (deg)", color=COLORS["amber"])
        ax2.tick_params(axis="y", labelcolor=COLORS["amber"])
        ax.grid(axis="x", color="#DDE3EA")
        outcome = "converged" if record["final_xy_m"] <= 0.05 else "residual XY failure"
        ax.set_title(f"Task {record['task_id']} error curve - {outcome}", loc="left", fontweight="bold")
    fig.suptitle(
        "Cross-suite refinement behavior: a successful case and a failure case",
        fontsize=16,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, output)


def plot_results(within_metrics: dict, cross_metrics: dict, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))

    ax = axes[0, 0]
    labels = ["Heldout task\n(same suites)", "Unseen suite\n(LIBERO-90)"]
    initial = [within_metrics["initial_xy_mean_m"] * 100, cross_metrics["initial_xy_mean_m"] * 100]
    final = [within_metrics["xy_mean_m"] * 100, cross_metrics["xy_mean_m"] * 100]
    x = np.arange(2)
    width = 0.34
    ax.bar(x - width / 2, initial, width, color="#CBD5E1", label="initial")
    ax.bar(x + width / 2, final, width, color=COLORS["blue"], label="adaptive final")
    ax.set_xticks(x, labels)
    ax.set_ylabel("mean XY error (cm)")
    ax.set_title("Pose correction reduces XY error", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#E5E7EB")

    ax = axes[0, 1]
    strict = [within_metrics["within_5cm_10deg"] * 100, cross_metrics["within_5cm_10deg"] * 100]
    relaxed = [within_metrics["within_10cm_20deg"] * 100, cross_metrics["within_10cm_20deg"] * 100]
    ax.bar(x - width / 2, strict, width, color=COLORS["green"], label="<=5 cm / 10 deg")
    ax.bar(x + width / 2, relaxed, width, color=COLORS["cyan"], label="<=10 cm / 20 deg")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("success within pose tolerance (%)")
    ax.set_title("Generalization gap is mainly strict XY accuracy", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#E5E7EB")

    ax = axes[1, 0]
    suite_items = sorted(within_metrics["by_suite"].items())
    suite_names = [name.replace("libero_", "") for name, _ in suite_items]
    suite_strict = [value["within_5cm_10deg"] * 100 for _, value in suite_items]
    bars = ax.bar(suite_names, suite_strict, color=[COLORS["red"] if name == "10" else COLORS["blue"] for name in suite_names])
    ax.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("strict pose success (%)")
    ax.set_title("Heldout-task accuracy by training suite", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#E5E7EB")

    ax = axes[1, 1]
    task_items = sorted(cross_metrics["by_task"].items(), key=lambda item: int(item[0].split("_")[-1]))
    task_ids = [name.split("_")[-1] for name, _ in task_items]
    task_xy = [value["xy_mean_m"] * 100 for _, value in task_items]
    colors = [COLORS["red"] if value > 10 else COLORS["amber"] if value > 5 else COLORS["green"] for value in task_xy]
    bars = ax.bar(task_ids, task_xy, color=colors)
    ax.axhline(5, color=COLORS["green"], linestyle="--", linewidth=1.2, label="5 cm")
    ax.axhline(10, color=COLORS["amber"], linestyle=":", linewidth=1.2, label="10 cm")
    ax.set_xlabel("LIBERO-90 task id")
    ax.set_ylabel("final mean XY error (cm)")
    ax.set_title("Unseen-suite errors are task-dependent", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#E5E7EB")
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)

    fig.suptitle("GAM robot-camera pose prediction: current generalization results", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, output)


def add_box(ax, xy, width, height, title, detail, color):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=color,
        edgecolor="#AAB3C2",
        linewidth=1.1,
    )
    ax.add_patch(patch)
    ax.text(x + 0.02, y + height - 0.06, title, fontsize=11, fontweight="bold", va="top")
    ax.text(x + 0.02, y + height - 0.13, detail, fontsize=8.6, va="top", color="#344054", linespacing=1.45)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, linewidth=1.4, color="#667085"))


def plot_pipeline(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 7.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    add_box(ax, (0.02, 0.58), 0.16, 0.28, "Robot observations", "robot0_robotview RGB\nrobot0_eye_in_hand RGB\n224 x 224, fresh every step", "#E0F2FE")
    add_box(ax, (0.22, 0.58), 0.16, 0.28, "Frozen GAM / DA3", "DA3-Giant student\n2.542B frozen parameters\n4 x 4 spatial grid per RGB", "#DBEAFE")
    add_box(ax, (0.42, 0.58), 0.15, 0.28, "Conditioning", "4096D visual\n+ 768D T5 language\n  (109.6M frozen)\n+ 7D EEF proprio\n= 4871D", "#EDE9FE")
    add_box(ax, (0.61, 0.58), 0.16, 0.28, "Trainable heads", "Pose MLP: 4.344M\nContinue gate: 1.257M\nTotal trainable: 5.602M", "#DCFCE7")
    add_box(ax, (0.81, 0.58), 0.16, 0.28, "Robot-frame output", "delta = [dx, dy, dyaw]\nTanh scaled to 0.5 m / 90 deg\nGate: continue or stop", "#FEF3C7")
    for x in (0.18, 0.38, 0.57, 0.77):
        arrow(ax, (x, 0.72), (x + 0.035, 0.72))

    add_box(ax, (0.10, 0.14), 0.20, 0.24, "Safe pose application", "Robot-frame SE(2) -> world pose\nCollision backtracking scales\n1, .75, .5, .25, .125, .0625", "#F8FAFC")
    add_box(ax, (0.40, 0.14), 0.20, 0.24, "Closed-loop refinement", "Apply accepted base pose\nRender two fresh robot RGB frames\nRepeat at most 6 corrections", "#F8FAFC")
    add_box(ax, (0.70, 0.14), 0.20, 0.24, "Manipulation handoff", "Require <=5 cm and <=10 deg\nThen invoke GAM manipulation\nPose report stops before this stage", "#FEE2E2")
    arrow(ax, (0.89, 0.58), (0.84, 0.40))
    arrow(ax, (0.30, 0.26), (0.39, 0.26))
    arrow(ax, (0.60, 0.26), (0.69, 0.26))
    arrow(ax, (0.50, 0.14), (0.50, 0.07))
    arrow(ax, (0.50, 0.07), (0.70, 0.07))
    ax.text(0.605, 0.075, "gate stops", fontsize=8.5, color=COLORS["gray"], ha="center")
    arrow(ax, (0.40, 0.07), (0.20, 0.07))
    arrow(ax, (0.20, 0.07), (0.20, 0.13))
    ax.text(0.305, 0.075, "gate continues", fontsize=8.5, color=COLORS["gray"], ha="center")
    ax.set_title("End-to-end pose-adjustment pipeline and model scale", fontsize=18, fontweight="bold", pad=16)
    save(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(ROOT / "docs" / "figures" / "gam_libero_report"))
    parser.add_argument("--render-gpu-device-id", type=int, default=6)
    args = parser.parse_args()
    setup_style()
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    cross_data = ROOT / "data" / "gam_delta_pose" / "libero90_unseen_suite_robotview_wrist_pose_safe_targets_25"
    cross_results = ROOT / "results" / "gam_delta_pose_libero90_pose_clean_targets_safe_adaptive_5pertask.jsonl"
    within_metrics_path = ROOT / "results" / "gam_delta_pose_multisuite_robotview_wrist_pose_clean_targets_heldout_adaptive_5pertask.metrics.json"
    cross_metrics_path = ROOT / "results" / "gam_delta_pose_libero90_pose_clean_targets_safe_adaptive_5pertask.metrics.json"
    metadata = json.loads((cross_data / "metadata.json").read_text())
    manifest_rows = load_jsonl(cross_data / "manifest.jsonl")
    cross_records = load_jsonl(cross_results)
    within_metrics = json.loads(within_metrics_path.read_text())
    cross_metrics = json.loads(cross_metrics_path.read_text())

    render_task_montage(metadata, output / "libero90_task_scene_montage.png", args.render_gpu_device_id)
    render_setting(
        metadata,
        manifest_rows,
        output / "libero90_topdown_setting_task20.png",
        output / "libero90_multiple_pose_birdview_task20.png",
        args.render_gpu_device_id,
    )
    success = next(row for row in cross_records if int(row["sample_index"]) == 12)
    failure = next(row for row in cross_records if int(row["sample_index"]) == 5)
    render_refinement(success, output / "libero90_refine_success_task20_sample12.png", args.render_gpu_device_id, "Successful refinement")
    render_refinement(failure, output / "libero90_refine_failure_task10_sample5.png", args.render_gpu_device_id, "Collision-blocked cross-suite refinement")
    plot_pose_trajectories(cross_records, metadata, output / "libero90_refine_pose_and_error_curves.png")
    plot_results(within_metrics, cross_metrics, output / "gam_pose_generalization_results.png")
    plot_pipeline(output / "gam_pose_pipeline_and_model.png")


if __name__ == "__main__":
    main()
