"""Generate intermediate figures for the WM-sensing pose report."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle


COLORS = {
    "blue": "#2563EB",
    "cyan": "#0891B2",
    "green": "#16A34A",
    "orange": "#EA580C",
    "red": "#DC2626",
    "gray": "#64748B",
    "light_gray": "#E2E8F0",
    "dark": "#0F172A",
}


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def pose_xy(step: dict) -> tuple[float, float]:
    pose = step["world_pose"]
    return float(pose[0]), float(pose[1])


def add_heading_arrow(ax, x: float, y: float, yaw: float, color: str, scale: float = 0.045) -> None:
    dx = math.cos(yaw) * scale
    dy = math.sin(yaw) * scale
    ax.arrow(
        x,
        y,
        dx,
        dy,
        width=0.003,
        head_width=0.018,
        head_length=0.018,
        color=color,
        length_includes_head=True,
        zorder=5,
    )


def draw_pipeline(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    teacher = [
        ("Current Obs", "robot RGB\nproprio + task"),
        ("Candidates", "SE(2) deltas\nfrom prior/search"),
        ("Simulator", "teleport each candidate\nrender future RGB"),
        ("Teacher Signals", "gate, residual\ncollision, success"),
        ("Train Scorer", "current obs + candidate\n-> predicted value"),
    ]
    deploy = [
        ("Current Real Obs", "one real RGB read\nat current pose"),
        ("Candidates", "SE(2) deltas\nnot executed yet"),
        ("Scorer", "score_hat(candidate\n| current obs)"),
        ("Selector", "choose best safe\ncandidate only"),
        ("Execute + Reobserve", "move once\nfresh real RGB"),
    ]
    x_positions = np.linspace(0.1, 0.9, len(teacher))
    box_w = 0.15
    box_h = 0.20

    def draw_row(items, y, edge, face, title):
        ax.text(0.025, y, title, ha="left", va="center", fontsize=12, weight="bold", color=edge)
        for index, ((stage_title, subtitle), x) in enumerate(zip(items, x_positions)):
            rect = Rectangle(
                (x - box_w / 2, y - box_h / 2),
                box_w,
                box_h,
                linewidth=1.4,
                edgecolor=edge,
                facecolor=face,
            )
            ax.add_patch(rect)
            ax.text(x, y + 0.042, stage_title, ha="center", va="center", fontsize=11.5, weight="bold", color=COLORS["dark"])
            ax.text(x, y - 0.048, subtitle, ha="center", va="center", fontsize=9, color=COLORS["gray"])
            if index < len(items) - 1:
                arrow = FancyArrowPatch(
                    (x + box_w / 2 + 0.012, y),
                    (x_positions[index + 1] - box_w / 2 - 0.012, y),
                    arrowstyle="-|>",
                    mutation_scale=13,
                    linewidth=1.4,
                    color=COLORS["gray"],
                )
                ax.add_patch(arrow)

    draw_row(teacher, 0.70, COLORS["cyan"], "#ECFEFF", "Training teacher")
    draw_row(deploy, 0.34, COLORS["green"], "#F0FDF4", "Real inference")

    bridge = FancyArrowPatch(
        (0.90, 0.59),
        (0.50, 0.45),
        connectionstyle="arc3,rad=-0.18",
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.4,
        color=COLORS["orange"],
    )
    ax.add_patch(bridge)
    ax.text(
        0.69,
        0.50,
        "distill simulator sensing\ninto deployable scorer",
        ha="center",
        va="center",
        fontsize=10,
        color=COLORS["orange"],
    )
    ax.text(
        0.5,
        0.10,
        "Training may render candidate views. Real inference scores all candidates from the current observation only, then executes one selected motion.",
        ha="center",
        va="center",
        fontsize=11,
        color=COLORS["dark"],
    )
    ax.text(
        0.5,
        0.035,
        "Deploy score uses predicted success/readiness/residual/uncertainty plus directly computed motion cost.",
        ha="center",
        va="center",
        fontsize=10,
        color=COLORS["gray"],
    )
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_sample_trajectory(record: dict, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    trajectory = record["trajectory"]
    xs = [pose_xy(step)[0] for step in trajectory]
    ys = [pose_xy(step)[1] for step in trajectory]
    ax.plot(xs, ys, "-o", color=COLORS["blue"], linewidth=2.5, markersize=7, label="executed pose")
    for step in trajectory:
        x, y = pose_xy(step)
        yaw = float(step["world_pose"][2])
        add_heading_arrow(ax, x, y, yaw, COLORS["blue"])
        ax.text(x, y + 0.018, f"s{step['refine_index']}", ha="center", fontsize=9, color=COLORS["dark"])
    for step in trajectory:
        candidates = step.get("candidate_sensing", [])
        for candidate in candidates:
            if not candidate.get("collision_free", False):
                continue
            cx, cy, _ = candidate["world_pose"]
            selected = bool(candidate.get("selected"))
            ax.scatter(
                [cx],
                [cy],
                s=95 if selected else 42,
                marker="*" if selected else "o",
                color=COLORS["green"] if selected else COLORS["light_gray"],
                edgecolor=COLORS["dark"] if selected else "white",
                linewidth=0.8,
                alpha=0.95 if selected else 0.75,
                zorder=4 if selected else 2,
            )
    if "final_xy_m" in record:
        ax.set_title(
            f"Sample {record['sample_index']} WM-sensing trajectory\n"
            f"final {record['final_xy_m'] * 100:.1f} cm / {record['final_yaw_deg']:.1f} deg",
            fontsize=13,
            weight="bold",
        )
    ax.set_xlabel("world x (m)")
    ax.set_ylabel("world y (m)")
    ax.grid(True, color=COLORS["light_gray"], linewidth=0.8)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_candidate_scores(record: dict, output: Path) -> None:
    steps = [step for step in record["trajectory"] if step.get("candidate_sensing")]
    if not steps:
        raise ValueError("Record has no candidate_sensing steps")
    fig, axes = plt.subplots(len(steps), 1, figsize=(8.2, 3.2 * len(steps)), sharex=False)
    if len(steps) == 1:
        axes = [axes]
    for ax, step in zip(axes, steps):
        candidates = step["candidate_sensing"]
        labels = [
            "cur" if candidate["source"] == "current" else f"{candidate['proposal_scale']:.2g}x"
            for candidate in candidates
        ]
        scores = [candidate.get("score", np.nan) for candidate in candidates]
        colors = []
        for candidate in candidates:
            if not candidate.get("collision_free", False):
                colors.append(COLORS["red"])
            elif candidate.get("selected", False):
                colors.append(COLORS["green"])
            else:
                colors.append(COLORS["gray"])
        ax.bar(np.arange(len(candidates)), scores, color=colors, width=0.68)
        ax.set_xticks(np.arange(len(candidates)), labels)
        ax.set_ylabel("score")
        ax.set_title(f"refine step {step['refine_index']}: candidate sensing score", fontsize=12, weight="bold")
        ax.grid(axis="y", color=COLORS["light_gray"], linewidth=0.8)
        for idx, candidate in enumerate(candidates):
            if not candidate.get("collision_free", False):
                ax.text(idx, 0.02, "collision", rotation=90, ha="center", va="bottom", fontsize=8, color=COLORS["red"])
            elif candidate.get("selected", False):
                ax.text(idx, scores[idx] + 0.04, "selected", ha="center", va="bottom", fontsize=9, color=COLORS["green"])
    axes[-1].set_xlabel("candidate")
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_signal_evolution(record: dict, output: Path) -> None:
    trajectory = record["trajectory"]
    steps = np.asarray([step["refine_index"] for step in trajectory])
    xy = np.asarray([step["xy_error_m"] * 100.0 for step in trajectory])
    yaw = np.asarray([step["yaw_error_deg"] for step in trajectory])
    gate = np.asarray([step["continue_probability"] for step in trajectory])
    residual = np.asarray([step["predicted_delta_norm"] for step in trajectory])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].plot(steps, xy, "-o", color=COLORS["blue"], label="XY cm")
    axes[0].plot(steps, yaw, "-o", color=COLORS["orange"], label="yaw deg")
    axes[0].set_title("true error for analysis", weight="bold")
    axes[0].set_xlabel("refine step")
    axes[0].legend(frameon=False)
    axes[1].plot(steps, gate, "-o", color=COLORS["green"])
    axes[1].axhline(0.5, color=COLORS["gray"], linestyle="--", linewidth=1)
    axes[1].set_ylim(-0.03, 1.05)
    axes[1].set_title("continue gate", weight="bold")
    axes[1].set_xlabel("refine step")
    axes[2].plot(steps, residual, "-o", color=COLORS["cyan"])
    axes[2].set_title("predicted residual norm", weight="bold")
    axes[2].set_xlabel("refine step")
    for ax in axes:
        ax.grid(True, color=COLORS["light_gray"], linewidth=0.8)
    fig.suptitle(f"Sample {record['sample_index']} sensing signals", fontsize=13, weight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_n5_summary(records: list[dict], output: Path) -> None:
    sample_ids = [record["sample_index"] for record in records]
    initial_xy = np.asarray([record["trajectory"][0]["xy_error_m"] * 100.0 for record in records])
    final_xy = np.asarray([record["final_xy_m"] * 100.0 for record in records])
    initial_yaw = np.asarray([record["trajectory"][0]["yaw_error_deg"] for record in records])
    final_yaw = np.asarray([record["final_yaw_deg"] for record in records])
    x = np.arange(len(records))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].bar(x - width / 2, initial_xy, width, color=COLORS["gray"], label="initial")
    axes[0].bar(x + width / 2, final_xy, width, color=COLORS["blue"], label="final")
    axes[0].axhline(5, color=COLORS["green"], linestyle="--", linewidth=1.4, label="5 cm")
    axes[0].set_ylabel("XY error (cm)")
    axes[0].set_title("XY refinement", weight="bold")
    axes[1].bar(x - width / 2, initial_yaw, width, color=COLORS["gray"], label="initial")
    axes[1].bar(x + width / 2, final_yaw, width, color=COLORS["orange"], label="final")
    axes[1].axhline(10, color=COLORS["green"], linestyle="--", linewidth=1.4, label="10 deg")
    axes[1].set_ylabel("yaw error (deg)")
    axes[1].set_title("Yaw refinement", weight="bold")
    for ax in axes:
        ax.set_xticks(x, [str(value) for value in sample_ids])
        ax.set_xlabel("sample index")
        ax.grid(axis="y", color=COLORS["light_gray"], linewidth=0.8)
        ax.legend(frameon=False)
    fig.suptitle("Safe libero_90 WM-sensing n=5", fontsize=13, weight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--records",
        default="results/gam_delta_pose_libero90_wm_sensing_n5.jsonl",
        help="WM-sensing JSONL records",
    )
    parser.add_argument(
        "--output-dir",
        default="docs/figures/wm_sensing_report",
        help="Directory for generated figures",
    )
    args = parser.parse_args()
    records_path = Path(args.records).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(records_path)
    sample = records[0]
    draw_pipeline(output_dir / "wm_sensing_pipeline.png")
    draw_sample_trajectory(sample, output_dir / "wm_sensing_sample0_trajectory.png")
    draw_candidate_scores(sample, output_dir / "wm_sensing_sample0_candidate_scores.png")
    draw_signal_evolution(sample, output_dir / "wm_sensing_sample0_signals.png")
    draw_n5_summary(records, output_dir / "wm_sensing_n5_summary.png")
    for path in sorted(output_dir.glob("wm_sensing_*.png")):
        print(path)


if __name__ == "__main__":
    main()
