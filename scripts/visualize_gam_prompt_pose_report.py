"""Generate report figures for prompt/pose-conditioned GAM JEPA experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


METHODS = {
    "Delta": "gam_delta_pose_libero90_delta_matched_n25_r2.metrics.json",
    "JEPA progress": "gam_delta_pose_libero90_wm_gam_prompt_pose_progress_n25.metrics.json",
    "JEPA value/rank": "gam_delta_pose_libero90_wm_gam_prompt_pose_rank_n25.metrics.json",
    "Hybrid": "gam_delta_pose_libero90_wm_gam_prompt_pose_hybrid05_n25.metrics.json",
    "Value fallback": "gam_delta_pose_libero90_wm_gam_prompt_pose_value_fallback01_n25.metrics.json",
    "Pose branch": "gam_delta_pose_libero90_wm_gam_prompt_pose_rank_posebranch_n25.metrics.json",
}

COLORS = {
    "Delta": "#4C78A8",
    "JEPA progress": "#2A9D8F",
    "JEPA value/rank": "#E76F51",
    "Hybrid": "#F2C14E",
    "Value fallback": "#8E6C8A",
    "Pose branch": "#8D99AE",
}


def load_metrics(results_dir: Path) -> dict[str, dict]:
    return {
        name: json.loads((results_dir / filename).read_text())
        for name, filename in METHODS.items()
    }


def annotate_bars(ax, bars, fmt: str) -> None:
    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=8,
        )


def overall_comparison(metrics: dict[str, dict], output: Path) -> None:
    names = list(metrics)
    colors = [COLORS[name] for name in names]
    values = {
        "Final XY error (cm)": [metrics[n]["xy_mean_m"] * 100 for n in names],
        "Final yaw error (deg)": [metrics[n]["yaw_mean_deg"] for n in names],
        "Strict success (%)": [metrics[n]["within_5cm_10deg"] * 100 for n in names],
        "Lenient success (%)": [metrics[n]["within_10cm_20deg"] * 100 for n in names],
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, (title, data) in zip(axes.flat, values.items()):
        bars = ax.bar(np.arange(len(names)), data, color=colors, width=0.72)
        annotate_bars(ax, bars, "{:.1f}")
        ax.set_title(title, fontsize=12, weight="bold")
        ax.set_xticks(np.arange(len(names)), names, rotation=24, ha="right")
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=0.16)
    fig.suptitle("LIBERO-90 Held-Out Multi-Task Evaluation (n=25, max refines=2)", fontsize=15, weight="bold")
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def per_task_comparison(metrics: dict[str, dict], output: Path) -> None:
    selected = ["Delta", "JEPA progress", "JEPA value/rank"]
    task_keys = sorted(
        metrics["Delta"]["by_task"], key=lambda value: int(value.rsplit("_", 1)[-1])
    )
    task_labels = [key.replace("libero_90/", "") for key in task_keys]
    x = np.arange(len(task_keys))
    width = 0.25
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    for method_index, method in enumerate(selected):
        task_data = metrics[method]["by_task"]
        offset = (method_index - 1) * width
        strict = [task_data[key]["within_5cm_10deg"] * 100 for key in task_keys]
        xy = [task_data[key]["xy_mean_m"] * 100 for key in task_keys]
        axes[0].bar(x + offset, strict, width, label=method, color=COLORS[method])
        axes[1].bar(x + offset, xy, width, label=method, color=COLORS[method])
    axes[0].set_title("Strict Success by Held-Out Task", weight="bold")
    axes[0].set_ylabel("Success (%)")
    axes[0].set_ylim(0, 110)
    axes[1].set_title("Final XY Error by Held-Out Task", weight="bold")
    axes[1].set_ylabel("Error (cm)")
    for ax in axes:
        ax.set_xticks(x, task_labels)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.005, 1.0))
    fig.suptitle("Where Prompt/Pose JEPA Helps and Where Ranking Has Long Tails", fontsize=15, weight="bold")
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pipeline_figure(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(15, 6.5))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 7)
    ax.axis("off")

    def box(x, y, w, h, text, color, subtitle=None):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            linewidth=1.4,
            edgecolor=color,
            facecolor=color + "18",
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.58, text, ha="center", va="center", fontsize=10, weight="bold")
        if subtitle:
            ax.text(x + w / 2, y + h * 0.25, subtitle, ha="center", va="center", fontsize=8, color="#454545")

    def arrow(x1, y1, x2, y2, color="#444444"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, linewidth=1.3, color=color))

    ax.text(0.2, 6.55, "Offline JEPA training (simulator render allowed)", fontsize=13, weight="bold", color="#7A3E2F")
    box(0.3, 4.85, 2.2, 1.05, "Current image", "#4C78A8")
    box(3.1, 4.85, 2.35, 1.05, "GAM student_da3", "#2A9D8F", "early visual tokens")
    box(3.1, 3.35, 2.35, 1.05, "Sampled delta pose", "#F2C14E", "dx, dy, sin/cos yaw")
    box(6.1, 4.15, 2.45, 1.25, "GAM future_predictor", "#E76F51", "prompt + explicit pose token")
    box(6.1, 2.75, 2.45, 1.0, "Task prompt", "#8E6C8A", "native T5 token sequence")
    box(9.2, 4.15, 2.2, 1.25, "Predicted future latent", "#E76F51")
    box(12.15, 5.2, 2.25, 1.05, "Rendered future image", "#4C78A8", "training teacher only")
    box(12.15, 3.55, 2.25, 1.05, "GAM student_da3", "#2A9D8F", "stop-gradient target")
    ax.text(10.75, 2.92, "JEPA latent loss", fontsize=10, weight="bold", color="#7A3E2F")
    arrow(2.5, 5.38, 3.1, 5.38)
    arrow(5.45, 5.28, 6.1, 4.95)
    arrow(5.45, 3.88, 6.1, 4.48)
    arrow(7.33, 3.75, 7.33, 4.15)
    arrow(8.55, 4.78, 9.2, 4.78)
    arrow(13.28, 5.2, 13.28, 4.6)
    arrow(12.15, 4.02, 11.4, 3.1)
    arrow(10.3, 4.15, 10.65, 3.1)

    ax.text(0.2, 2.0, "Deployment / evaluation (candidate render count = 0)", fontsize=13, weight="bold", color="#235E55")
    box(0.3, 0.25, 2.4, 1.05, "Current image + prompt", "#4C78A8")
    box(3.35, 0.25, 2.25, 1.05, "K delta proposals", "#F2C14E")
    box(6.25, 0.25, 2.45, 1.05, "K GAM latent rollouts", "#E76F51")
    box(9.35, 0.25, 2.25, 1.05, "Value / rank", "#8E6C8A")
    box(12.25, 0.25, 2.15, 1.05, "Execute one pose", "#2A9D8F")
    arrow(2.7, 0.78, 3.35, 0.78)
    arrow(5.6, 0.78, 6.25, 0.78)
    arrow(8.7, 0.78, 9.35, 0.78)
    arrow(11.6, 0.78, 12.25, 0.78)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="docs/figures/gam_prompt_pose")
    args = parser.parse_args()
    results_dir = Path(args.results_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics(results_dir)
    overall_comparison(metrics, output_dir / "gam_prompt_pose_n25_overall.png")
    per_task_comparison(metrics, output_dir / "gam_prompt_pose_n25_per_task.png")
    pipeline_figure(output_dir / "gam_prompt_pose_pipeline.png")
    print(output_dir)


if __name__ == "__main__":
    main()
