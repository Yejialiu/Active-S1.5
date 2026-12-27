#!/usr/bin/env python3
"""Plot preliminary evidence for view-robust mobile human sensing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "baseline": "#B4BDC8",
    "ours": "#5479B5",
    "grid": "#D9DDE3",
    "text": "#111111",
}


def build_figure(data: dict) -> plt.Figure:
    moving = data["metrics"]["moving_camera_uav"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.edgecolor": "#9AA7B3",
            "axes.labelcolor": COLORS["text"],
            "xtick.color": COLORS["text"],
            "ytick.color": COLORS["text"],
            "text.color": COLORS["text"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax_stream = plt.subplots(figsize=(6.4, 4.0))

    # Moving-camera trajectories are a direct proxy for the viewpoint changes
    # introduced when a mobile robot repositions around a person.
    labels = ["Side-follow", "Horizontal\norbit", "Vertical\nmotion", "Mixed"]
    wham = np.asarray(moving["wham_pa_mpjpe_mm"], dtype=float)
    movid = np.asarray(moving["movid_pa_mpjpe_mm"], dtype=float)
    x = np.arange(len(labels))
    width = 0.34
    bars_wham = ax_stream.bar(
        x - width / 2,
        wham,
        width=width,
        color=COLORS["baseline"],
        edgecolor=COLORS["baseline"],
        linewidth=0.5,
        label="WHAM",
    )
    bars_movid = ax_stream.bar(
        x + width / 2,
        movid,
        width=width,
        color=COLORS["ours"],
        edgecolor=COLORS["ours"],
        linewidth=0.5,
        label="MoViD (ours)",
    )
    ax_stream.set_ylim(0, 36)
    ax_stream.set_ylabel("PA-MPJPE (mm)", fontsize=15, fontweight="bold")
    ax_stream.set_xticks(x, labels)
    ax_stream.tick_params(axis="x", labelsize=11.5, width=1.2)
    ax_stream.tick_params(axis="y", labelsize=12, width=1.2)
    ax_stream.grid(axis="y", color=COLORS["grid"], linewidth=0.8, linestyle="--", alpha=0.75)
    ax_stream.set_axisbelow(True)
    ax_stream.spines[["top", "right"]].set_visible(False)
    ax_stream.spines[["left", "bottom"]].set_linewidth(1.4)
    ax_stream.spines[["left", "bottom"]].set_color("black")
    for bars, bold in ((bars_wham, False), (bars_movid, True)):
        for bar in bars:
            value = bar.get_height()
            ax_stream.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.45,
                f"{value:.0f}",
                ha="center",
                va="bottom",
                fontsize=11.5,
                fontweight="bold" if bold else "normal",
            )
    ax_stream.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=11,
    )
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.23, top=0.86)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("results/preliminary_human_active_sensing.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/figures/human_active_sensing"),
    )
    args = parser.parse_args()

    with args.data.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure(data)
    stem = args.output_dir / "preliminary_view_robust_perception"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
