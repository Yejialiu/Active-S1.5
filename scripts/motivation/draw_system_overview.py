"""
Redraw Slide 9 System Overview of:
  /data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_15_2.pptx

Visual style strictly following Figure 6 (MoViD, SenSys '26):
  - Soft pastel borderless rounded regions (2-row center layout):
      Left: Input (soft gray, vertical Open-Vocabulary Segmentation trapezoid)
      Top-Center: ① Explicit 3D Completion (soft peach)
      Bottom-Center-Left: ② Active Angle Regulation (soft sage green)
      Bottom-Center-Right: ③ 3D Execution Trigger (soft warm cream)
      Right: Output (soft sky blue)
  - Crisp geometric solid triangular arrowheads, real robot arm icon, zero formulas, zero abbreviations.
"""
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon, Ellipse, Wedge
)
import pptx
from pptx.util import Inches


PPT_PATH = "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_15_2.pptx"
PPT_BAK = "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_15_2.bak.pptx"
OUT_DIR = "/data/yjliu/robot/NWMM/results/motivation/figures"
OUT_PNG = os.path.join(OUT_DIR, "system_overview_v2.png")
OUT_PDF = os.path.join(OUT_DIR, "system_overview_v2.pdf")
ROBOT_ARM_ICON = "/data/yjliu/robot/NWMM/results/motivation/figures/icons8-robot-arm-100.png"

# MoViD-inspired pastel borderless region fills
C_GRAY_BG = "#ECEFF2"
C_PEACH_BG = "#F6E7DC"
C_GREEN_BG = "#E2EFE2"
C_CREAM_BG = "#F9F0D6"
C_BLUE_BG = "#DFECF7"

# Model trapezoid & accents
C_TRAP_FC = "#B3C7DD"
C_TRAP_EC = "#3B4D63"
C_INK = "#1E293B"
C_MUTED = "#475569"
C_NAVY = "#1B365D"
C_BLUE = "#2B6EA5"
C_BLUE_LIGHT = "#D6E8F8"
C_TEAL = "#2A8C72"
C_ORANGE = "#D96B27"
C_ORANGE_LIGHT = "#FDEBD9"
C_RED = "#C0392B"
C_GREEN = "#27854A"
C_OBS = "#8E9BAA"


def panel(ax, x, y, w, h, fc, r=0.22, zorder=1):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor="none", linewidth=0, zorder=zorder
    )
    ax.add_patch(p)
    return p


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="none", lw=0.9, r=0.10, ls="-", zorder=3):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(p)
    return p


def h_trapezoid(ax, cx, cy, w, h_left, h_right, text, fc=C_TRAP_FC, ec=C_TRAP_EC, fs=7.8, zorder=5):
    """Horizontal trapezoid (Left -> Right)."""
    pts = [
        (cx - w / 2, cy + h_left / 2),
        (cx + w / 2, cy + h_right / 2),
        (cx + w / 2, cy - h_right / 2),
        (cx - w / 2, cy - h_left / 2),
    ]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=1.15, zorder=zorder)
    ax.add_patch(poly)
    ax.text(
        cx, cy, text, ha="center", va="center",
        fontsize=fs, fontweight="bold", color=C_INK,
        family="DejaVu Sans", linespacing=1.16, zorder=zorder + 1,
    )
    return poly


def v_trapezoid(ax, cx, cy, w_top, w_bot, h, text, fc=C_TRAP_FC, ec=C_TRAP_EC, fs=7.5, zorder=5):
    """Vertical trapezoid (Top -> Bottom)."""
    pts = [
        (cx - w_top / 2, cy + h / 2),
        (cx + w_top / 2, cy + h / 2),
        (cx + w_bot / 2, cy - h / 2),
        (cx - w_bot / 2, cy - h / 2),
    ]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=1.15, zorder=zorder)
    ax.add_patch(poly)
    ax.text(
        cx, cy, text, ha="center", va="center",
        fontsize=fs, fontweight="bold", color=C_INK,
        family="DejaVu Sans", linespacing=1.16, zorder=zorder + 1,
    )
    return poly


def arrow(ax, p1, p2, color=C_INK, lw=1.6, ls="-", rad=0.0, head_len=0.14, head_w=0.11, zorder=7):
    """Crisp arrow with a solid, sharp isosceles triangular arrowhead."""
    if abs(rad) < 1e-6:
        p1 = np.array(p1, dtype=float)
        p2 = np.array(p2, dtype=float)
        vec = p2 - p1
        dist = float(np.linalg.norm(vec))
        if dist < 1e-6:
            return None
        u = vec / dist
        n = np.array([-u[1], u[0]])
        hl = min(head_len, dist * 0.55)
        hw = head_w * (hl / head_len)
        base = p2 - hl * u
        shaft_end = p2 - hl * 0.85 * u
        if dist > hl * 0.9:
            ax.plot([p1[0], shaft_end[0]], [p1[1], shaft_end[1]],
                    color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=zorder)
        tri = Polygon(
            [p2, base + (hw / 2.0) * n, base - (hw / 2.0) * n],
            closed=True, facecolor=color, edgecolor="none", zorder=zorder + 1
        )
        ax.add_patch(tri)
        return tri
    else:
        arr = FancyArrowPatch(
            p1, p2,
            arrowstyle="-|>,head_length=5.5,head_width=3.6",
            shrinkA=0, shrinkB=0,
            color=color, linewidth=lw, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
            zorder=zorder,
        )
        ax.add_patch(arr)
        return arr


def num_title(ax, x, y, num_str, title_str, fs=10.2, zorder=5):
    r = 0.165
    ax.add_patch(Circle((x + r, y), r, fc="#FFFFFF", ec=C_INK, lw=1.2, zorder=zorder))
    ax.text(x + r, y, num_str, ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_INK, family="DejaVu Sans", zorder=zorder + 1)
    ax.text(x + 2 * r + 0.10, y, title_str, ha="left", va="center", fontsize=fs, fontweight="bold", color=C_INK, family="DejaVu Sans", zorder=zorder + 1)


def draw_camera_icon(ax, cx, cy, scale=1.0, zorder=6):
    w, h = 0.40 * scale, 0.26 * scale
    rbox(ax, cx - w / 2, cy - h / 2, w, h, fc=C_INK, ec="none", r=0.05 * scale, zorder=zorder)
    ax.add_patch(Rectangle((cx - 0.10 * scale, cy + h / 2 - 0.01), 0.20 * scale, 0.07 * scale, fc=C_INK, ec="none", zorder=zorder))
    ax.add_patch(Circle((cx, cy), 0.08 * scale, fc="#FFFFFF", ec=C_INK, lw=0.8, zorder=zorder + 1))
    ax.add_patch(Circle((cx, cy), 0.04 * scale, fc=C_INK, ec="none", zorder=zorder + 2))


def draw_rgbd_stack(ax, x, y, zorder=5):
    offsets = [(0.0, 0.14), (0.14, 0.07), (0.28, 0.0)]
    colors = ["#CBD5E1", "#94A3B8", "#FFFFFF"]
    for idx, ((ox, oy), fc) in enumerate(zip(offsets, colors)):
        fx, fy = x + ox, y + oy
        rbox(ax, fx, fy, 0.72, 0.62, fc=fc, ec="#475569", lw=0.85, r=0.05, zorder=zorder + idx * 2)
        if idx == 2:
            ax.add_patch(Rectangle((fx + 0.06, fy + 0.07), 0.60, 0.15, fc="#E2E8F0", ec="none", zorder=zorder + 6))
            ax.add_patch(Rectangle((fx + 0.10, fy + 0.22), 0.18, 0.30, fc=C_OBS, ec="#64748B", lw=0.6, zorder=zorder + 6))
            rbox(ax, fx + 0.36, fy + 0.22, 0.26, 0.24, fc=C_BLUE, ec=C_NAVY, lw=0.7, r=0.04, zorder=zorder + 6)


def draw_seg_mask_icon(ax, x, y, w=0.96, h=0.80, zorder=5):
    rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#64748B", lw=0.9, r=0.07, zorder=zorder)
    ax.add_patch(Rectangle((x + 0.06, y + 0.09), w - 0.12, 0.18, fc="#E2E8F0", ec="none", zorder=zorder + 1))
    ax.add_patch(Rectangle((x + 0.12, y + 0.27), 0.25, 0.42, fc=C_OBS, ec="#475569", lw=0.7, zorder=zorder + 1))
    rbox(ax, x + 0.46, y + 0.27, 0.38, 0.35, fc=C_BLUE, ec=C_NAVY, lw=0.8, r=0.04, zorder=zorder + 1)


def draw_voxel_grid_with_rays(ax, gx, gy, cell=0.30, zorder=5):
    grid = [
        ["free", "free", "free", "free"],
        ["obs",  "obs",  "tgt1", "free"],
        ["obs",  "tgt2", "tgt3", "unk"],
        ["free", "unk",  "unk",  "unk"],
    ]
    cmap = {
        "free": "#F8FAFC",
        "obs":  C_OBS,
        "tgt1": "#5B9BD5",
        "tgt2": C_BLUE,
        "tgt3": C_NAVY,
    }
    for r in range(4):
        for c in range(4):
            val = grid[r][c]
            cx = gx + c * cell
            cy = gy + r * cell
            if val == "unk":
                ax.add_patch(Rectangle((cx, cy), cell - 0.022, cell - 0.022,
                                       fc=C_ORANGE_LIGHT, ec=C_ORANGE, lw=0.9, ls="--", zorder=zorder))
                ax.text(cx + (cell - 0.022) / 2, cy + (cell - 0.022) / 2, "?",
                        ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_ORANGE, zorder=zorder + 1)
            else:
                ax.add_patch(Rectangle((cx, cy), cell - 0.022, cell - 0.022,
                                       fc=cmap[val], ec="#FFFFFF", lw=0.8, zorder=zorder))
    c1 = (gx + 0.14, gy - 0.14)
    c2 = (gx + 1.00, gy - 0.14)
    vt = (gx + 2.45 * cell, gy + 2.45 * cell)
    ax.plot([c1[0], vt[0]], [c1[1], vt[1]], color=C_ORANGE, lw=1.15, ls=":", zorder=zorder + 2)
    ax.plot([c2[0], vt[0]], [c2[1], vt[1]], color=C_ORANGE, lw=1.15, ls=":", zorder=zorder + 2)
    ax.add_patch(Circle(c1, 0.044, fc=C_NAVY, ec="white", lw=0.6, zorder=zorder + 3))
    ax.add_patch(Circle(c2, 0.044, fc=C_NAVY, ec="white", lw=0.6, zorder=zorder + 3))


def draw_deficit_heatmap(ax, gx, gy, cell=0.275, zorder=5):
    vals = [
        ["#E6F0FA", "#CBD5E1", "#FDEBD9"],
        ["#CBD5E1", "#F6AD55", "#DD6B20"],
        ["#FDEBD9", "#DD6B20", "#C05621"],
    ]
    for r in range(3):
        for c in range(3):
            ax.add_patch(Rectangle((gx + c * cell, gy + r * cell), cell - 0.02, cell - 0.02,
                                   fc=vals[r][c], ec="#FFFFFF", lw=0.7, zorder=zorder))


def draw_robot_arm_icon(ax, cx, cy, size=1.02, zorder=5):
    img = plt.imread(ROBOT_ARM_ICON)
    half = size / 2.0
    ax.imshow(
        img,
        extent=[cx - half, cx + half, cy - half, cy + half],
        interpolation="bilinear",
        zorder=zorder,
    )


def draw_overview():
    os.makedirs(OUT_DIR, exist_ok=True)

    W, H = 16.0, 5.68
    fig, ax = plt.subplots(figsize=(W, H), dpi=300)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    panel_top = 5.48

    # =========================================================================
    # 1. LEFT PANEL: INPUT (soft gray, sleek vertical layout w/ Open-Vocab Seg)
    # =========================================================================
    px0, py0, pw0, ph0 = 0.14, 0.18, 2.38, panel_top - 0.18
    in_cx = px0 + pw0 / 2
    panel(ax, px0, py0, pw0, ph0, fc=C_GRAY_BG, r=0.22, zorder=1)
    ax.text(in_cx, py0 + ph0 - 0.26, "Input", ha="center", va="center",
            fontsize=11.0, fontweight="bold", color=C_INK, family="DejaVu Sans", zorder=5)

    # Top: Onboard RGB-D camera + stacked frames
    draw_camera_icon(ax, px0 + 0.44, py0 + 4.46, scale=0.86, zorder=6)
    draw_rgbd_stack(ax, px0 + 0.78, py0 + 4.10, zorder=5)
    ax.text(in_cx, py0 + 3.92, "Onboard RGB-D (Body & Wrist)", ha="center", va="center",
            fontsize=6.9, color=C_MUTED, family="DejaVu Sans", zorder=5)

    # Task Instruction pill
    rbox(ax, px0 + 0.20, py0 + 3.36, pw0 - 0.40, 0.40, fc="#FFFFFF", ec="none", r=0.10, zorder=4)
    ax.text(in_cx, py0 + 3.56, "Task Instruction (Language)", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=C_INK, family="DejaVu Sans", zorder=5)

    # Down arrow -> Vertical Open-Vocabulary Segmentation TRAPEZOID (nicely shaped!)
    arrow(ax, (in_cx, py0 + 3.33), (in_cx, py0 + 3.06), color=C_INK, lw=1.55, head_len=0.12, head_w=0.10)
    seg_cy = py0 + 2.66
    v_trapezoid(
        ax, in_cx, seg_cy,
        w_top=1.98, w_bot=1.46, h=0.74,
        text="Open-Vocabulary\nSegmentation", fs=7.4, zorder=5
    )

    # Robot Pose card
    rbox(ax, px0 + 0.20, py0 + 1.24, pw0 - 0.40, 0.76, fc="#FFFFFF", ec="none", r=0.12, zorder=4)
    ax_cx, ax_cy = px0 + 0.56, py0 + 1.54
    arrow(ax, (ax_cx, ax_cy), (ax_cx + 0.28, ax_cy), color=C_RED, lw=1.45, head_len=0.08, head_w=0.07, zorder=6)
    arrow(ax, (ax_cx, ax_cy), (ax_cx, ax_cy + 0.28), color=C_GREEN, lw=1.45, head_len=0.08, head_w=0.07, zorder=6)
    arrow(ax, (ax_cx, ax_cy), (ax_cx - 0.16, ax_cy - 0.14), color=C_BLUE, lw=1.45, head_len=0.08, head_w=0.07, zorder=6)
    ax.text(px0 + 1.48, py0 + 1.62, "Robot Pose\n(Base & Arm)", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=C_INK, family="DejaVu Sans", linespacing=1.22, zorder=5)

    # Frozen Policy card
    rbox(ax, px0 + 0.20, py0 + 0.28, pw0 - 0.40, 0.78, fc="#D9E6F2", ec="none", r=0.12, zorder=4)
    ax.text(in_cx, py0 + 0.67, "Frozen Policy\n(Manipulation)", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C_NAVY, family="DejaVu Sans", linespacing=1.22, zorder=5)

    # =========================================================================
    # 2. TOP-CENTER PANEL: ① EXPLICIT 3D COMPLETION (soft peach, wide, L -> R)
    # =========================================================================
    m1_x, m1_y, m1_w, m1_h = 2.82, 2.98, 10.76, panel_top - 2.98
    panel(ax, m1_x, m1_y, m1_w, m1_h, fc=C_PEACH_BG, r=0.22, zorder=1)
    num_title(ax, m1_x + 0.20, m1_y + m1_h - 0.26, "1", "Explicit 3D Completion")

    row1_y = 4.10

    # (a) Target & Obstacle Masks
    draw_seg_mask_icon(ax, m1_x + 0.34, row1_y - 0.40, w=0.98, h=0.80, zorder=5)
    ax.text(m1_x + 0.83, row1_y - 0.62, "Target & Obstacle\nMasks", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C_MUTED, family="DejaVu Sans", linespacing=1.15, zorder=5)

    # Arrow -> Sparse 3D Voxel Grid + Rays
    arrow(ax, (m1_x + 1.38, row1_y), (m1_x + 2.12, row1_y), color=C_INK, lw=1.6)
    ax.text(m1_x + 1.73, row1_y + 0.25, "Back-\nproject", ha="center", va="center",
            fontsize=7.0, color=C_MUTED, family="DejaVu Sans", linespacing=1.1, zorder=5)
    draw_voxel_grid_with_rays(ax, m1_x + 2.22, row1_y - 0.46, cell=0.30, zorder=5)
    ax.text(m1_x + 2.82, row1_y - 0.80, "2.5 cm Voxels & Rays", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=C_INK, family="DejaVu Sans", zorder=5)

    # Arrow -> 3D Deficit Prior Net TRAPEZOID (Left -> Right)
    arrow(ax, (m1_x + 3.52, row1_y), (m1_x + 4.14, row1_y), color=C_INK, lw=1.6)
    h_trapezoid(
        ax, m1_x + 5.00, row1_y,
        w=1.64, h_left=1.20, h_right=0.80,
        text="3D Deficit\nEstimator", fs=8.2, zorder=5
    )

    # Arrow -> Output pair: Fused 3D Voxels + 3D Deficit Map
    arrow(ax, (m1_x + 5.88, row1_y), (m1_x + 6.46, row1_y), color=C_INK, lw=1.6)

    # Output 1a: Fused 3D Voxels
    rbox(ax, m1_x + 6.52, row1_y - 0.56, 1.94, 1.12, fc="#FFFFFF", ec="none", r=0.12, zorder=4)
    for bi, (bc, bw, bl) in enumerate([(C_BLUE, 1.02, "Target"), (C_OBS, 0.86, "Obstacle"), (C_ORANGE, 0.70, "Rays")]):
        by = row1_y + 0.24 - bi * 0.30
        rbox(ax, m1_x + 6.64, by, bw, 0.17, fc=bc, ec="none", r=0.04, zorder=5)
        ax.text(m1_x + 6.64 + bw + 0.06, by + 0.085, bl, ha="left", va="center", fontsize=6.9, color=C_MUTED, zorder=5)
    ax.text(m1_x + 7.49, row1_y - 0.76, "Fused 3D Voxels", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=C_INK, family="DejaVu Sans", zorder=5)

    # Output 1b: 3D Deficit Map
    rbox(ax, m1_x + 8.68, row1_y - 0.56, 1.76, 1.12, fc="#FFFFFF", ec="none", r=0.12, zorder=4)
    draw_deficit_heatmap(ax, m1_x + 9.15, row1_y - 0.39, cell=0.275, zorder=5)
    ax.text(m1_x + 9.56, row1_y - 0.76, "3D Deficit Map", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=C_INK, family="DejaVu Sans", zorder=5)

    # =========================================================================
    # 3. BOTTOM-LEFT PANEL: ② ACTIVE ANGLE REGULATION (soft sage green, L -> R)
    # =========================================================================
    m2_x, m2_y, m2_w, m2_h = 2.82, 0.18, 5.62, 2.58
    panel(ax, m2_x, m2_y, m2_w, m2_h, fc=C_GREEN_BG, r=0.22, zorder=1)
    num_title(ax, m2_x + 0.18, m2_y + m2_h - 0.26, "2", "Active Angle Regulation")

    row2_y = m2_y + 1.12

    # Left: Top-down active scan schematic
    sx, sy, sw, sh = m2_x + 0.18, m2_y + 0.22, 2.46, 1.82
    rbox(ax, sx, sy, sw, sh, fc="#FFFFFF", ec="none", r=0.12, zorder=3)
    ax.add_patch(Rectangle((sx + 0.14, sy + sh - 0.26), sw - 0.28, 0.15, fc="#E2E8F0", ec="#94A3B8", lw=0.7, zorder=4))
    ox, oy = sx + 0.78, sy + sh - 0.88
    ax.add_patch(Rectangle((ox, oy), 0.25, 0.62, fc=C_OBS, ec="#475569", lw=0.8, zorder=5))
    ax.text(ox + 0.125, oy + 0.31, "Obstacle", ha="center", va="center", rotation=90, fontsize=5.6, fontweight="bold", color="white", zorder=6)
    rbox(ax, ox + 0.30, sy + sh - 0.82, 0.40, 0.46, fc=C_ORANGE_LIGHT, ec=C_ORANGE, lw=0.95, ls="--", r=0.05, zorder=4)
    ax.text(ox + 0.50, sy + sh - 0.59, "?", ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_ORANGE, zorder=5)
    tx, ty = sx + 1.76, sy + sh - 0.54
    ax.add_patch(Polygon([(tx, ty + 0.15), (tx + 0.15, ty), (tx, ty - 0.15), (tx - 0.15, ty)],
                         fc=C_NAVY, ec="#FFFFFF", lw=0.9, zorder=6))
    ax.text(tx + 0.17, ty, "Target", ha="left", va="center", fontsize=6.7, fontweight="bold", color=C_NAVY, zorder=6)
    rx, ry = sx + 0.62, sy + 0.44
    ax.add_patch(Circle((rx, ry), 0.145, fc=C_BLUE, ec=C_NAVY, lw=1.1, zorder=7))
    ax.text(rx, ry, "R", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white", zorder=8)
    ax.add_patch(Wedge((rx, ry), 0.76, 38, 68, fc="#D6F0E8", ec=C_TEAL, lw=0.9, ls="--", alpha=0.85, zorder=4))
    ax.text(sx + 0.35, sy + 0.96, "Wrist\nSweep", ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_TEAL, zorder=7)
    arrow(ax, (rx + 0.16, ry - 0.02), (rx + 0.94, ry - 0.02), color=C_NAVY, lw=1.5, head_len=0.11, head_w=0.09, zorder=6)
    ax.text(rx + 0.55, ry - 0.15, "Side Shift", ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_NAVY, zorder=6)
    arrow(ax, (rx + 0.13, ry + 0.10), (sx + 1.92, sy + 0.80), color=C_BLUE, lw=1.6, rad=0.28, zorder=6)
    ax.text(sx + 2.10, sy + 0.54, "Orbit", ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_BLUE, zorder=6)
    ax.text(sx + sw / 2, sy + 0.09, "3D Map + Candidate Actions", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=C_MUTED, family="DejaVu Sans", zorder=7)

    # Arrow -> Cost-Aware Action Planner TRAPEZOID (Left -> Right!)
    arrow(ax, (sx + sw + 0.05, row2_y), (m2_x + 2.94, row2_y), color=C_INK, lw=1.55)
    h_trapezoid(
        ax, m2_x + 3.68, row2_y,
        w=1.40, h_left=1.16, h_right=0.76,
        text="Cost-Aware\nAction Planner", fs=7.5, zorder=5
    )

    # Arrow -> Output Sensing Action Card (right)
    arrow(ax, (m2_x + 4.42, row2_y), (m2_x + 4.68, row2_y), color=C_INK, lw=1.55)
    rbox(ax, m2_x + 4.72, row2_y - 0.54, 0.76, 1.08, fc="#FFFFFF", ec="none", r=0.11, zorder=4)
    ax.add_patch(Circle((m2_x + 4.92, row2_y + 0.12), 0.105, fc=C_BLUE, ec=C_NAVY, lw=0.9, zorder=5))
    arrow(ax, (m2_x + 5.04, row2_y + 0.16), (m2_x + 5.36, row2_y + 0.30), color=C_BLUE, lw=1.5, rad=-0.25, zorder=6)
    arrow(ax, (m2_x + 5.04, row2_y + 0.08), (m2_x + 5.36, row2_y - 0.02), color=C_TEAL, lw=1.3, ls="--", head_len=0.09, head_w=0.075, zorder=6)
    ax.text(m2_x + 5.10, row2_y - 0.30, "Sensing\nAction", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=C_INK, family="DejaVu Sans", linespacing=1.15, zorder=5)

    # =========================================================================
    # 4. BOTTOM-RIGHT PANEL: ③ 3D EXECUTION TRIGGER (soft warm cream, L -> R)
    # =========================================================================
    m3_x, m3_y, m3_w, m3_h = 8.66, 0.18, 4.92, 2.58
    panel(ax, m3_x, m3_y, m3_w, m3_h, fc=C_CREAM_BG, r=0.22, zorder=1)
    num_title(ax, m3_x + 0.18, m3_y + m3_h - 0.26, "3", "3D Execution Trigger")

    # Left: 3D Basin State graphic
    bx, by, bw, bh = m3_x + 0.18, m3_y + 0.26, 1.62, 1.74
    rbox(ax, bx, by, bw, bh, fc="#FFFFFF", ec="none", r=0.12, zorder=3)
    ell = Ellipse((bx + bw * 0.66, by + bh * 0.60), 0.86, 0.60, fc=C_BLUE_LIGHT, ec=C_BLUE, lw=1.15, ls="--", zorder=4)
    ax.add_patch(ell)
    for px, py in [(0.56, 0.60), (0.66, 0.72), (0.76, 0.56), (0.70, 0.48)]:
        ax.add_patch(Circle((bx + bw * px, by + bh * py), 0.036, fc="#93C5FD", ec="none", zorder=5))
    p_out = (bx + bw * 0.18, by + bh * 0.54)
    p_in = (bx + bw * 0.56, by + bh * 0.60)
    ax.add_patch(Circle(p_out, 0.058, fc="#FFFFFF", ec=C_NAVY, lw=1.3, zorder=6))
    ax.add_patch(Circle(p_in, 0.062, fc=C_NAVY, ec="#FFFFFF", lw=0.7, zorder=6))
    arrow(ax, (p_out[0] + 0.06, p_out[1] + 0.04), (p_in[0] - 0.06, p_in[1] + 0.03), color=C_NAVY, lw=1.45, rad=-0.24, zorder=6)
    ax.text(bx + bw / 2, by + 0.24, "3D Basin State", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C_NAVY, family="DejaVu Sans", zorder=6)

    # Arrow -> 3D Readiness Probe TRAPEZOID (Left -> Right!)
    arrow(ax, (bx + bw + 0.05, row2_y), (m3_x + 2.10, row2_y), color=C_INK, lw=1.55)
    h_trapezoid(
        ax, m3_x + 2.78, row2_y,
        w=1.30, h_left=1.14, h_right=0.74,
        text="3D Readiness\nPredictor", fs=7.5, zorder=5
    )

    # Arrow -> Ready? Diamond (right)
    arrow(ax, (m3_x + 3.46, row2_y), (m3_x + 3.74, row2_y), color=C_INK, lw=1.55)
    dm_cx = m3_x + 4.26
    dm_cy = row2_y
    dm_w, dm_h = 0.96, 0.74
    ax.add_patch(Polygon(
        [(dm_cx, dm_cy + dm_h / 2), (dm_cx + dm_w / 2, dm_cy),
         (dm_cx, dm_cy - dm_h / 2), (dm_cx - dm_w / 2, dm_cy)],
        fc=C_TRAP_FC, ec=C_TRAP_EC, lw=1.15, zorder=5
    ))
    ax.text(dm_cx, dm_cy, "Ready?", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=C_INK, family="DejaVu Sans", zorder=6)

    ax.text(dm_cx + 0.22, dm_cy + 0.56, "✗", ha="center", va="center", fontsize=12.5, fontweight="bold", color=C_RED, zorder=7)
    ax.text(dm_cx + 0.60, dm_cy - 0.22, "✓", ha="center", va="center", fontsize=13.0, fontweight="bold", color=C_GREEN, zorder=7)

    # =========================================================================
    # 5. RIGHT PANEL: OUTPUT (soft sky blue, borderless)
    # =========================================================================
    ox0, oy0, ow0, oh0 = 13.80, 0.18, 2.06, panel_top - 0.18
    panel(ax, ox0, oy0, ow0, oh0, fc=C_BLUE_BG, r=0.22, zorder=1)
    ax.text(ox0 + ow0 / 2, oy0 + oh0 - 0.28, "Output", ha="center", va="center",
            fontsize=11.0, fontweight="bold", color=C_INK, family="DejaVu Sans", zorder=5)

    # Top card: Next View
    rbox(ax, ox0 + 0.15, oy0 + 2.96, ow0 - 0.30, 1.76, fc="#FFFFFF", ec="none", r=0.14, zorder=3)
    ax.text(ox0 + ow0 / 2, oy0 + 4.46, "Next View", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=C_BLUE, family="DejaVu Sans", zorder=5)
    icx, icy = ox0 + ow0 / 2, oy0 + 3.74
    ax.add_patch(Circle((icx - 0.26, icy), 0.15, fc=C_BLUE, ec=C_NAVY, lw=1.0, zorder=5))
    ax.text(icx - 0.26, icy, "R", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white", zorder=6)
    arrow(ax, (icx - 0.08, icy + 0.04), (icx + 0.36, icy + 0.18), color=C_BLUE, lw=1.7, rad=-0.25, zorder=6)
    arrow(ax, (icx - 0.08, icy - 0.04), (icx + 0.36, icy - 0.12), color=C_TEAL, lw=1.5, ls="--", head_len=0.10, head_w=0.08, zorder=6)
    ax.text(ox0 + ow0 / 2, oy0 + 3.18, "Wrist / Base Scan", ha="center", va="center",
            fontsize=7.6, color=C_MUTED, family="DejaVu Sans", zorder=5)

    # Bottom card: Execute Policy
    rbox(ax, ox0 + 0.15, oy0 + 0.26, ow0 - 0.30, 2.38, fc="#FFFFFF", ec="none", r=0.14, zorder=3)
    ax.text(ox0 + ow0 / 2, oy0 + 2.38, "Execute Policy", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=C_GREEN, family="DejaVu Sans", zorder=5)
    draw_robot_arm_icon(ax, ox0 + ow0 / 2, oy0 + 1.56, size=1.02, zorder=5)
    rbox(ax, ox0 + 0.24, oy0 + 0.40, ow0 - 0.48, 0.48, fc=C_NAVY, ec="none", r=0.10, zorder=5)
    ax.text(ox0 + ow0 / 2, oy0 + 0.64, "Run Frozen Policy", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color="#FFFFFF", family="DejaVu Sans", zorder=6)

    # =========================================================================
    # INTER-MODULE CONNECTORS (crisp solid triangular arrowheads)
    # =========================================================================
    # Input (Open-Vocabulary Segmentation bottom center) -> down -> right -> up -> ① Masks
    x_in_elbow = px0 + pw0 + 0.15
    y_seg_bot = seg_cy - 0.37
    y_seg_drop = y_seg_bot - 0.14
    ax.plot([in_cx, in_cx], [y_seg_bot, y_seg_drop], color=C_INK, lw=1.7, zorder=7)
    ax.plot([in_cx, x_in_elbow], [y_seg_drop, y_seg_drop], color=C_INK, lw=1.7, zorder=7)
    ax.plot([x_in_elbow, x_in_elbow], [y_seg_drop, row1_y], color=C_INK, lw=1.7, zorder=7)
    arrow(ax, (x_in_elbow, row1_y), (m1_x + 0.30, row1_y), color=C_INK, lw=1.7, head_len=0.15, head_w=0.12)

    # ① Output bus -> drops cleanly into ② (Active Angle Regulation) and ③ (3D Execution Trigger)
    bus_y = 2.86
    x_m1_out = m1_x + 8.56
    ax.plot([x_m1_out, x_m1_out], [m1_y + 0.02, bus_y], color=C_INK, lw=1.6, zorder=6)
    ax.plot([m2_x + 1.40, x_m1_out], [bus_y, bus_y], color=C_INK, lw=1.6, zorder=6)
    arrow(ax, (m2_x + 1.40, bus_y), (m2_x + 1.40, m2_y + m2_h - 0.02), color=C_INK, lw=1.6, head_len=0.12, head_w=0.11)
    arrow(ax, (m3_x + 0.99, bus_y), (m3_x + 0.99, m3_y + m3_h - 0.02), color=C_INK, lw=1.6, head_len=0.12, head_w=0.11)

    # ② Sensing Action -> ③
    arrow(ax, (m2_x + m2_w - 0.02, row2_y), (m3_x + 0.14, row2_y), color=C_INK, lw=1.6, head_len=0.13, head_w=0.10)

    # ③ Ready? = No (✗) -> up & right cleanly in gap to Output Next View
    x_gap = m3_x + m3_w + 0.11
    ax.plot([dm_cx, dm_cx], [dm_cy + dm_h / 2 + 0.02, dm_cy + 0.72], color=C_BLUE, lw=1.75, zorder=7)
    ax.plot([dm_cx, x_gap], [dm_cy + 0.72, dm_cy + 0.72], color=C_BLUE, lw=1.75, zorder=7)
    ax.plot([x_gap, x_gap], [dm_cy + 0.72, oy0 + 3.84], color=C_BLUE, lw=1.75, zorder=7)
    arrow(ax, (x_gap, oy0 + 3.84), (ox0 + 0.14, oy0 + 3.84), color=C_BLUE, lw=1.75, head_len=0.15, head_w=0.12)

    # ③ Ready? = Yes (✓) -> straight right to Output Execute Policy
    arrow(ax, (dm_cx + dm_w / 2 + 0.02, dm_cy), (ox0 + 0.14, dm_cy), color=C_NAVY, lw=1.9, head_len=0.16, head_w=0.13)

    fig.savefig(OUT_PNG, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_PDF, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[Overview] Saved final reshaped diagram to {OUT_PNG}")


def update_slide9():
    if not os.path.exists(PPT_BAK):
        shutil.copy2(PPT_PATH, PPT_BAK)
        print(f"[PPT] Backed up original to {PPT_BAK}")

    prs = pptx.Presentation(PPT_PATH)
    slide = prs.slides[8]  # Slide 9: System Overview

    to_remove = [sh for sh in slide.shapes if sh.shape_type == 13]
    for sh in to_remove:
        sp = sh._element
        sp.getparent().remove(sp)

    slide.shapes.add_picture(OUT_PNG, Inches(0.18), Inches(1.62), width=Inches(12.97))
    prs.save(PPT_PATH)
    print(f"[PPT] Updated Slide 9 in {PPT_PATH}")


if __name__ == "__main__":
    draw_overview()
    update_slide9()
