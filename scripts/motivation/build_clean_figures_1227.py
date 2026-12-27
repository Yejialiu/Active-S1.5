"""
Generate clean, borderless, publication-grade figures for
`Yejia_Liu_Active_Sensing_Mobilization_System_12_27.pptx`:
  1. `system_overview_v5_clean.png`:
     Follows the 12_22 Input | Design | Output borderless soft-tint layout,
     explicitly showing each module's Input, Design, and Output, with the proper
     hierarchy: S2 (Input) -> S1.5 (Design) -> S1 (Frozen Policy) -> S0 (20 Hz Control).
  2. `fig_1227_coupling_clean.png` & `fig_1227_rua_resilience_clean.png`:
     Pure, clean bar charts with ZERO floating callout text boxes inside the plot area.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon
)

FIG_DIR = "/data/yjliu/robot/NWMM/docs/figures/active_sensing_ppt"
os.makedirs(FIG_DIR, exist_ok=True)


def _iso_cube(ax, x, y, dx=0.095, dy=0.052, dz=0.095, fc="#1D4E89", ec="#FFFFFF", lw=0.4, alpha=0.92, z=5):
    top = [(x, y + dz), (x + dx, y + dz + dy), (x + 2 * dx, y + dz), (x + dx, y + dz - dy)]
    left = [(x, y), (x + dx, y - dy), (x + dx, y + dz - dy), (x, y + dz)]
    right = [(x + dx, y - dy), (x + 2 * dx, y), (x + 2 * dx, y + dz), (x + dx, y + dz - dy)]
    ax.add_patch(Polygon(top, closed=True, fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z))
    ax.add_patch(Polygon(left, closed=True, fc=fc, ec=ec, lw=lw, alpha=alpha * 0.82, zorder=z))
    ax.add_patch(Polygon(right, closed=True, fc=fc, ec=ec, lw=lw, alpha=alpha * 0.66, zorder=z))


def _num_badge(ax, x, y, num_str, col="#0F172A"):
    ax.add_patch(Circle((x, y), 0.145, fc="#FFFFFF", ec=col, lw=1.3, zorder=6))
    ax.text(x, y - 0.005, num_str, ha="center", va="center", fontsize=8.8, fontweight="bold", color=col, zorder=7)


def draw_clean_system_overview():
    """
    Ultra-clean borderless soft-tint Input | Design (S1.5 Shared 3D Map Substrate) | Output (S1 -> S0),
    showing coupling cleanly inside the Design modules with ZERO external numbered loop clutter.
    """
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(13.0, 5.45), dpi=260)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 5.45)
    ax.axis("off")

    def soft_box(x, y, w, h, fc, r=0.16, z=1):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.03,rounding_size={r}",
            fc=fc, ec="none", zorder=z
        ))

    def arrow(p1, p2, col="#1E293B", lw=1.9, ls="-", rad=0.0, z=8):
        ax.add_patch(FancyArrowPatch(
            p1, p2, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.5,head_width=4.2",
            color=col, lw=lw, linestyle=ls, zorder=z
        ))

    # Top Column Headers
    ax.text(1.08, 5.18, "Input", ha="center", va="center", fontsize=12.2, fontweight="bold", color="#0F172A")
    ax.text(6.62, 5.18, "Design  (S1.5 Shared Persistent 3D Map Substrate)", ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0F172A")
    ax.text(11.96, 5.18, "Output", ha="center", va="center", fontsize=12.2, fontweight="bold", color="#0F172A")

    # =========================================================================
    # LEFT COLUMN: INPUT (Soft Slate, Borderless)
    # =========================================================================
    soft_box(0.18, 0.28, 1.80, 4.62, "#F1F5F9")

    # 1) S2 Coarse Arrival
    ax.text(1.08, 4.66, "S2 Coarse Arrival", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#0F172A", zorder=3)
    ax.plot([0.62, 1.50], [4.26, 4.26], color="#B45309", ls="--", lw=1.5, zorder=3)
    ax.add_patch(Circle((0.58, 4.26), 0.14, fc="#93C5FD", ec="#1D4E89", lw=1.1, zorder=4))
    ax.text(0.58, 4.26, "R", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F172A", zorder=5)
    ax.add_patch(Rectangle((1.42, 4.13), 0.25, 0.25, fc="#1D4E89", ec="none", zorder=4))
    ax.text(1.08, 3.92, "34–40 cm off", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#B91C1C", zorder=3)

    # 2) RGB-D + Edge VLM Box
    ax.add_patch(Rectangle((0.50, 2.86), 1.16, 0.72, fc="#E2E8F0", ec="#94A3B8", lw=0.9, zorder=3))
    ax.add_patch(Rectangle((0.98, 2.98), 0.50, 0.46, fc="#DBEAFE", ec="#1D4E89", lw=1.2, ls="--", zorder=4))
    ax.text(1.23, 3.21, "2D Box", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#1D4E89", zorder=5)
    ax.text(1.08, 2.66, "RGB-D + Edge VLM", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0F172A", zorder=3)
    ax.text(1.08, 2.44, "(Local / Zero-S2)", ha="center", va="center", fontsize=7.2, color="#64748B", zorder=3)

    # Divider
    ax.plot([0.42, 1.74], [2.22, 2.22], color="#CBD5E1", lw=0.9, zorder=3)
    ax.text(1.08, 1.98, "Base & Arm Pose", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0F172A", zorder=3)
    ax.text(1.08, 1.76, "Onboard Odometry", ha="center", va="center", fontsize=7.2, color="#64748B", zorder=3)

    # Divider
    ax.plot([0.42, 1.74], [1.52, 1.52], color="#CBD5E1", lw=0.9, zorder=3)
    pts_trap = [(0.52, 0.80), (1.64, 0.90), (1.64, 1.32), (0.52, 1.42)]
    ax.add_patch(Polygon(pts_trap, closed=True, fc="#1D4E89", ec="none", zorder=4))
    ax.text(1.08, 1.11, "Frozen S1", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(1.08, 0.56, "π0.5 / GAM / BC\n(Zero Retrain)", ha="center", va="center", fontsize=7.4, fontweight="semibold", color="#1D4E89", zorder=3)

    # =========================================================================
    # CENTER DESIGN — MODULE 1 (TOP): Shared Persistent 3D Map & S2 Audit (Soft Cream)
    # =========================================================================
    soft_box(2.38, 2.68, 8.48, 2.22, "#FAF5EE")
    _num_badge(ax, 2.68, 4.62, "1")
    ax.text(2.94, 4.62, "Shared Persistent 3D Map & S2 Semantic Audit", ha="left", va="center", fontsize=10.0, fontweight="bold", color="#0F172A", zorder=4)

    # 1a) Foreground Depth Filter
    ax.add_patch(Rectangle((2.70, 3.22), 0.52, 0.86, fc="#E2E8F0", ec="none", zorder=3))
    ax.text(2.96, 3.65, "Wall\n×", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#B91C1C", zorder=4)
    ax.add_patch(Rectangle((3.28, 3.22), 0.66, 0.86, fc="#1D4E89", ec="none", zorder=3))
    ax.text(3.61, 3.65, "FG\nTarget", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#FFFFFF", zorder=4)
    ax.text(3.32, 2.94, "Fg Depth Filter", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0F172A", zorder=4)

    arrow((4.02, 3.65), (4.42, 3.65))

    # 1b) Multi-View 3D Voxel Fusion + Rays
    bx, by = 4.54, 3.18
    ax.plot([bx, bx + 0.72, bx + 1.56, bx + 0.84, bx], [by + 0.24, by, by + 0.24, by + 0.48, by + 0.24], color="#CBD5E1", lw=1.0, zorder=2)
    ax.plot([bx, bx], [by + 0.24, by + 0.96], color="#CBD5E1", lw=1.0, zorder=2)
    ax.plot([bx + 0.84, bx + 0.84], [by + 0.48, by + 1.20], color="#CBD5E1", lw=1.0, zorder=2)
    ax.plot([bx + 1.56, bx + 1.56], [by + 0.24, by + 0.96], color="#CBD5E1", lw=1.0, zorder=2)
    for ox, oy in [(4.78, 3.36), (4.96, 3.30), (5.14, 3.24)]:
        _iso_cube(ax, ox, oy, dx=0.08, dy=0.045, dz=0.08, fc="#94A3B8", z=4)
    for vx, vy in [(4.98, 3.74), (5.14, 3.68), (4.98, 3.90), (5.14, 3.84), (4.98, 4.06)]:
        _iso_cube(ax, vx, vy, dx=0.08, dy=0.045, dz=0.08, fc="#1D4E89", z=5)
    r1 = (5.68, 3.72)
    r2 = (5.86, 3.60)
    for ro in (r1, r2):
        ax.scatter([ro[0]], [ro[1]], s=26, c="#D97706", ec="#0F172A", lw=0.6, zorder=7)
        for tp in [(5.06, 4.08), (5.06, 3.88), (5.20, 3.76)]:
            ax.plot([ro[0], tp[0]], [ro[1], tp[1]], color="#D97706", ls=":", lw=0.9, alpha=0.85, zorder=6)
    ax.plot([5.54, 5.54], [3.18, 3.50], color="#1D4E89", lw=3.6, zorder=6)
    ax.scatter([5.54], [3.50], s=26, c="#1D4E89", zorder=7)

    lx0 = 6.26
    for ly0, fc_l, txt_l in [
        (4.02, "#1D4E89", "3D Object Slot"),
        (3.74, "#94A3B8", "Chassis Obs (≤0.7m)"),
        (3.46, "#D97706", "Multi-View Rays"),
    ]:
        ax.add_patch(Rectangle((lx0, ly0 - 0.06), 0.24, 0.13, fc=fc_l, ec="none", zorder=4))
        ax.text(lx0 + 0.32, ly0, txt_l, ha="left", va="center", fontsize=7.6, color="#334155", fontweight="semibold", zorder=4)
    ax.text(5.76, 2.94, "Persistent 2 cm 3D Voxel Memory", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0F172A", zorder=4)

    arrow((7.78, 3.65), (8.16, 3.65))

    # 1c) Online 3D Geometry + Cross-View S2 Audit
    ax.add_patch(Rectangle((8.42, 3.96), 1.98, 0.18, fc="#1D4E89", ec="none", zorder=4))
    ax.scatter([9.41], [4.05], s=54, c="#FACC15", ec="#0F172A", lw=0.9, zorder=6)
    arrow((9.41, 3.96), (9.41, 3.36), col="#0F766E", lw=2.2)
    ax.text(8.84, 3.64, "3D Slot", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1D4E89", zorder=5)
    ax.text(10.02, 3.64, "PCA Surface\nNormal", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F766E", zorder=5)
    ax.text(9.41, 2.94, "3D Sanity Audit (-60% S2 Err)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F766E", zorder=4)

    # =========================================================================
    # CENTER DESIGN — MODULE 2 (BOTTOM-LEFT): Policy-Aware Base Pose Opt (Soft Mint)
    # =========================================================================
    soft_box(2.38, 0.28, 5.26, 2.18, "#EEF7F5")
    _num_badge(ax, 2.68, 2.18, "2")
    ax.text(2.94, 2.18, "Policy-Aware Base Pose Opt (20.5 ms)", ha="left", va="center", fontsize=9.6, fontweight="bold", color="#0F172A", zorder=4)

    gx, gy = 2.68, 0.72
    ax.add_patch(Rectangle((gx, gy + 1.06), 2.50, 0.12, fc="#CBD5E1", ec="none", zorder=3))
    ax.add_patch(Rectangle((gx + 0.56, gy + 0.44), 0.16, 0.68, fc="#94A3B8", ec="none", zorder=4))
    ax.add_patch(Rectangle((gx + 1.44, gy + 0.96), 0.64, 0.14, fc="#1D4E89", ec="none", zorder=4))
    ax.scatter([gx + 1.76], [gy + 1.03], s=36, c="#FACC15", ec="#0F172A", lw=0.7, zorder=5)
    for cx0, cy0 in [(gx + 0.24, gy + 0.80), (gx + 0.64, gy + 0.80), (gx + 0.24, gy + 0.52), (gx + 0.64, gy + 0.52), (gx + 1.32, gy + 0.80), (gx + 2.12, gy + 0.80)]:
        ax.scatter([cx0], [cy0], s=26, marker="x", c="#B91C1C", lw=1.4, zorder=5)
    for fx0, fy0 in [(gx + 0.98, gy + 0.80), (gx + 0.98, gy + 0.52), (gx + 1.32, gy + 0.52), (gx + 2.12, gy + 0.52), (gx + 0.58, gy + 0.22), (gx + 0.98, gy + 0.22), (gx + 1.32, gy + 0.22), (gx + 1.76, gy + 0.22), (gx + 2.12, gy + 0.22)]:
        ax.scatter([fx0], [fy0], s=34, c="#93C5FD", ec="#1D4E89", lw=0.8, zorder=5)
    ax.add_patch(Circle((gx + 0.22, gy + 0.22), 0.13, fc="#93C5FD", ec="#1D4E89", lw=1.0, zorder=6))
    ax.text(gx + 0.22, gy + 0.22, "R", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0F172A", zorder=7)
    ax.add_patch(Circle((gx + 1.76, gy + 0.52), 0.14, fc="#0F766E", ec="#0F172A", lw=0.9, zorder=6))
    ax.text(gx + 1.76, gy + 0.52, "p*", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=7)
    arrow((gx + 0.36, gy + 0.18), (gx + 1.62, gy + 0.48), col="#0F172A", lw=1.6, rad=0.22)
    arrow((gx + 1.76, gy + 0.66), (gx + 1.76, gy + 0.94), col="#0F766E", lw=1.7)
    ax.text(gx + 1.25, 0.52, "Prune (×) · Score · Align → p*", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F172A", zorder=4)

    arrow((5.32, 1.32), (5.66, 1.32))

    ax.text(5.78, 1.76, "Zero-Render GPU Score", ha="left", va="center", fontsize=8.4, fontweight="bold", color="#0F172A", zorder=4)
    for yi, lbl in enumerate([
        "• Unoccluded Visibility",
        "• Chassis Margin & Reach",
        "• S1 Cam + 4D Probe (0.81)",
        "• 20.8 ms Slip Replan",
    ]):
        ax.text(5.80, 1.46 - yi * 0.25, lbl, ha="left", va="center", fontsize=7.7, color="#334155", fontweight="semibold", zorder=4)

    # =========================================================================
    # CENTER DESIGN — MODULE 3 (BOTTOM-RIGHT): Basin Gate & 3D Control (Soft Amber)
    # =========================================================================
    soft_box(7.82, 0.28, 3.04, 2.18, "#FDF8EC")
    _num_badge(ax, 8.10, 2.18, "3")
    ax.text(8.34, 2.18, "Basin Gate & 3D Control", ha="left", va="center", fontsize=9.2, fontweight="bold", color="#0F172A", zorder=4)

    ax.add_patch(Circle((8.56, 1.42), 0.36, fc="#E0F2FE", ec="#1D4E89", ls="--", lw=1.2, zorder=3))
    ax.scatter([8.56], [1.42], s=32, c="#0F766E", zorder=5)
    arrow((8.02, 1.18), (8.46, 1.38), col="#0F172A", lw=1.5, rad=-0.2)
    ax.text(8.56, 0.88, "S1 Basin", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F172A", zorder=4)

    arrow((8.96, 1.42), (9.32, 1.42))

    dx, dy = 9.86, 1.42
    diamond = [(dx - 0.50, dy), (dx, dy + 0.36), (dx + 0.50, dy), (dx, dy - 0.36)]
    ax.add_patch(Polygon(diamond, closed=True, fc="#FFFFFF", ec="#0F172A", lw=1.4, zorder=4))
    ax.text(dx, dy, "Ready?", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A", zorder=5)

    ax.text(9.34, 0.54, "0.37 ms/step Residual + Shield", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F766E", zorder=5)

    # =========================================================================
    # RIGHT COLUMN: OUTPUT (Soft Blue-Slate, Borderless) — S1 BEFORE S0!
    # =========================================================================
    soft_box(11.12, 0.28, 1.70, 4.62, "#F1F5F9")

    # Top: Next Scan (if Ready? = No)
    ax.text(11.97, 4.66, "Next Scan", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#0F172A", zorder=3)
    ax.add_patch(Circle((11.56, 4.24), 0.14, fc="#93C5FD", ec="#1D4E89", lw=1.0, zorder=4))
    ax.text(11.56, 4.24, "R", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F172A", zorder=5)
    arrow((11.72, 4.28), (12.38, 4.38), col="#B45309", lw=1.7, rad=-0.22)
    ax.text(11.97, 3.88, "20 Hz Base Shift", ha="center", va="center", fontsize=7.6, color="#64748B", fontweight="semibold", zorder=3)

    ax.plot([11.34, 12.60], [3.58, 3.58], color="#CBD5E1", lw=0.9, zorder=3)

    # Middle: S1 Frozen Policy (COMES BEFORE S0!)
    ax.text(11.97, 3.30, "S1: Run Policy", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1D4E89", zorder=3)
    pts_s1 = [(11.38, 2.48), (12.56, 2.58), (12.56, 3.00), (11.38, 3.10)]
    ax.add_patch(Polygon(pts_s1, closed=True, fc="#1D4E89", ec="none", zorder=4))
    ax.text(11.97, 2.79, "Frozen S1\n+ 3D Guide", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(11.97, 2.24, "π0.5 / GAM / BC", ha="center", va="center", fontsize=7.5, color="#475569", fontweight="semibold", zorder=3)

    arrow((11.97, 2.08), (11.97, 1.66), col="#0F172A", lw=2.0)

    # Bottom: S0 Low-Level Control (AFTER S1!)
    ax.text(11.97, 1.46, "S0: 20 Hz Control", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F766E", zorder=3)
    ax.text(11.97, 1.12, "Real Wheel Drive\n& Arm Compliance", ha="center", va="center", fontsize=7.6, color="#334155", fontweight="semibold", zorder=3)
    ax.text(11.97, 0.62, "Zero Teleport\n100% Collision-Free", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#0F766E", zorder=3)

    # =========================================================================
    # CLEAN MINIMAL CONNECTING ARROWS (ZERO EXTERNAL TEXT CLUTTER)
    # =========================================================================
    arrow((2.00, 3.65), (2.36, 3.65), col="#0F172A", lw=2.0)
    arrow((5.00, 2.66), (5.00, 2.48), col="#0F172A", lw=2.0)
    arrow((7.64, 1.42), (7.82, 1.42), col="#0F172A", lw=2.0)

    # Ready? = No -> Next Scan -> Module 1
    ax.plot([9.86, 9.86, 10.96, 10.96], [1.78, 2.04, 2.04, 4.24], color="#B45309", ls="--", lw=1.6, zorder=7)
    arrow((10.96, 4.24), (11.12, 4.24), col="#B45309", lw=1.6, ls="--")
    ax.text(10.16, 1.92, "×", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#B45309", zorder=8)
    arrow((11.12, 4.56), (10.88, 4.56), col="#B45309", lw=1.6, ls="--")

    # Ready? = Yes -> S1: Run Policy
    ax.plot([10.36, 10.96, 10.96], [1.42, 1.42, 2.79], color="#0F766E", lw=2.1, zorder=7)
    arrow((10.96, 2.79), (11.12, 2.79), col="#0F766E", lw=2.1)
    ax.text(10.64, 1.24, "✓", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0F766E", zorder=8)

    plt.tight_layout(pad=0.10)
    out = os.path.join(FIG_DIR, "system_overview_v5_clean.png")
    plt.savefig(out, dpi=260, facecolor="#FFFFFF")
    plt.close(fig)
    return out


def draw_clean_coupling_figure():
    """Pure, clean 2-panel Coupling Proof — ZERO extra text callout boxes inside plots."""
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.15), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    labels = ["Standard\nS2 → S1", "Decoupled\n3D Only", "3D → S1\nNo Move", "S1.5 Base\nOnly", "Full Coupled\n(Ours)"]
    vals = [0.0, 0.0, 0.0, 25.0, 32.1]
    cols = ["#CBD5E1", "#94A3B8", "#94A3B8", "#1D4E89", "#0F766E"]
    bars = ax1.bar(labels, vals, color=cols, width=0.54, edgecolor="#1E293B", lw=0.8)
    ax1.set_ylim(0, 40)
    ax1.set_ylabel("Frozen S1 Success (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) Coupling Ablation (5 Unseen Kitchens)", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=10)
    ax1.tick_params(axis="x", labelsize=8.8)
    ax1.grid(axis="y", ls="--", alpha=0.30)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A")

    cats = ["Close-FOV\n3D Centroid", "Close-FOV\nBase Pose", "Overall\n3D Centroid"]
    ow = [59.9, 33.3, 46.4]
    bi = [23.9, 13.5, 26.2]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax2.bar(x - w / 2, ow, width=w, color="#DC2626", alpha=0.78, edgecolor="#1E293B", lw=0.8, label="One-Way S2 → S1.5")
    b2 = ax2.bar(x + w / 2, bi, width=w, color="#1D4E89", edgecolor="#1E293B", lw=0.8, label="Bidirectional S2 ↔ S1.5")
    ax2.axhline(15.0, color="#0F766E", ls="--", lw=1.4, label="S1 Basin (15 cm)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9.2)
    ax2.set_ylim(0, 72)
    ax2.set_ylabel("Error (cm, Lower = Better)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Upward S1.5 → S2 Feedback (Local VLM)", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=10)
    ax2.grid(axis="y", ls="--", alpha=0.30)
    ax2.legend(loc="upper right", fontsize=8.4, frameon=False)
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}",
            ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="square,pad=0.06", fc="#FFFFFF", ec="none", alpha=0.85)
        )

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=1.3)
    out = os.path.join(FIG_DIR, "fig_1227_coupling_clean.png")
    plt.savefig(out, dpi=240, facecolor="#FFFFFF")
    plt.close(fig)
    return out


def draw_clean_rua_resilience_figure():
    """Pure, clean 2-panel RUA vs. Edge S1.5 & Drift Recovery — ZERO extra text callouts inside plots."""
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.15), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    labels_a = ["Standard\nS2 → S1", "S1-Free\nRUA", "Ideal 5Hz\nRUA Bound", "Zero-S2\n(0 VLM)", "Edge S1.5\n(Ours)"]
    vals_a = [0.0, 0.0, 7.1, 6.9, 28.6]
    cols_a = ["#CBD5E1", "#94A3B8", "#64748B", "#1D4E89", "#0F766E"]
    b_a = ax1.bar(labels_a, vals_a, color=cols_a, width=0.54, edgecolor="#1E293B", lw=0.8)
    ax1.set_ylim(0, 36)
    ax1.set_ylabel("Unseen Kitchen SR (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) S1-Free RUA vs. Zero-S2 vs. Edge S1.5", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=10)
    ax1.tick_params(axis="x", labelsize=8.8)
    ax1.grid(axis="y", ls="--", alpha=0.30)
    for b, v in zip(b_a, vals_a):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A")

    labels_b = ["Cloud\nOffline", "S2 Dropout\n(0 Query)", "61 cm Slip\nNo Rec.", "61 cm Slip\n+ S1.5 Rec."]
    vals_b = [0.0, 21.4, 0.0, 28.6]
    cols_b = ["#DC2626", "#1D4E89", "#DC2626", "#0F766E"]
    b_b = ax2.bar(labels_b, vals_b, color=cols_b, width=0.50, edgecolor="#1E293B", lw=0.8)
    ax2.set_ylim(0, 36)
    ax2.set_ylabel("Unseen Kitchen SR (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Offline Survival & 61 cm Slip Recovery", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=10)
    ax2.tick_params(axis="x", labelsize=8.8)
    ax2.grid(axis="y", ls="--", alpha=0.30)
    for b, v in zip(b_b, vals_b):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=1.3)
    out = os.path.join(FIG_DIR, "fig_1227_rua_resilience_clean.png")
    plt.savefig(out, dpi=240, facecolor="#FFFFFF")
    plt.close(fig)
    return out


def draw_clean_exp17_shift_figure():
    """Clean 1-panel empirical comparison: Zero-Training S1 Shift Signals vs. 4D Explicit 3D Probe."""
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, ax = plt.subplots(figsize=(6.8, 4.35), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    labels = [
        "S1 GMM\nEntropy\n(0-Train)",
        "S1 GMM\nVariance\n(0-Train)",
        "Map–Policy\nCosine\n(0-Train)",
        "4D 3D Probe\n(Ours,\nUnseen)",
    ]
    vals = [0.38, 0.53, 0.61, 0.81]
    cols = ["#CBD5E1", "#94A3B8", "#1D4E89", "#0F766E"]
    bars = ax.bar(labels, vals, color=cols, width=0.52, edgecolor="#1E293B", lw=0.8)
    ax.axhline(0.50, color="#DC2626", ls="--", lw=1.3, label="Random Chance (0.50)")
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("Cross-Kitchen AUROC", fontsize=10.8, fontweight="bold")
    ax.set_title("Basin Shift Detection (5 Unseen Kitchens)", fontsize=11.5, fontweight="bold", color="#1D4E89", pad=10)
    ax.tick_params(axis="x", labelsize=9.0)
    ax.grid(axis="y", ls="--", alpha=0.30)
    ax.legend(loc="upper left", fontsize=8.8, frameon=False)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}",
            ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#0F172A"
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=1.1)
    out = os.path.join(FIG_DIR, "fig_1227_exp17_shift_clean.png")
    plt.savefig(out, dpi=240, facecolor="#FFFFFF")
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = draw_clean_system_overview()
    p2 = draw_clean_coupling_figure()
    p3 = draw_clean_rua_resilience_figure()
    p4 = draw_clean_exp17_shift_figure()
    print("Generated:", p1, p2, p3, p4)
