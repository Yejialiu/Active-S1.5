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
    Ultra-minimal, visual-first MoViD-style System Overview (Borderless Soft-Tint, Zero Formulas):
      - Left   : Input (S2 RGB-D/Box, Frozen S1, S0 Odometry)
      - Center : 3 clean horizontal borderless modules, EACH explicitly showing its own
                 [Module Input] -> [Module Design] -> [Module Output] left-to-right via visuals!
      - Right  : Output (Shift View | S1: Frozen Policy -> S0: 20 Hz Control)
    """
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(13.2, 5.55), dpi=260)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0.0, 5.45)
    ax.axis("off")

    def soft_box(x, y, w, h, fc, r=0.14, z=1):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.02,rounding_size={r}",
            fc=fc, ec="none", zorder=z
        ))

    def arrow(p1, p2, col="#1E293B", lw=1.8, ls="-", rad=0.0, z=8):
        ax.add_patch(FancyArrowPatch(
            p1, p2, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.0,head_width=3.8",
            color=col, lw=lw, linestyle=ls, zorder=z
        ))

    # Top Column Headers
    ax.text(1.02, 5.20, "Input", ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0F172A")
    ax.text(6.62, 5.20, "Design  (S1.5 Shared Spatial Intelligence)", ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0F172A")
    ax.text(12.18, 5.20, "Output", ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0F172A")

    # Subtle sub-column guide headers inside Design: Input -> Design -> Output
    ax.text(3.38, 4.92, "Module Input", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#64748B")
    ax.text(6.62, 4.92, "Mechanism", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#64748B")
    ax.text(9.86, 4.92, "Module Output", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#64748B")

    # =========================================================================
    # LEFT COLUMN: INPUT (Soft Slate, Borderless, Minimal Text)
    # =========================================================================
    soft_box(0.16, 0.28, 1.72, 4.50, "#F1F5F9")

    # 1) RGB-D + S2 2D Box
    ax.add_patch(Rectangle((0.46, 3.82), 1.12, 0.68, fc="#E2E8F0", ec="#94A3B8", lw=0.9, zorder=3))
    ax.add_patch(Rectangle((0.92, 3.94), 0.48, 0.42, fc="#DBEAFE", ec="#1D4E89", lw=1.2, ls="--", zorder=4))
    ax.text(1.16, 4.15, "2D Box", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#1D4E89", zorder=5)
    ax.text(1.02, 3.58, "S2 + RGB-D", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0F172A", zorder=3)

    ax.plot([0.42, 1.62], [3.26, 3.26], color="#CBD5E1", lw=0.8, zorder=3)

    # 2) Frozen S1 Trapezoid
    pts_trap = [(0.48, 2.22), (1.56, 2.32), (1.56, 2.74), (0.48, 2.84)]
    ax.add_patch(Polygon(pts_trap, closed=True, fc="#1D4E89", ec="none", zorder=4))
    ax.text(1.02, 2.53, "Frozen S1", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(1.02, 1.98, "Zero Retrain", ha="center", va="center", fontsize=7.6, fontweight="semibold", color="#475569", zorder=3)

    ax.plot([0.42, 1.62], [1.66, 1.66], color="#CBD5E1", lw=0.8, zorder=3)

    # 3) S0 Odometry
    ax.add_patch(Circle((0.72, 1.06), 0.14, fc="#93C5FD", ec="#1D4E89", lw=1.0, zorder=4))
    ax.text(0.72, 1.06, "R", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F172A", zorder=5)
    arrow((0.88, 1.06), (1.42, 1.06), col="#0F766E", lw=1.6)
    ax.text(1.02, 0.68, "S0 Odometry", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0F766E", zorder=3)

    # =========================================================================
    # CENTER DESIGN — 3 HORIZONTAL MODULES (Each: Input -> Mechanism -> Output)
    # =========================================================================

    # -------------------------------------------------------------------------
    # MODULE 1 (TOP): Policy-Grounded 3D Memory (Soft Cream)
    # -------------------------------------------------------------------------
    soft_box(2.26, 3.38, 8.72, 1.40, "#FAF5EE")
    _num_badge(ax, 2.52, 4.56, "1", col="#1D4E89")
    ax.text(2.74, 4.56, "Policy-Grounded 3D Memory", ha="left", va="center", fontsize=9.2, fontweight="bold", color="#0F172A", zorder=4)

    # M1 Input: Depth Filter (Wall x | FG Target) + S1 Ray
    ax.add_patch(Rectangle((2.76, 3.68), 0.44, 0.56, fc="#E2E8F0", ec="none", zorder=3))
    ax.text(2.98, 3.96, "Wall\n×", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#B91C1C", zorder=4)
    ax.add_patch(Rectangle((3.24, 3.68), 0.52, 0.56, fc="#1D4E89", ec="none", zorder=3))
    ax.text(3.50, 3.96, "FG", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#FFFFFF", zorder=4)
    ax.text(3.38, 3.50, "Filtered Depth + Box", ha="center", va="center", fontsize=7.3, fontweight="semibold", color="#475569")

    arrow((4.18, 3.98), (4.62, 3.98))

    # M1 Mechanism: Isometric 3D Voxel Fusion + S1 Action Rays
    bx, by = 5.42, 3.62
    ax.plot([bx, bx + 0.64, bx + 1.40, bx + 0.76, bx], [by + 0.20, by, by + 0.20, by + 0.40, by + 0.20], color="#CBD5E1", lw=0.9, zorder=2)
    for ox, oy in [(5.66, 3.74), (5.84, 3.69), (6.02, 3.64)]:
        _iso_cube(ax, ox, oy, dx=0.072, dy=0.04, dz=0.072, fc="#94A3B8", z=4)
    for vx, vy in [(5.84, 4.00), (6.00, 3.95), (5.84, 4.15), (6.00, 4.10)]:
        _iso_cube(ax, vx, vy, dx=0.072, dy=0.04, dz=0.072, fc="#1D4E89", z=5)
    for ro in [(6.62, 4.10), (6.72, 3.90)]:
        ax.scatter([ro[0]], [ro[1]], s=20, c="#D97706", ec="#0F172A", lw=0.5, zorder=7)
        arrow(ro, (6.08, 4.08), col="#D97706", lw=1.3, ls="--", z=7)
    ax.text(6.62, 3.50, "2 cm Voxel Fusion + S2 Audit", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F172A")

    arrow((8.32, 3.98), (8.76, 3.98))

    # M1 Output: 3D Affordance Slot + PCA Normal
    ax.add_patch(Rectangle((9.18, 4.18), 1.36, 0.16, fc="#1D4E89", ec="none", zorder=4))
    ax.add_patch(Circle((9.86, 4.26), 0.14, fc="#0F766E", ec="none", alpha=0.25, zorder=5))
    ax.scatter([9.86], [4.26], s=44, c="#0F766E", ec="#FFFFFF", lw=0.8, zorder=6)
    arrow((9.86, 4.16), (9.86, 3.72), col="#0F766E", lw=2.0)
    ax.text(9.86, 3.50, "3D Affordance & Normal", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0F766E")

    # -------------------------------------------------------------------------
    # MODULE 2 (MIDDLE): Cross-View Policy Consistency (Soft Blue)
    # -------------------------------------------------------------------------
    soft_box(2.26, 1.83, 8.72, 1.40, "#EFF5FB")
    _num_badge(ax, 2.52, 3.01, "2", col="#1D4E89")
    ax.text(2.74, 3.01, "Cross-View Policy Consistency", ha="left", va="center", fontsize=9.2, fontweight="bold", color="#0F172A", zorder=4)

    # M2 Input: Multi-View Poses + Frozen S1
    for vx, vy in [(2.90, 2.38), (3.38, 2.30), (3.86, 2.38)]:
        ax.add_patch(Circle((vx, vy), 0.10, fc="#93C5FD", ec="#1D4E89", lw=0.9, zorder=4))
        ax.plot([vx, vx], [vy + 0.10, vy + 0.28], color="#D97706", lw=1.3, ls=":", zorder=4)
    ax.text(3.38, 1.97, "Multi-View S1 Queries", ha="center", va="center", fontsize=7.3, fontweight="semibold", color="#475569")

    arrow((4.18, 2.48), (4.62, 2.48))

    # M2 Mechanism: World-Frame Convergence (In-Basin ✓ vs Shift ×)
    # Left mini-scene: Converging ✓
    ax.add_patch(Rectangle((5.18, 2.86), 0.80, 0.12, fc="#1D4E89", ec="none", zorder=4))
    ax.scatter([5.58], [2.92], s=30, c="#0F766E", ec="#FFFFFF", lw=0.7, zorder=6)
    for vx, vy, rad in [(5.04, 2.30, -0.18), (5.58, 2.26, 0.0), (6.12, 2.30, 0.18)]:
        ax.add_patch(Circle((vx, vy), 0.08, fc="#93C5FD", ec="#1D4E89", lw=0.8, zorder=5))
        arrow((vx, vy + 0.08), (5.58, 2.83), col="#0F766E", lw=1.3, rad=rad, z=6)
    ax.text(5.58, 2.04, "Consensus ✓", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#0F766E")

    # Right mini-scene: Diverging ×
    ax.add_patch(Rectangle((7.12, 2.86), 0.80, 0.12, fc="#1D4E89", ec="none", zorder=4))
    for vx, vy, tx, ty in [(6.98, 2.30, 7.08, 2.78), (7.52, 2.26, 7.36, 2.74), (8.06, 2.30, 8.10, 2.78)]:
        ax.add_patch(Circle((vx, vy), 0.08, fc="#E2E8F0", ec="#64748B", lw=0.8, zorder=5))
        arrow((vx, vy + 0.08), (tx, ty), col="#B91C1C", lw=1.3, ls="--", z=6)
    ax.text(7.52, 2.04, "OOD Shift ×", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#B91C1C")

    arrow((8.32, 2.48), (8.76, 2.48))

    # M2 Output: Ready? Diamond
    dx, dy = 9.86, 2.52
    diamond = [(dx - 0.56, dy), (dx, dy + 0.34), (dx + 0.56, dy), (dx, dy - 0.34)]
    ax.add_patch(Polygon(diamond, closed=True, fc="#FFFFFF", ec="#0F172A", lw=1.4, zorder=4))
    ax.text(dx, dy, "Ready?", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(9.86, 1.97, "Zero-Train Gate", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1D4E89")

    # -------------------------------------------------------------------------
    # MODULE 3 (BOTTOM): Policy-Responsive Mobilization (Soft Mint)
    # -------------------------------------------------------------------------
    soft_box(2.26, 0.28, 8.72, 1.40, "#EEF7F5")
    _num_badge(ax, 2.52, 1.46, "3", col="#0F766E")
    ax.text(2.74, 1.46, "Policy-Responsive Mobilization", ha="left", va="center", fontsize=9.2, fontweight="bold", color="#0F172A", zorder=4)

    # M3 Input: 3D Map + Obstacles + Affordance
    ax.add_patch(Rectangle((2.80, 1.12), 1.16, 0.10, fc="#CBD5E1", ec="none", zorder=3))
    ax.add_patch(Rectangle((3.04, 0.72), 0.14, 0.44, fc="#94A3B8", ec="none", zorder=4))
    ax.add_patch(Rectangle((3.38, 1.06), 0.44, 0.10, fc="#1D4E89", ec="none", zorder=4))
    ax.scatter([3.60], [1.11], s=26, c="#0F766E", ec="#FFFFFF", lw=0.6, zorder=5)
    ax.text(3.38, 0.44, "3D Map + Affordance", ha="center", va="center", fontsize=7.3, fontweight="semibold", color="#475569")

    arrow((4.18, 0.94), (4.62, 0.94))

    # M3 Mechanism: Top-down Collision Prune (x) + Zero-Render GPU Score + Curved Detour -> p*
    gx, gy = 5.38, 0.56
    ax.add_patch(Rectangle((gx, gy + 0.78), 2.48, 0.10, fc="#CBD5E1", ec="none", zorder=3))
    ax.add_patch(Rectangle((gx + 0.52, gy + 0.34), 0.14, 0.48, fc="#94A3B8", ec="none", zorder=4))
    ax.add_patch(Rectangle((gx + 1.40, gy + 0.72), 0.64, 0.11, fc="#1D4E89", ec="none", zorder=4))
    ax.scatter([gx + 1.72], [gy + 0.77], s=30, c="#0F766E", ec="#FFFFFF", lw=0.6, zorder=5)
    for cx0, cy0 in [(gx + 0.22, gy + 0.58), (gx + 0.58, gy + 0.58), (gx + 1.24, gy + 0.58), (gx + 2.14, gy + 0.58)]:
        ax.scatter([cx0], [cy0], s=22, marker="x", c="#B91C1C", lw=1.3, zorder=5)
    for fx0, fy0 in [(gx + 0.92, gy + 0.58), (gx + 0.92, gy + 0.24), (gx + 1.32, gy + 0.24), (gx + 2.14, gy + 0.24)]:
        ax.scatter([fx0], [fy0], s=26, c="#93C5FD", ec="#1D4E89", lw=0.7, zorder=5)
    ax.add_patch(Circle((gx + 0.22, gy + 0.24), 0.11, fc="#93C5FD", ec="#1D4E89", lw=0.9, zorder=6))
    ax.text(gx + 0.22, gy + 0.24, "R", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#0F172A", zorder=7)
    ax.add_patch(Circle((gx + 1.72, gy + 0.38), 0.12, fc="#0F766E", ec="#0F172A", lw=0.8, zorder=6))
    ax.text(gx + 1.72, gy + 0.38, "p*", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#FFFFFF", zorder=7)
    arrow((gx + 0.34, gy + 0.22), (gx + 1.58, gy + 0.35), col="#0F172A", lw=1.5, rad=0.18)
    arrow((gx + 1.72, gy + 0.50), (gx + 1.72, gy + 0.70), col="#0F766E", lw=1.5)
    ax.text(6.62, 0.44, "Prune (×) · GPU Opt · Policy-Response Step", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0F172A")

    arrow((8.32, 0.94), (8.76, 0.94))

    # M3 Output: Target Base Pose p* + 3D Arm Guide
    ax.add_patch(Circle((9.46, 0.98), 0.20, fc="#E0F2FE", ec="#0F766E", ls="--", lw=1.1, zorder=4))
    ax.add_patch(Circle((9.46, 0.98), 0.11, fc="#0F766E", ec="none", zorder=5))
    ax.text(9.46, 0.98, "p*", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#FFFFFF", zorder=6)
    arrow((9.72, 0.98), (10.34, 0.98), col="#0F766E", lw=2.0)
    ax.text(9.86, 0.44, "Base Pose p* + 3D Guide", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0F766E")

    # =========================================================================
    # RIGHT COLUMN: OUTPUT (Soft Slate, Borderless) — S1 BEFORE S0!
    # =========================================================================
    soft_box(11.34, 0.28, 1.70, 4.50, "#F1F5F9")

    # Top: Shift View (if Ready? = ×)
    ax.text(12.19, 4.54, "Shift View", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0F172A", zorder=3)
    ax.add_patch(Circle((11.80, 4.12), 0.13, fc="#93C5FD", ec="#1D4E89", lw=1.0, zorder=4))
    ax.text(11.80, 4.12, "R", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0F172A", zorder=5)
    arrow((11.96, 4.16), (12.56, 4.24), col="#D97706", lw=1.6, rad=-0.22)
    ax.text(12.19, 3.76, "Active Scan", ha="center", va="center", fontsize=7.4, color="#64748B", fontweight="semibold", zorder=3)

    ax.plot([11.56, 12.82], [3.50, 3.50], color="#CBD5E1", lw=0.8, zorder=3)

    # Middle: S1: Frozen Policy
    ax.text(12.19, 3.22, "S1: Run Policy", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1D4E89", zorder=3)
    pts_s1 = [(11.62, 2.42), (12.76, 2.52), (12.76, 2.92), (11.62, 3.02)]
    ax.add_patch(Polygon(pts_s1, closed=True, fc="#1D4E89", ec="none", zorder=4))
    ax.text(12.19, 2.72, "Frozen S1\n+ 3D Guide", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=5)

    arrow((12.19, 2.26), (12.19, 1.78), col="#0F172A", lw=2.0)

    # Bottom: S0: 20 Hz Control
    ax.text(12.19, 1.54, "S0: 20 Hz Control", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#0F766E", zorder=3)
    ax.text(12.19, 1.14, "Real Wheel Drive\n& Arm Motion", ha="center", va="center", fontsize=7.5, color="#334155", fontweight="semibold", zorder=3)
    ax.text(12.19, 0.62, "Zero Teleport\nCollision-Free", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#0F766E", zorder=3)

    # =========================================================================
    # CLEAN MINIMAL CONNECTING ARROWS
    # =========================================================================
    # Input -> Modules
    arrow((1.90, 4.08), (2.24, 4.08), col="#0F172A", lw=1.9)
    arrow((1.90, 2.53), (2.24, 2.53), col="#0F172A", lw=1.9)
    arrow((1.90, 0.98), (2.24, 0.98), col="#0F172A", lw=1.9)

    # Vertical Module Handoffs (M1 -> M2 -> M3)
    arrow((6.62, 3.36), (6.62, 3.24), col="#0F172A", lw=1.8)
    arrow((6.62, 1.81), (6.62, 1.69), col="#0F172A", lw=1.8)

    # M2 Ready? = × -> Shift View -> M1
    ax.plot([10.42, 11.14, 11.14], [2.52, 2.52, 4.12], color="#D97706", ls="--", lw=1.6, zorder=7)
    arrow((11.14, 4.12), (11.32, 4.12), col="#D97706", lw=1.6, ls="--")
    ax.text(10.68, 2.66, "×", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#D97706", zorder=8)
    arrow((11.32, 4.44), (11.00, 4.44), col="#D97706", lw=1.6, ls="--")

    # M3 -> S1: Run Policy (via M2 ✓)
    ax.plot([11.00, 11.14, 11.14], [0.98, 0.98, 2.72], color="#0F766E", lw=2.1, zorder=7)
    arrow((11.14, 2.72), (11.32, 2.72), col="#0F766E", lw=2.1)
    ax.text(10.68, 2.34, "✓", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#0F766E", zorder=8)

    # Single clean bottom feedback line (S0 -> M1/M3)
    ax.plot([12.19, 12.19, 1.02, 1.02], [0.26, 0.08, 0.08, 0.26], color="#64748B", ls="--", lw=1.4, zorder=7)
    arrow((1.02, 0.16), (1.02, 0.28), col="#64748B", lw=1.4, ls="--")
    ax.text(
        6.62, 0.08, "  Physical Feedback  ",
        ha="center", va="center", fontsize=7.4, fontweight="semibold", color="#475569", zorder=9,
        bbox=dict(boxstyle="square,pad=0.06", fc="#FFFFFF", ec="none")
    )

    plt.tight_layout(pad=0.06)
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
    """Pure, clean 2-panel On-Device Autonomy & Offline Resilience — NO unfair S1-free OSC bars."""
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.15), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    labels_a = ["Standard\nS2 → S1", "Zero-S2\n(0 VLM, All)", "Zero-S2\n(0 VLM, L8)", "Edge S1.5\n(Qwen-3B)"]
    vals_a = [0.0, 6.9, 40.0, 28.6]
    cols_a = ["#CBD5E1", "#64748B", "#1D4E89", "#0F766E"]
    b_a = ax1.bar(labels_a, vals_a, color=cols_a, width=0.50, edgecolor="#1E293B", lw=0.8)
    ax1.set_ylim(0, 48)
    ax1.set_ylabel("Unseen Kitchen SR (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) 100% On-Device & Zero-S2 Autonomy", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=10)
    ax1.tick_params(axis="x", labelsize=8.8)
    ax1.grid(axis="y", ls="--", alpha=0.30)
    for b, v in zip(b_a, vals_a):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A")

    labels_b = ["Cloud VLM\n(Offline)", "S2 Dropout\n(0 Query)", "Edge S1.5\n(Local VLM)"]
    vals_b = [0.0, 21.4, 28.6]
    cols_b = ["#DC2626", "#1D4E89", "#0F766E"]
    b_b = ax2.bar(labels_b, vals_b, color=cols_b, width=0.46, edgecolor="#1E293B", lw=0.8)
    ax2.set_ylim(0, 36)
    ax2.set_ylabel("Unseen Kitchen SR (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Offline & S2-Dropout Survival", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=10)
    ax2.tick_params(axis="x", labelsize=9.0)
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
    """
    Clean 2-panel Zero-Training Cross-View & Flow-Matching Spatial Grounding chart
    (Exp 17 + Exp 19A/19B) — ZERO extra floating callout boxes inside plots.
    """
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.15), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel (a): RoboCasa bc_xfmr (5 Unseen Kitchens, In-Basin AUROC)
    labels_a = [
        "GMM Ent\n(0-Train)",
        "Map–Pol\nCos",
        "Cross-View\nEquiv",
        "3D Target\nCoverage",
        "Cross-View\n+ 3D (Ours)",
    ]
    vals_a = [0.380, 0.553, 0.698, 0.753, 0.812]
    cols_a = ["#CBD5E1", "#94A3B8", "#3B82F6", "#1D4E89", "#0F766E"]
    bars_a = ax1.bar(labels_a, vals_a, color=cols_a, width=0.54, edgecolor="#1E293B", lw=0.8)
    ax1.axhline(0.810, color="#0F766E", ls="--", lw=1.35, label="Trained 4D Probe (0.810)")
    ax1.axhline(0.500, color="#DC2626", ls=":", lw=1.15, label="Random Chance (0.50)")
    ax1.set_ylim(0, 1.00)
    ax1.set_ylabel("Unseen-Kitchen AUROC", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) RoboCasa bc_xfmr (5 Unseen Kitchens)", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=10)
    ax1.tick_params(axis="x", labelsize=8.6)
    ax1.grid(axis="y", ls="--", alpha=0.28)
    ax1.legend(loc="upper left", fontsize=8.3, frameon=False)
    for b, v in zip(bars_a, vals_a):
        ax1.text(
            b.get_x() + b.get_width() / 2, v + 0.022, f"{v:.3f}",
            ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none", alpha=0.85)
        )

    # Panel (b): OpenPI pi0.5 (LIBERO-Spatial, Real Closed-Loop Success AUROC, 30 eps)
    labels_b = [
        "Map–Pol\nCos (0-Tr)",
        "Flow Chunk\nVar (0-Tr)",
        "3D Target\nCov (0-Tr)",
    ]
    vals_b = [0.468, 0.861, 0.912]
    cols_b = ["#CBD5E1", "#1D4E89", "#0F766E"]
    bars_b = ax2.bar(labels_b, vals_b, color=cols_b, width=0.46, edgecolor="#1E293B", lw=0.8)
    ax2.axhline(0.500, color="#DC2626", ls=":", lw=1.15, label="Random Chance (0.50)")
    ax2.set_ylim(0, 1.04)
    ax2.set_ylabel("Real Task-Success AUROC", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) OpenPI π0.5 (LIBERO, 30 Real Rollouts)", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=10)
    ax2.tick_params(axis="x", labelsize=9.2)
    ax2.grid(axis="y", ls="--", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=False)
    for b, v in zip(bars_b, vals_b):
        ax2.text(
            b.get_x() + b.get_width() / 2, v + 0.022, f"{v:.3f}",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F172A"
        )

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=1.3)
    out = os.path.join(FIG_DIR, "fig_1227_exp17_shift_clean.png")
    plt.savefig(out, dpi=240, facecolor="#FFFFFF")
    plt.close(fig)
    return out


def draw_pi05_e2e_figure():
    """Slide 13: OpenPI pi0.5 (3B VLA) End-to-End SR & Base Error (Exp 6B, 45 unseen episodes)."""
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.15), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    regimes = ["Small\n(~17 cm)", "Medium\n(~30 cm)", "Large\n(~42 cm)", "Overall\n(45 eps)"]
    x = np.arange(len(regimes))
    w = 0.35

    dir_sr = [86.7, 26.7, 0.0, 37.8]
    s15_sr = [100.0, 93.3, 100.0, 97.8]
    b1 = ax1.bar(x - w / 2, dir_sr, width=w, color="#94A3B8", edgecolor="#1E293B", lw=0.8, label="S2 Direct → π0.5")
    b2 = ax1.bar(x + w / 2, s15_sr, width=w, color="#0F766E", edgecolor="#1E293B", lw=0.8, label="S1.5 + Frozen π0.5 (Ours)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontsize=9.0)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("Closed-Loop Success (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) Frozen π0.5 Success Rate (5 Unseen Tasks)", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=10)
    ax1.grid(axis="y", ls="--", alpha=0.28)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.3, frameon=False)
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0F172A")

    err_init = [16.8, 29.8, 42.4, 29.7]
    err_fin = [4.5, 3.4, 2.1, 3.3]
    e1 = ax2.bar(x - w / 2, err_init, width=w, color="#DC2626", alpha=0.78, edgecolor="#1E293B", lw=0.8, label="S2 Coarse Arrival")
    e2 = ax2.bar(x + w / 2, err_fin, width=w, color="#1D4E89", edgecolor="#1E293B", lw=0.8, label="After S1.5 Alignment")
    ax2.axhline(15.0, color="#0F766E", ls="--", lw=1.35, label="π0.5 Basin (~15 cm)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes, fontsize=9.0)
    ax2.set_ylim(0, 52)
    ax2.set_ylabel("Base Position Error (cm)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Base Alignment Error Reduction", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=10)
    ax2.grid(axis="y", ls="--", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=8.4, frameon=False)
    for b in list(e1) + list(e2):
        v = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none", alpha=0.88)
        )

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=1.3)
    out = os.path.join(FIG_DIR, "fig_pi05_e2e_clean.png")
    plt.savefig(out, dpi=240, facecolor="#FFFFFF")
    plt.close(fig)
    return out


def draw_pi05_shift_figure():
    """Slide 14: OpenPI pi0.5 Zero-Training Shift Detection (Exp 19A, 30 real rollouts)."""
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.15), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    sigs = ["Map–Policy\nCosine", "Flow Chunk\nVariance", "3D Target\nCoverage"]
    x = np.arange(len(sigs))
    w = 0.34
    auc_b = [0.530, 0.850, 0.925]
    auc_s = [0.468, 0.861, 0.912]
    b1 = ax1.bar(x - w / 2, auc_b, width=w, color="#1D4E89", edgecolor="#1E293B", lw=0.8, label="In-Basin AUROC")
    b2 = ax1.bar(x + w / 2, auc_s, width=w, color="#0F766E", edgecolor="#1E293B", lw=0.8, label="Real Task-Success AUROC")
    ax1.axhline(0.500, color="#DC2626", ls=":", lw=1.2, label="Random Chance (0.50)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sigs, fontsize=9.2)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("Zero-Training AUROC", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) Zero-Train Readiness Signals on π0.5", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=10)
    ax1.grid(axis="y", ls="--", alpha=0.28)
    ax1.legend(loc="upper left", fontsize=8.2, frameon=False)
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#0F172A")

    # Panel (b): Flow-Matching Chunk Variance vs. Base Shift (and SR drop)
    offs = ["0 cm", "8 cm", "20 cm", "30 cm", "40 cm", "47 cm"]
    x2 = np.arange(len(offs))
    sv_vars = [11.8, 7.7, 15.1, 24.7, 43.5, 24.2]
    cols2 = ["#0F766E", "#0F766E", "#64748B", "#B91C1C", "#B91C1C", "#B91C1C"]
    bv = ax2.bar(x2, sv_vars, width=0.52, color=cols2, edgecolor="#1E293B", lw=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(offs, fontsize=9.0)
    ax2.set_ylim(0, 52)
    ax2.set_ylabel("Flow Chunk Variance (×10⁻⁵)", fontsize=10.2, fontweight="bold")
    ax2.set_title("(b) π0.5 Flow Variance Spikes Off-Basin", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=10)
    ax2.grid(axis="y", ls="--", alpha=0.28)
    for b, v in zip(bv, sv_vars):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F172A")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=1.3)
    out = os.path.join(FIG_DIR, "fig_pi05_shift_clean.png")
    plt.savefig(out, dpi=240, facecolor="#FFFFFF")
    plt.close(fig)
    return out


def draw_pi05_zt_d3_figure():
    """Slide 15: OpenPI pi0.5 100% Zero-Training Design 3 E2E (Exp 21 v3, 30 real rollouts -> 96.7%!)."""
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.15), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    regimes = ["Small\n(~17 cm)", "Medium\n(~29 cm)", "Large\n(~41 cm)", "Overall\n(30 eps)"]
    x = np.arange(len(regimes))
    w = 0.35

    dir_sr = [80.0, 40.0, 10.0, 43.3]
    zt_sr = [100.0, 90.0, 100.0, 96.7]
    b1 = ax1.bar(x - w / 2, dir_sr, width=w, color="#94A3B8", edgecolor="#1E293B", lw=0.8, label="S2 Direct → π0.5")
    b2 = ax1.bar(x + w / 2, zt_sr, width=w, color="#0F766E", edgecolor="#1E293B", lw=0.8, label="Zero-Train Design 3 (Ours)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontsize=9.0)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("Closed-Loop Success (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) 100% Zero-Train E2E SR on π0.5 (0 Probe)", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=10)
    ax1.grid(axis="y", ls="--", alpha=0.28)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.3, frameon=False)
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")

    err_init = [16.8, 28.9, 41.1, 28.9]
    err_zt = [5.9, 6.3, 7.1, 6.4]
    e1 = ax2.bar(x - w / 2, err_init, width=w, color="#DC2626", alpha=0.78, edgecolor="#1E293B", lw=0.8, label="S2 Coarse Arrival")
    e2 = ax2.bar(x + w / 2, err_zt, width=w, color="#1D4E89", edgecolor="#1E293B", lw=0.8, label="After Zero-Train D3")
    ax2.axhline(15.0, color="#0F766E", ls="--", lw=1.35, label="π0.5 Basin (~15 cm)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes, fontsize=9.0)
    ax2.set_ylim(0, 50)
    ax2.set_ylabel("Base Position Error (cm)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Zero-Train Base Alignment (0 Oracle)", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=10)
    ax2.grid(axis="y", ls="--", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=8.4, frameon=False)
    for b in list(e1) + list(e2):
        v = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none", alpha=0.88)
        )

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=1.3)
    out = os.path.join(FIG_DIR, "fig_pi05_zt_d3_clean.png")
    plt.savefig(out, dpi=240, facecolor="#FFFFFF")
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = draw_clean_system_overview()
    p2 = draw_pi05_e2e_figure()
    p3 = draw_pi05_shift_figure()
    p4 = draw_pi05_zt_d3_figure()
    print("Generated:", p1, p2, p3, p4)
