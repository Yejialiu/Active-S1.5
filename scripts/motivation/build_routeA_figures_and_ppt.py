"""
Generate Route A figures and build the refactored PPT (12_24.pptx) addressing all advisor feedback:
  1. Focus Challenges on 2 core points (S2-S1 Spatial/Execution Gap + Real-Time Lightweight Edge)
  2. Bidirectional Coupled S2 <-> S1.5 <-> S1 Architecture diagram (system_overview_v4_coupled.png)
  3. Paradigm Comparison Slide (Pure Cloud vs SuperSONIC vs pi1 vs Ours)
  4. 2x2 Coupling Proof Slide (Exp 10 + Exp 12 + Exp 13 + Exp 14)
  5. Local Edge Stack & Offline Fallback Slide (Exp 11)
  6. Own Standard S2+S1 (Fail) vs S2+S1.5+S1 (Pass) Demo Video (Slide 14), removing external Mobi-pi/N2M demo slide
"""
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

FIG_DIR = "/data/yjliu/robot/NWMM/docs/figures/active_sensing_ppt"
os.makedirs(FIG_DIR, exist_ok=True)

SRC_PPT = "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_22.pptx"
DST_PPT = "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_24.pptx"
DEMO_MP4 = "/data/yjliu/robot/NWMM/results/motivation/videos/s2s1_vs_s15_comparison_demo.mp4"
DEMO_POSTER = "/data/yjliu/robot/NWMM/results/motivation/videos/keyframes_comparison/stage1_s2s1_fail.png"

FONT = "Georgia"
NAVY = RGBColor(0x1D, 0x4E, 0x89)
DARK = RGBColor(0x0F, 0x17, 0x2A)
SLATE = RGBColor(0x33, 0x41, 0x55)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
CRIMSON = RGBColor(0xB9, 0x1C, 0x1C)
LIGHT_BG = RGBColor(0xF1, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def draw_routeA_2x2_figure():
    """Panel (a): 2x2 Factorial Coupling Proof (Exp 10/12/14). Panel (b): S1.5 -> S2 3D Feedback (Exp 13 vs 11)."""
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15), dpi=220)

    # Panel (a): 2x2 Factorial Proof across 5 Unseen Kitchens (non-zero S2 arrivals, N=28)
    labels = [
        "Standard\nS2 → S1\n(No Base, No 3D)",
        "Decoupled\n3D Geom-Only\n(No S1 Probe)",
        "Pure 3D→S1\nNo Base Move\n(No Base, +3D)",
        "S1.5 Base\nOnly (Blind S1)\n(+Base, No 3D)",
        "Full Coupled\nS1.5 + 3D→S1\n(+Base, +3D)",
    ]
    vals = [0.0, 0.0, 0.0, 25.0, 32.1]
    cols = ["#94A3B8", "#D97706", "#EF4444", "#2563EB", "#0F766E"]
    bars = ax1.bar(labels, vals, color=cols, width=0.58, edgecolor="#0F172A", lw=0.9)
    ax1.set_ylim(0, 44)
    ax1.set_ylabel("Frozen S1 Success Rate (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) 2×2 Coupling Proof (5 Unseen Kitchens, N=28)", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=8)
    ax1.tick_params(axis="x", labelsize=8.0)
    ax1.grid(axis="y", ls="--", alpha=0.35)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    # Annotate L8 jump on the winning bar
    ax1.annotate(
        "+7.1 pp pooled\n(L8: 0% → 75%)\n0.37 ms/step",
        xy=(4, 32.1), xytext=(2.85, 36.2),
        fontsize=8.2, fontweight="bold", color="#0F766E", ha="center",
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec="#0F766E", lw=0.9),
    )

    # Panel (b): S1.5 -> S2 3D Feedback Coupling (Local Qwen2.5-VL-3B, Exp 13 vs Exp 11)
    cats = ["Close-FOV\n3D Centroid Err", "Close-FOV\nBase Pose Err", "Overall\n3D Centroid Err"]
    ow = [59.9, 33.3, 46.4]
    bi = [23.9, 13.5, 26.2]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax2.bar(x - w / 2, ow, width=w, color="#DC2626", alpha=0.82, edgecolor="#0F172A", lw=0.9, label="One-Way S2 → S1.5")
    b2 = ax2.bar(x + w / 2, bi, width=w, color="#1D4E89", edgecolor="#0F172A", lw=0.9, label="Bidirectional S2 ↔ S1.5")
    ax2.axhline(15.0, color="#16A34A", ls="--", lw=1.4, label="S1 Basin (15 cm)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9.2)
    ax2.set_ylim(0, 74)
    ax2.set_ylabel("Error (cm, Lower = Better)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) S1.5 → S2 3D Feedback (Local Qwen2.5-VL-3B)", fontsize=11.0, fontweight="bold", color="#1D4E89", pad=8)
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=1.2)
    out = os.path.join(FIG_DIR, "fig_routeA_2x2_coupling.png")
    plt.savefig(out, dpi=220)
    plt.close(fig)
    return out


def _draw_iso_cube(ax, x, y, dx=0.14, dy=0.08, dz=0.14, fc="#1D4E89", ec="#0F172A", lw=0.6, alpha=0.92, z=5):
    from matplotlib.patches import Polygon
    # Top face
    top = [(x, y + dz), (x + dx, y + dz + dy), (x + 2 * dx, y + dz), (x + dx, y + dz - dy)]
    # Left face
    left = [(x, y), (x + dx, y - dy), (x + dx, y + dz - dy), (x, y + dz)]
    # Right face
    right = [(x + dx, y - dy), (x + 2 * dx, y), (x + 2 * dx, y + dz), (x + dx, y + dz - dy)]
    ax.add_patch(Polygon(top, closed=True, fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z))
    ax.add_patch(Polygon(left, closed=True, fc=fc, ec=ec, lw=lw, alpha=alpha * 0.82, zorder=z))
    ax.add_patch(Polygon(right, closed=True, fc=fc, ec=ec, lw=lw, alpha=alpha * 0.65, zorder=z))


def draw_bidirectional_architecture():
    """Visual-first, minimal-text bidirectional S2 <-> S1.5 <-> S1/S0 architecture diagram."""
    from matplotlib.patches import Circle, Rectangle, Wedge, Polygon
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, ax = plt.subplots(figsize=(12.4, 5.4), dpi=240)
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def card(x, y, w, h, title, sub, fc, ec, header_h=0.48):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.14", fc=fc, ec=ec, lw=2.0, zorder=2))
        ax.add_patch(FancyBboxPatch((x, y + h - header_h), w, header_h, boxstyle="round,pad=0.03,rounding_size=0.12", fc=ec, ec=ec, lw=1.0, zorder=3))
        ax.text(x + w / 2, y + h - header_h * 0.48, title, ha="center", va="center", fontsize=10.6, fontweight="bold", color="#FFFFFF", zorder=4)
        if sub:
            ax.text(x + w / 2, y + 0.16, sub, ha="center", va="center", fontsize=8.2, fontweight="bold", color=ec, zorder=4)

    def arrow(p1, p2, label, col, rad=0.0, lx_off=0.0, ly_off=0.0):
        arr = FancyArrowPatch(
            p1, p2, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=7.5,head_width=4.8",
            color=col, lw=2.3, zorder=8
        )
        ax.add_patch(arr)
        mx = (p1[0] + p2[0]) / 2 + lx_off
        my = (p1[1] + p2[1]) / 2 + ly_off
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.8, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec=col, lw=0.9, alpha=0.96), zorder=9)

    # =========================================================================
    # 1. TOP-LEFT: S2 Edge VLM (Camera Frame + 2D BBox + Offline Badge)
    # =========================================================================
    card(0.20, 3.05, 3.15, 2.15, "S2: Edge VLM", "Local Qwen2.5-VL-3B · Offline", "#EFF6FF", "#1D4E89")
    # Mini RGB camera frame
    fx, fy, fw, fh = 0.48, 3.46, 1.55, 1.12
    ax.add_patch(Rectangle((fx, fy), fw, fh, fc="#E2E8F0", ec="#475569", lw=1.2, zorder=4))
    # Cabinet body + open door inside frame
    ax.add_patch(Rectangle((fx + 0.18, fy + 0.14), 0.72, 0.84, fc="#94A3B8", ec="#334155", lw=0.9, zorder=5))
    ax.add_patch(Polygon([(fx + 0.90, fy + 0.14), (fx + 1.32, fy + 0.28), (fx + 1.32, fy + 0.96), (fx + 0.90, fy + 0.98)],
                         closed=True, fc="#3B82F6", ec="#1E3A8A", lw=1.0, alpha=0.85, zorder=5))
    # Dashed 2D bounding box
    ax.add_patch(Rectangle((fx + 0.82, fy + 0.10), 0.56, 0.92, fc="none", ec="#DC2626", lw=1.6, ls="--", zorder=6))
    ax.text(fx + 1.10, fy + 1.07, "2D Box", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#DC2626", zorder=6)
    # Prompt + Offline visual pills on the right side of S2 card
    ax.text(2.68, 4.30, '"Close\ndoor"', ha="center", va="center", fontsize=8.2, fontweight="bold", color="#1D4E89",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#1D4E89", lw=1.0), zorder=5)
    ax.text(2.68, 3.70, "0 Cloud\nAPI", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F766E",
            bbox=dict(boxstyle="round,pad=0.20", fc="#CCFBF1", ec="#0F766E", lw=0.9), zorder=5)

    # =========================================================================
    # 2. BOTTOM-LEFT: S0 Mobile Base (Top-Down Path p0 -> View 2 -> p*)
    # =========================================================================
    card(0.20, 0.25, 3.15, 2.25, "S0: 20 Hz Mobile Base", "Real Wheel Drive · 100% Safe", "#FFFBEB", "#B45309")
    # Mini top-down floor map
    mx, my, mw, mh = 0.42, 0.62, 2.70, 1.28
    ax.add_patch(Rectangle((mx, my), mw, mh, fc="#FFFFFF", ec="#CBD5E1", lw=1.0, zorder=4))
    # Obstacle block + target door bar
    ax.add_patch(Rectangle((mx + 0.12, my + 0.85), 0.72, 0.34, fc="#94A3B8", ec="#475569", lw=0.9, zorder=5))
    ax.add_patch(Rectangle((mx + 0.95, my + 0.98), 0.75, 0.16, fc="#1D4E89", ec="#0F172A", lw=0.9, zorder=5))
    # Green S1 basin circle around p*
    ax.add_patch(Circle((mx + 1.48, my + 0.48), 0.30, fc="#DCFCE7", ec="#16A34A", ls="--", lw=1.2, zorder=4))
    # Trajectory curve p0 -> View2 -> p*
    px_t = [mx + 2.32, mx + 2.02, mx + 1.48]
    py_t = [my + 0.30, my + 0.68, my + 0.48]
    ax.plot(px_t, py_t, color="#2563EB", lw=2.2, zorder=5)
    # p0 red dot, View2 amber dot, p* green star
    ax.scatter([px_t[0]], [py_t[0]], s=55, c="#DC2626", edgecolors="#0F172A", lw=0.9, zorder=6)
    ax.text(px_t[0], py_t[0] - 0.18, "p₀", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#DC2626", zorder=6)
    ax.scatter([px_t[1]], [py_t[1]], s=45, c="#F59E0B", edgecolors="#0F172A", lw=0.9, zorder=6)
    ax.text(px_t[1] + 0.08, py_t[1] + 0.12, "Scan", ha="left", va="bottom", fontsize=7.2, fontweight="bold", color="#B45309", zorder=6)
    ax.scatter([px_t[2]], [py_t[2]], s=110, marker="*", c="#16A34A", edgecolors="#0F172A", lw=0.8, zorder=7)
    ax.text(px_t[2] - 0.06, py_t[2] - 0.16, "p*", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#16A34A", zorder=7)
    # FOV cone from p*
    ax.add_patch(Wedge((px_t[2], py_t[2]), 0.48, 65, 125, fc="#F59E0B", alpha=0.22, zorder=5))

    # =========================================================================
    # 3. CENTER HUB: S1.5 Persistent 3D Middleware (3 Stacked Visual Graphics!)
    # =========================================================================
    card(4.20, 0.25, 4.10, 4.95, "S1.5: Persistent 3D Middleware", "Online M_t = (V_target, V_obs, n̂)  ·  < 2 GB VRAM", "#F0FDFA", "#0F766E")

    # --- Sub-panel A (Top): Isometric 3D Voxel Map + 3D Sanity Gate ---
    ax.add_patch(FancyBboxPatch((4.40, 3.30), 3.70, 1.32, boxstyle="round,pad=0.03,rounding_size=0.10", fc="#FFFFFF", ec="#99F6E4", lw=1.3, zorder=3))
    ax.text(4.52, 4.50, "1. Online 2 cm 3D Map & Sanity Gate", ha="left", va="top", fontsize=8.4, fontweight="bold", color="#0F766E", zorder=4)
    # Draw cluster of 3D obstacle cubes (gray) + target door cubes (navy)
    for ox, oy in [(4.62, 3.55), (4.86, 3.45), (4.62, 3.75)]:
        _draw_iso_cube(ax, ox, oy, dx=0.11, dy=0.06, dz=0.11, fc="#94A3B8", z=5)
    for tx, ty in [(5.28, 3.60), (5.50, 3.50), (5.28, 3.80), (5.50, 3.70), (5.28, 4.00), (5.50, 3.90)]:
        _draw_iso_cube(ax, tx, ty, dx=0.11, dy=0.06, dz=0.11, fc="#1D4E89", z=6)
    # Yellow 3D centroid + Teal surface normal arrow
    ax.scatter([5.52], [3.86], s=55, c="#FACC15", edgecolors="#0F172A", lw=0.9, zorder=7)
    ax.annotate("", xy=(6.02, 3.68), xytext=(5.54, 3.85), arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=2.2), zorder=7)
    ax.text(6.05, 3.65, "n̂", fontsize=9.0, fontweight="bold", color="#0F766E", zorder=7)
    # Right side compact badge: 3D Sanity Gate (-60% close-FOV err)
    ax.text(7.22, 4.06, "3D Sanity Gate", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1D4E89", zorder=5)
    ax.text(7.22, 3.66, "Close-FOV Err\n-60%", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F766E",
            bbox=dict(boxstyle="round,pad=0.18", fc="#CCFBF1", ec="#0F766E", lw=0.9), zorder=5)

    # --- Sub-panel B (Middle): Macro GPU Zero-Render Pose Optimizer (21.9 ms) ---
    ax.add_patch(FancyBboxPatch((4.40, 1.90), 3.70, 1.26, boxstyle="round,pad=0.03,rounding_size=0.10", fc="#FFFFFF", ec="#99F6E4", lw=1.3, zorder=3))
    ax.text(4.52, 3.04, "2. Macro GPU Pose Opt (21.9 ms)", ha="left", va="top", fontsize=8.4, fontweight="bold", color="#0F766E", zorder=4)
    # Mini top-down candidate pose grid
    gx0, gy0 = 4.58, 2.02
    ax.add_patch(Rectangle((gx0, gy0), 1.75, 0.78, fc="#F8FAFC", ec="#CBD5E1", lw=0.9, zorder=4))
    ax.add_patch(Rectangle((gx0 + 0.06, gy0 + 0.56), 0.52, 0.18, fc="#94A3B8", zorder=5))
    ax.add_patch(Rectangle((gx0 + 0.68, gy0 + 0.60), 0.52, 0.13, fc="#1D4E89", zorder=5))
    # Collision red X's
    ax.scatter([gx0 + 0.25, gx0 + 0.45, gx0 + 0.25], [gy0 + 0.40, gy0 + 0.40, gy0 + 0.20], s=28, marker="x", c="#DC2626", lw=1.4, zorder=6)
    # Feasible scored candidates (viridis-like)
    fx_c = [gx0 + 0.75, gx0 + 0.98, gx0 + 1.22, gx0 + 1.48, gx0 + 0.75, gx0 + 0.98, gx0 + 1.22, gx0 + 1.48]
    fy_c = [gy0 + 0.38, gy0 + 0.38, gy0 + 0.38, gy0 + 0.38, gy0 + 0.18, gy0 + 0.18, gy0 + 0.18, gy0 + 0.18]
    fc_c = ["#3B528B", "#21918C", "#5EC962", "#440154", "#440154", "#3B528B", "#21918C", "#440154"]
    ax.scatter(fx_c, fy_c, s=26, c=fc_c, edgecolors="#0F172A", lw=0.4, zorder=6)
    # Winning star p*
    ax.scatter([gx0 + 1.15], [gy0 + 0.38], s=95, marker="*", c="#16A34A", edgecolors="#0F172A", lw=0.7, zorder=7)
    # Right side compact badge
    ax.text(7.22, 2.58, "3D + S1 Probe", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#9D174D", zorder=5)
    ax.text(7.22, 2.20, "Zero-Render\n49 Hz", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F766E",
            bbox=dict(boxstyle="round,pad=0.18", fc="#CCFBF1", ec="#0F766E", lw=0.9), zorder=5)

    # --- Sub-panel C (Bottom): Micro 3D -> S1 Action Residual (0.37 ms/step) ---
    ax.add_patch(FancyBboxPatch((4.40, 0.56), 3.70, 1.20, boxstyle="round,pad=0.03,rounding_size=0.10", fc="#FFFFFF", ec="#99F6E4", lw=1.3, zorder=3))
    ax.text(4.52, 1.66, "3. Micro 3D → S1 Guidance (0.37 ms)", ha="left", va="top", fontsize=8.4, fontweight="bold", color="#0F766E", zorder=4)
    # Mini EEF steering diagram
    ex0, ey0 = 4.58, 0.68
    ax.add_patch(Rectangle((ex0, ey0), 1.75, 0.74, fc="#F8FAFC", ec="#CBD5E1", lw=0.9, zorder=4))
    # Target voxels bar on right, obstacle block on top
    ax.add_patch(Rectangle((ex0 + 1.42, ey0 + 0.16), 0.22, 0.44, fc="#1D4E89", zorder=5))
    ax.add_patch(Rectangle((ex0 + 0.62, ey0 + 0.54), 0.38, 0.16, fc="#94A3B8", zorder=5))
    # EEF circle + blind dashed S1 arrow (misses) + solid teal 3D-guided arrow (hits!)
    ax.scatter([ex0 + 0.28], [ey0 + 0.28], s=50, c="#9D174D", edgecolors="#0F172A", lw=0.9, zorder=6)
    ax.text(ex0 + 0.28, ey0 + 0.12, "EEF", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#9D174D", zorder=6)
    ax.annotate("", xy=(ex0 + 1.28, ey0 + 0.58), xytext=(ex0 + 0.34, ey0 + 0.31),
                arrowprops=dict(arrowstyle="-|>", color="#94A3B8", lw=1.5, ls="--"), zorder=5)
    ax.annotate("", xy=(ex0 + 1.40, ey0 + 0.38), xytext=(ex0 + 0.34, ey0 + 0.29),
                arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=2.2), zorder=7)
    ax.scatter([ex0 + 0.82], [ey0 + 0.50], s=32, marker="x", c="#DC2626", lw=1.4, zorder=7)
    # Right side compact badge
    ax.text(7.22, 1.20, "Δa_3D + Shield", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F766E", zorder=5)
    ax.text(7.22, 0.84, "L8: 0% → 75%", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#16A34A",
            bbox=dict(boxstyle="round,pad=0.18", fc="#DCFCE7", ec="#16A34A", lw=0.9), zorder=5)

    # =========================================================================
    # 4. RIGHT: S1 Frozen Policy (Visual Neural Net + Arm Icon + Result Badge)
    # =========================================================================
    card(9.15, 0.85, 3.05, 3.75, "S1: Frozen Policy", "π0.5 / GAM / BC · 0 Retrain", "#FDF2F8", "#9D174D")

    # Visual mini neural-network icon (3 layers of nodes)
    nx_layers = [9.55, 10.10, 10.65]
    ny_layers = [[3.35, 3.65, 3.95], [3.25, 3.55, 3.85, 4.05], [3.50, 3.80]]
    for li in range(len(nx_layers) - 1):
        for y1 in ny_layers[li]:
            for y2 in ny_layers[li + 1]:
                ax.plot([nx_layers[li], nx_layers[li + 1]], [y1, y2], color="#F9A8D4", lw=0.8, zorder=4)
    for x_l, ys_l in zip(nx_layers, ny_layers):
        ax.scatter([x_l] * len(ys_l), ys_l, s=36, c="#9D174D", edgecolors="#FFFFFF", lw=0.6, zorder=5)
    ax.text(11.48, 3.65, "FROZEN\nWeights", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#9D174D",
            bbox=dict(boxstyle="round,pad=0.20", fc="#FCE7F3", ec="#9D174D", lw=1.0), zorder=5)

    # Visual mini manipulation scene (robot arm closing door cleanly)
    ax.add_patch(FancyBboxPatch((9.42, 1.85), 2.50, 1.12, boxstyle="round,pad=0.03,rounding_size=0.10", fc="#FFFFFF", ec="#FBCFE8", lw=1.2, zorder=4))
    # Stylized 2-link arm reaching & closing door
    ax.plot([9.68, 10.12, 10.75], [2.05, 2.65, 2.48], color="#334155", lw=4.0, solid_capstyle="round", zorder=5)
    ax.scatter([9.68, 10.12, 10.75], [2.05, 2.65, 2.48], s=42, c="#0F766E", edgecolors="#0F172A", lw=0.8, zorder=6)
    ax.add_patch(Rectangle((10.88, 2.02), 0.18, 0.78, fc="#1D4E89", ec="#0F172A", lw=0.9, zorder=5))
    ax.annotate("", xy=(11.35, 2.42), xytext=(11.08, 2.42), arrowprops=dict(arrowstyle="-|>", color="#16A34A", lw=2.2), zorder=6)
    ax.text(11.58, 2.42, "PASS", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#16A34A",
            bbox=dict(boxstyle="round,pad=0.16", fc="#DCFCE7", ec="#16A34A", lw=0.9), zorder=6)

    # Bottom gain summary pill inside S1 card
    ax.text(10.67, 1.42, "Macro + Micro Coupled Gain\n0% → 32.1% SR (+7.1 pp over Base-Only)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#9D174D", lw=1.0), zorder=5)

    # =========================================================================
    # 5. CLEAN BIDIRECTIONAL COUPLING ARROWS (Short 2-Word Tags)
    # =========================================================================
    # S2 <-> S1.5
    arrow((3.38, 4.42), (4.18, 4.42), "2D Box", "#1D4E89", rad=-0.16, ly_off=0.26)
    arrow((4.18, 3.62), (3.38, 3.62), "3D Re-Ground", "#0F766E", rad=-0.16, ly_off=-0.28)

    # S0 <-> S1.5
    arrow((4.18, 1.85), (3.38, 1.85), "p* / Scan", "#B45309", rad=0.16, ly_off=0.26)
    arrow((3.38, 0.98), (4.18, 0.98), "RGB-D + Odom", "#475569", rad=0.16, ly_off=-0.28)

    # S1.5 <-> S1
    arrow((8.32, 3.65), (9.12, 3.65), "Macro p*", "#0F766E", rad=-0.16, ly_off=0.26)
    arrow((9.12, 2.75), (8.32, 2.75), "S1 Probe", "#9D174D", rad=0.0, ly_off=0.0)
    arrow((8.32, 1.75), (9.12, 1.75), "Micro Δa_3D", "#0F766E", rad=0.16, ly_off=-0.28)

    plt.tight_layout(pad=0.15)
    out = os.path.join(FIG_DIR, "system_overview_v4_coupled.png")
    plt.savefig(out, dpi=240)
    plt.close(fig)
    return out


def clear_slide(sl):
    for sp in list(sl.shapes):
        el = sp._element
        el.getparent().remove(el)


def set_white_bg(sl):
    bg = sl.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = WHITE


def add_title(sl, text):
    tb = sl.shapes.add_textbox(Inches(0.65), Inches(0.32), Inches(12.0), Inches(0.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(33)
    r.font.color.rgb = DARK


def add_bullets(sl, x, y, w, h, items, pt=21.0, space_after=22):
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (head, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r0 = p.add_run()
        r0.text = "• "
        r0.font.name = FONT
        r0.font.size = Pt(pt)
        r0.font.bold = True
        r0.font.color.rgb = NAVY
        r1 = p.add_run()
        r1.text = head + ": "
        r1.font.name = FONT
        r1.font.size = Pt(pt)
        r1.font.bold = True
        r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT
        r2.font.size = Pt(pt)
        r2.font.color.rgb = DARK


def add_picture_fit(sl, img_path, x, y, w, h):
    from PIL import Image
    im = Image.open(img_path)
    iw, ih = im.size
    box_ratio = w / h
    img_ratio = iw / ih
    if img_ratio > box_ratio:
        rw = w
        rh = w / img_ratio
        rx = x
        ry = y + (h - rh) / 2
    else:
        rh = h
        rw = h * img_ratio
        ry = y
        rx = x + (w - rw) / 2
    sl.shapes.add_picture(img_path, Inches(rx), Inches(ry), width=Inches(rw), height=Inches(rh))


def move_slide(prs, old_idx, new_idx):
    xml_slides = prs.slides._sldIdLst
    slides = list(xml_slides)
    el = slides[old_idx]
    xml_slides.remove(el)
    xml_slides.insert(new_idx, el)


def delete_slide(prs, idx):
    rId = prs.slides._sldIdLst[idx].rId
    prs.part.drop_rel(rId)
    del prs.slides._sldIdLst[idx]


def build_ppt(fig_2x2, fig_arch):
    shutil.copy2(SRC_PPT, DST_PPT)
    prs = Presentation(DST_PPT)
    blank = prs.slide_layouts[6]

    # 1) Slide 7 (idx 6): Focus Challenges on 2 Core Points
    s_ch = prs.slides[6]
    clear_slide(s_ch)
    set_white_bg(s_ch)
    add_title(s_ch, "Two Core Challenges")
    add_bullets(
        s_ch, 0.65, 1.65, 12.00, 5.10,
        [
            (
                "1. S2–S1 Spatial & Execution Gap",
                "Coarse S2 arrival (~35–40 cm off) breaks frozen S1's ~15 cm execution basin; "
                "close-range 2D VLM FOV bleed corrupts target grounding; and unseen kitchen geometry shifts "
                "cause blind S1 execution to miss without 3D state coupling."
            ),
            (
                "2. Real-Time Lightweight Edge Execution",
                "Cloud-only S2 fails offline (0% SR) and suffers network latency/concurrency bottlenecks; "
                "3DGS/world-model rendering is too slow. We need a zero-render, collision-free 3D bridge "
                "running fully on-device (~20 ms pose opt, 0.37 ms/step S1 coupling, < 2 GB VRAM)."
            ),
        ],
        pt=21.5, space_after=28
    )

    # 2) Slide 10 (idx 9): System Overview -> Replace with Bidirectional Coupled Architecture
    s_ov = prs.slides[9]
    clear_slide(s_ov)
    set_white_bg(s_ov)
    add_title(s_ov, "System Overview: Bidirectional S2 ↔ S1.5 ↔ S1/S0 Coupling")
    add_picture_fit(s_ov, fig_arch, 0.25, 1.25, 12.83, 5.85)

    # 3) Slide 14 (idx 13): Own Comparison Demo Video
    s_demo = prs.slides[13]
    clear_slide(s_demo)
    set_white_bg(s_demo)
    add_title(s_demo, "Demo: Standard S2+S1 (Fail) vs. S2+S1.5+S1 (Pass)")
    s_demo.shapes.add_movie(
        DEMO_MP4,
        Inches(0.75), Inches(1.22), Inches(11.83), Inches(6.00),
        poster_frame_image=DEMO_POSTER,
        mime_type="video/mp4",
    )

    # 4) Remove Slide 15 (idx 14): External Mobi-pi / N2M Demo Video slide
    if len(prs.slides) >= 15:
        delete_slide(prs, 14)

    # 5) Add New Slide: Paradigm Comparison (Pure Cloud / SuperSONIC / pi1 / Ours) -> place after Related Work (idx 3)
    s_cmp = prs.slides.add_slide(blank)
    set_white_bg(s_cmp)
    add_title(s_cmp, "Positioning vs. Emerging Embodied Paradigms")

    rows, cols = 5, 6
    tbl_shape = s_cmp.shapes.add_table(rows, cols, Inches(0.45), Inches(1.30), Inches(12.43), Inches(4.55))
    tbl = tbl_shape.table
    col_widths = [2.25, 1.95, 1.95, 1.95, 2.15, 2.18]
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    headers = ["Paradigm", "Cloud / Offline", "S1 Retraining", "Explicit 3D", "S2–S1 Gap Handling", "Key Limitation"]
    data = [
        ["Pure Cloud E2E\n(Cloud VLM / Astra)", "Cloud-Only\n(Offline: 0%)", "None (Cloud)", "None (2D RGB)", "No S1; relies on\ncloud latency/net", "Offline failure, cost,\nclose-FOV / 3D blind"],
        ["Edge Full-Stack\n(NVIDIA SuperSONIC)", "100% On-Device\n(Jetson Thor)", "Heavy Retrain\n(Qwen-9B + RL)", "Implicit\n(Latent Tokens)", "Unified S1+S0\nretrained end-to-end", "High data & training\ncost per embodiment"],
        ["Long-Horizon VLA\n(π1 / π0.5 / GAM)", "Local S1\n(+ Optional S2)", "Pretrained /\nFinetuned S1", "None (2D RGB)", "Tight ~15 cm basin;\nOOD arrival fails", "Breaks under 35 cm\nS2 arrival / OOD"],
        ["Ours: Local S2 ↔\nS1.5 (3D) ↔ S1/S0", "100% On-Device\n+ Offline Fallback", "ZERO Retrain\n(Frozen S1)", "Online 2 cm\nSparse Voxels", "Macro 21.9 ms S0 +\nMicro 0.37 ms 3D→S1", "Plug-and-play edge\n(<2 GB VRAM, 20 Hz)"],
    ]

    for ci, h in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = FONT
        r.font.size = Pt(14.5)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for ri, row in enumerate(data, start=1):
        is_ours = (ri == 4)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xEC, 0xFD, 0xF5) if is_ours else (WHITE if ri % 2 == 1 else LIGHT_BG)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(13.0)
            r.font.bold = is_ours or (ci == 0)
            r.font.color.rgb = TEAL if is_ours else DARK

    tb = s_cmp.shapes.add_textbox(Inches(0.55), Inches(6.15), Inches(12.23), Inches(0.80))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "Focus on Local Edge Optimization: eliminates cloud dependency & retraining cost while directly addressing 3D spatial/FOV limitations of pure-cloud and frozen-S1 systems."
    r.font.name = FONT
    r.font.size = Pt(16.5)
    r.font.bold = True
    r.font.color.rgb = NAVY

    move_slide(prs, len(prs.slides) - 1, 3)

    # 6) Add New Result Slide: 2x2 Bidirectional Coupling Proof (Exp 10/12/13/14) -> place after Unseen RoboCasa slide
    s_r3 = prs.slides.add_slide(blank)
    set_white_bg(s_r3)
    add_title(s_r3, "Results: Bidirectional S2 ↔ S1.5 ↔ S1 Coupling (2×2 Proof)")
    add_picture_fit(s_r3, fig_2x2, 0.35, 1.25, 12.63, 4.75)
    tb3 = s_r3.shapes.add_textbox(Inches(0.50), Inches(6.18), Inches(12.33), Inches(0.85))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p3 = tf3.paragraphs[0]
    p3.alignment = PP_ALIGN.CENTER
    r3 = p3.add_run()
    r3.text = "Macro S1.5 alignment fixes visual/kinematic OOD (0% → 25.0%); micro 3D→S1 residual (+0.37 ms) boosts SR to 32.1% (L8: 0% → 75%). Upward S1.5→S2 feedback cuts close-FOV error by 60%."
    r3.font.name = FONT
    r3.font.size = Pt(16.0)
    r3.font.bold = True
    r3.font.color.rgb = DARK

    # 7) Add New Result Slide: Local Edge Stack & Offline Fallback (Exp 11)
    s_r4 = prs.slides.add_slide(blank)
    set_white_bg(s_r4)
    add_title(s_r4, "Results: Local Edge Stack & Offline Fallback (Zero Cloud)")
    add_picture_fit(s_r4, os.path.join(FIG_DIR, "fig_exp11_local_edge_fallback.png"), 0.35, 1.25, 12.63, 4.75)
    tb4 = s_r4.shapes.add_textbox(Inches(0.50), Inches(6.18), Inches(12.33), Inches(0.85))
    tf4 = tb4.text_frame
    tf4.word_wrap = True
    p4 = tf4.paragraphs[0]
    p4.alignment = PP_ALIGN.CENTER
    r4 = p4.add_run()
    r4.text = "Pure Cloud fails offline (0%) and at coarse arrival (0%). Local Qwen2.5-VL-3B + S1.5 achieves 25.0% SR (Large 40%, 100% collision-free) and 21.4% SR even under 0-query offline fallback."
    r4.font.name = FONT
    r4.font.size = Pt(16.0)
    r4.font.bold = True
    r4.font.color.rgb = DARK

    # Place s_r3 and s_r4 right before Core Novelty & Demo (so order is: Exp1, Exp2, Exp3_Coupling, Exp4_LocalEdge, Core Novelty, Our Demo)
    # Currently: idx 12 = Exp2 (Unseen RoboCasa), idx 13 = Core Novelty, idx 14 = Our Demo, idx 15 = s_r3, idx 16 = s_r4
    move_slide(prs, len(prs.slides) - 2, 13)
    move_slide(prs, len(prs.slides) - 1, 14)

    prs.save(DST_PPT)
    print(f"Saved polished Route A PPT -> {DST_PPT} ({len(prs.slides)} slides, {os.path.getsize(DST_PPT)//1024} KB)")


if __name__ == "__main__":
    f2x2 = draw_routeA_2x2_figure()
    farch = draw_bidirectional_architecture()
    build_ppt(f2x2, farch)
