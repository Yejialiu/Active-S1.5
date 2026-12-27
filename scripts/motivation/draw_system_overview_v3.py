import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle, Rectangle
import numpy as np

plt.rcParams["font.family"] = "DejaVu Sans"

fig, ax = plt.subplots(figsize=(16.0, 5.7), dpi=240)
ax.set_xlim(0, 16.0)
ax.set_ylim(0, 5.7)
ax.axis("off")
fig.patch.set_facecolor("white")

# Human-crafted SenSys / MoViD restrained palette:
# ONLY 1 muted borderless background tint per macro module; ZERO rainbow pills; ZERO nested boxes!
INK   = "#1F2937"
MUTED = "#4B5563"
BLUE  = "#2B5B84"
LBLUE = "#8FB0CC"
GRAY  = "#9CA3AF"
SAGE  = "#2F6F5E"
TERRA = "#B45339"
OCHRE = "#B87D3B"
WHITE = "#FFFFFF"

ZONE_IN  = "#F3F4F6"   # soft cool gray (Input)
ZONE_1   = "#FBF4EC"   # soft warm sand (Design 1)
ZONE_2   = "#EFF5F2"   # soft pale sage (Design 2)
ZONE_3   = "#FBF8EB"   # soft ivory     (Design 3)
ZONE_OUT = "#EEF3F8"   # soft ice blue  (Output)


def zone(x, y, w, h, fc, r=0.22, z=1):
    """Single borderless background tint per module."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                                facecolor=fc, edgecolor="none", linewidth=0, zorder=z))


def arr(p1, p2, c=INK, lw=1.8, ls="-", rad=0.0, z=6):
    ax.add_patch(FancyArrowPatch(p1, p2, connectionstyle=f"arc3,rad={rad}",
                                 arrowstyle="-|>,head_length=6.2,head_width=3.8",
                                 color=c, lw=lw, ls=ls, zorder=z))


def badge(x, y, n):
    ax.add_patch(Circle((x, y), 0.16, fc=WHITE, ec=INK, lw=1.3, zorder=6))
    ax.text(x, y, str(n), ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK, zorder=7)


def draw_iso_3d_voxel_cube(ax, ox, oy, sx=1.68, sy=1.08):
    p_bl = (ox, oy)
    p_br = (ox + sx*0.58, oy - sy*0.24)
    p_fr = (ox + sx*1.05, oy + sy*0.04)
    p_fl = (ox + sx*0.47, oy + sy*0.28)
    hz = sy * 0.78

    ax.add_patch(Polygon([p_bl, p_br, p_fr, p_fl], closed=True, fc=WHITE, ec="#D1D5DB", lw=0.8, zorder=2))
    p_bl_t = (p_bl[0], p_bl[1] + hz)
    p_fl_t = (p_fl[0], p_fl[1] + hz)
    p_fr_t = (p_fr[0], p_fr[1] + hz)
    ax.add_patch(Polygon([p_bl, p_fl, p_fl_t, p_bl_t], closed=True, fc="#FAFAFA", ec="#D1D5DB", lw=0.7, zorder=2))
    ax.add_patch(Polygon([p_fl, p_fr, p_fr_t, p_fl_t], closed=True, fc="#F3F4F6", ec="#D1D5DB", lw=0.7, zorder=2))

    # Chassis-height obstacle voxels (gray)
    for (vx, vy) in [
        (ox+0.25, oy+0.12), (ox+0.38, oy+0.17), (ox+0.51, oy+0.21),
        (ox+0.64, oy+0.26), (ox+0.76, oy+0.22), (ox+0.88, oy+0.17),
        (ox+0.32, oy+0.21), (ox+0.46, oy+0.26), (ox+0.58, oy+0.30),
    ]:
        ax.add_patch(Rectangle((vx, vy), 0.105, 0.105, fc=GRAY, ec="#6B7280", lw=0.4, alpha=0.85, zorder=3))

    # Upper 3D target door voxels (muted academic blue)
    tgt_coords = [
        (ox+0.40, oy+0.60), (ox+0.52, oy+0.64), (ox+0.64, oy+0.68),
        (ox+0.40, oy+0.71), (ox+0.52, oy+0.75), (ox+0.64, oy+0.79),
        (ox+0.40, oy+0.82), (ox+0.52, oy+0.86), (ox+0.64, oy+0.90),
    ]
    for (vx, vy) in tgt_coords:
        ax.add_patch(Rectangle((vx, vy), 0.105, 0.105, fc=BLUE, ec=INK, lw=0.4, alpha=0.95, zorder=5))

    # Camera rays (muted ochre)
    for cam in [(ox + 1.24, oy + 0.46), (ox + 1.44, oy + 0.34)]:
        ax.add_patch(Circle(cam, 0.048, fc=OCHRE, ec=INK, lw=0.6, zorder=7))
        for (vx, vy) in [tgt_coords[0], tgt_coords[4], tgt_coords[8]]:
            ax.plot([cam[0], vx+0.05], [cam[1], vy+0.05], color=OCHRE, lw=0.7, ls=":", alpha=0.75, zorder=4)

    # Robot pillar
    rx, ry = ox + 1.15, oy - 0.02
    ax.plot([rx, rx], [ry, ry + 0.32], color=BLUE, lw=3.8, zorder=6)
    ax.add_patch(Circle((rx, ry + 0.32), 0.05, fc=BLUE, ec=INK, lw=0.6, zorder=7))

    ax.text(ox - 0.06, oy + hz*0.52, "Z", fontsize=7.5, color=MUTED, ha="right")
    ax.text(ox + sx*0.26, oy - sy*0.26, "X", fontsize=7.5, color=MUTED, ha="center")
    ax.text(ox + sx*0.88, oy - sy*0.18, "Y", fontsize=7.5, color=MUTED, ha="center")


# =============================================================================
# MACRO HEADERS: Input | Design | Output
# =============================================================================
ax.text(1.20, 5.46, "Input", ha="center", va="center", fontsize=13.0, fontweight="bold", color=INK)
ax.text(8.12, 5.46, "Design  (S1.5 Explicit 3D Grounding)", ha="center", va="center", fontsize=13.0, fontweight="bold", color=INK)
ax.text(14.82, 5.46, "Output", ha="center", va="center", fontsize=13.0, fontweight="bold", color=INK)

# =============================================================================
# LEFT MODULE: Input (1 borderless light gray zone, ZERO colored pills!)
# =============================================================================
zone(0.16, 0.22, 2.08, 4.96, ZONE_IN)

# Coarse Arrival icon
ax.add_patch(Circle((0.64, 4.38), 0.14, fc=LBLUE, ec=BLUE, lw=1.1, zorder=4))
ax.text(0.64, 4.38, "R", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK, zorder=5)
ax.add_patch(Rectangle((1.60, 4.26), 0.30, 0.30, fc=BLUE, ec="none", zorder=4))
ax.plot([0.82, 1.56], [4.40, 4.41], color=TERRA, lw=1.4, ls="--", zorder=4)
ax.text(1.20, 4.78, "S2 Coarse Arrival", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK)
ax.text(1.20, 4.04, "34–40 cm err", ha="center", va="center", fontsize=8.2, color=TERRA, fontweight="bold")

# RGB-D + VLM Box icon
ax.add_patch(Rectangle((0.56, 2.74), 1.28, 0.74, fc="#E5E7EB", ec="#9CA3AF", lw=0.9, zorder=3))
ax.add_patch(Rectangle((1.12, 2.86), 0.56, 0.48, fc="#C7D9E8", ec=BLUE, lw=1.3, ls="--", zorder=4))
ax.text(1.40, 3.10, "Box", ha="center", va="center", fontsize=7.5, fontweight="bold", color=BLUE, zorder=5)
ax.text(1.20, 2.46, "RGB-D + VLM Box", ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK)

# Plain clean text labels for Pose & Frozen S1 (NO heavy colored buttons!)
ax.plot([0.46, 1.94], [2.08, 2.08], color="#D1D5DB", lw=0.9)
ax.text(1.20, 1.72, "Base & Arm Pose", ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK)
ax.plot([0.46, 1.94], [1.34, 1.34], color="#D1D5DB", lw=0.9)
ax.text(1.20, 0.88, "Frozen S1 Policy\n(π0.5 / GAM / BC)", ha="center", va="center", fontsize=8.6, fontweight="bold", color=BLUE)

# =============================================================================
# DESIGN ① (TOP): How 3D Model Is Built (single borderless warm sand zone)
# =============================================================================
zone(2.52, 2.86, 11.06, 2.32, ZONE_1)
badge(2.86, 4.86, 1)
ax.text(3.14, 4.86, "How 3D Model Is Built: Online 2 cm Sparse 3D Space  (No 3DGS, Zero Training)",
        ha="left", va="center", fontsize=11.0, fontweight="bold", color=INK)

# 1a: Foreground Depth Filter
ax.add_patch(Rectangle((2.92, 3.54), 0.58, 0.76, fc="#D1D5DB", ec="none", zorder=3))
ax.text(3.21, 3.92, "Wall\n×", ha="center", va="center", fontsize=8.0, fontweight="bold", color=TERRA, zorder=4)
ax.add_patch(Rectangle((3.62, 3.54), 0.72, 0.76, fc=BLUE, ec="none", zorder=3))
ax.text(3.98, 3.92, "FG\nTarget", ha="center", va="center", fontsize=8.0, fontweight="bold", color=WHITE, zorder=4)
ax.text(3.64, 3.16, "Fg Depth Filter", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK)

arr((4.52, 3.92), (5.04, 3.92), c=INK, lw=1.8)

# 1b: 3D Isometric Voxel Space + clean minimal legend
draw_iso_3d_voxel_cube(ax, 5.32, 3.60, sx=1.68, sy=1.08)
for idx, (lbl, col) in enumerate([
    ("Target 3D Voxels", BLUE),
    ("Chassis Obs (≤0.7m)", GRAY),
    ("Multi-View Rays", OCHRE),
]):
    yy = 4.26 - idx * 0.29
    ax.add_patch(Rectangle((7.26, yy), 0.30, 0.14, fc=col, ec="none", zorder=4))
    ax.text(7.66, yy + 0.07, lbl, ha="left", va="center", fontsize=8.4, color=INK, zorder=4)
ax.text(7.28, 3.14, "Multi-View 3D Voxel Fusion (X, Y, Z)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK)

arr((9.78, 3.92), (10.30, 3.92), c=INK, lw=1.8)

# 1c: Online 3D Center & PCA Normal
ax.add_patch(Rectangle((10.64, 4.18), 2.46, 0.20, fc=BLUE, ec="none", zorder=3))
ax.add_patch(Circle((11.87, 4.28), 0.095, fc="#EAB308", ec=INK, lw=0.8, zorder=4))
arr((11.87, 4.16), (11.87, 3.52), c=SAGE, lw=2.5)
ax.text(11.52, 3.80, "3D Center", ha="right", va="center", fontsize=8.5, fontweight="bold", color=BLUE)
ax.text(12.16, 3.80, "PCA Surface\nNormal", ha="left", va="center", fontsize=8.5, fontweight="bold", color=SAGE)
ax.text(11.87, 3.16, "Online 3D Geometry", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK)

# =============================================================================
# DESIGN ② (BOTTOM-LEFT): How 3D Adjusts Position (single borderless pale sage zone)
# =============================================================================
zone(2.52, 0.22, 7.18, 2.40, ZONE_2)
badge(2.86, 2.30, 2)
ax.text(3.14, 2.30, "How 3D Adjusts Position: Prune → Score → p*  (GPU, 20.5 ms)",
        ha="left", va="center", fontsize=10.5, fontweight="bold", color=INK)

# Top-down candidate grid (restrained monochrome-blue + terracotta X + sage p*)
ax.add_patch(Rectangle((2.92, 1.84), 3.40, 0.13, fc="#CBD5E1", ec="none", zorder=3))
ax.add_patch(Rectangle((3.62, 1.08), 0.24, 0.76, fc=GRAY, ec="none", zorder=3))
ax.add_patch(Rectangle((4.86, 1.68), 0.84, 0.15, fc=BLUE, ec="none", zorder=4))
ax.add_patch(Circle((5.28, 1.755), 0.065, fc="#EAB308", ec=INK, lw=0.6, zorder=5))

# Monochromatic blue-to-sage shading for feasible poses (NO rainbow!)
shades = ["#D1E0EC", "#A7C4DC", "#7AA6C7", "#4D85AD", "#2F6F5E"]
for gx in [3.20, 3.74, 4.22, 4.72, 5.26, 5.80]:
    for gy in [0.76, 1.12, 1.44]:
        if (gx < 4.05 and gy > 0.98) or (gx > 4.65 and gy > 1.38):
            ax.text(gx, gy, "×", ha="center", va="center", fontsize=10.5, fontweight="bold", color=TERRA, zorder=5)
        else:
            d = np.hypot(gx - 5.26, gy - 1.12)
            idx = int(np.clip(4 - d * 2.2, 0, 4))
            ax.add_patch(Circle((gx, gy), 0.075, fc=shades[idx], ec=INK, lw=0.4, zorder=5))

ax.add_patch(Circle((3.20, 0.76), 0.14, fc=LBLUE, ec=BLUE, lw=1.1, zorder=7))
ax.text(3.20, 0.76, "R", ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK, zorder=8)
ax.add_patch(Circle((5.26, 1.12), 0.15, fc=SAGE, ec=INK, lw=1.0, zorder=7))
ax.text(5.26, 1.12, "p*", ha="center", va="center", fontsize=7.6, fontweight="bold", color=WHITE, zorder=8)
arr((5.26, 1.29), (5.26, 1.62), c=SAGE, lw=1.8)
arr((3.36, 0.70), (5.10, 1.06), c=INK, lw=1.8, rad=0.22)
ax.text(4.60, 0.44, "Prune (×) · Score · Detour → p*", ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK)

arr((6.48, 1.28), (6.94, 1.28), c=INK, lw=1.8)

# Clean plain-text 4-term scoring list (NO rainbow pills!)
ax.text(8.28, 1.88, "Zero-Render GPU Score", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK)
for i, txt in enumerate([
    "Unoccluded Visibility",
    "Chassis Margin",
    "Monotonic Reach",
    "PCA Normal Align",
]):
    yy = 1.52 - i * 0.30
    ax.add_patch(Circle((7.26, yy), 0.042, fc=BLUE, zorder=4))
    ax.text(7.38, yy, txt, ha="left", va="center", fontsize=8.6, color=INK, zorder=4)

# =============================================================================
# DESIGN ③ (BOTTOM-RIGHT): Verify & Trigger (single borderless soft ivory zone)
# =============================================================================
zone(9.94, 0.22, 3.64, 2.40, ZONE_3)
badge(10.26, 2.30, 3)
ax.text(10.54, 2.30, "Verify & Trigger", ha="left", va="center", fontsize=10.8, fontweight="bold", color=INK)

ax.add_patch(Circle((10.82, 1.30), 0.46, fc="#E4EDF5", ec=BLUE, lw=1.3, ls="--", zorder=3))
ax.add_patch(Circle((10.90, 1.34), 0.08, fc=SAGE, zorder=4))
arr((10.20, 1.04), (10.80, 1.32), c=INK, lw=1.6, rad=-0.2)
ax.text(10.82, 0.56, "S1 Execution Basin", ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK)

dx, dy = 12.60, 1.30
ax.add_patch(Polygon([(dx, dy+0.40), (dx+0.62, dy), (dx, dy-0.40), (dx-0.62, dy)],
                     closed=True, fc=WHITE, ec=INK, lw=1.3, zorder=4))
ax.text(dx, dy, "Ready?", ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK, zorder=5)
arr((11.34, 1.30), (11.94, 1.30), c=INK, lw=1.7)

# =============================================================================
# RIGHT MODULE: Output (1 borderless soft ice-blue zone, ZERO loud buttons!)
# =============================================================================
zone(13.84, 0.22, 1.98, 4.96, ZONE_OUT)

# 1. Next Scan
ax.text(14.83, 4.76, "Next Scan", ha="center", va="center", fontsize=9.4, fontweight="bold", color=INK)
ax.add_patch(Circle((14.46, 4.24), 0.14, fc=LBLUE, ec=BLUE, lw=1.1, zorder=4))
ax.text(14.46, 4.24, "R", ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK, zorder=5)
arr((14.64, 4.28), (15.36, 4.44), c=OCHRE, lw=1.9, rad=-0.2)
ax.text(14.83, 3.84, "20 Hz Base Shift", ha="center", va="center", fontsize=8.2, color=MUTED)

ax.plot([14.12, 15.54], [3.38, 3.38], color="#CBD5E1", lw=0.9)

# 2. S0 Real Base Drive (plain clean typography, subtle icon accent)
ax.text(14.83, 2.74, "S0: Real Base", ha="center", va="center", fontsize=9.4, fontweight="bold", color=SAGE)
ax.text(14.83, 2.34, "20 Hz Wheel Drive\n(Zero Teleport)", ha="center", va="center", fontsize=8.2, color=MUTED)

# S0 -> S1 arrow
arr((14.83, 1.96), (14.83, 1.54), c=INK, lw=1.9)

# 3. S1 Run Policy
ax.text(14.83, 1.24, "S1: Run Policy", ha="center", va="center", fontsize=9.4, fontweight="bold", color=BLUE)
ax.text(14.83, 0.84, "π0.5 / GAM / BC\n(Frozen)", ha="center", va="center", fontsize=8.2, color=MUTED)

# =============================================================================
# CLEAN INTER-MODULE CONNECTORS
# =============================================================================
arr((2.28, 3.92), (2.86, 3.92), c=INK, lw=1.9)
arr((6.10, 2.86), (6.10, 2.64), c=INK, lw=1.9)
arr((9.72, 1.30), (10.14, 1.30), c=INK, lw=1.9)

# Ready? -> Yes -> S0
ax.plot([13.23, 13.68, 13.68], [1.30, 1.30, 2.54], color=SAGE, lw=1.9, zorder=5)
arr((13.68, 2.54), (14.04, 2.54), c=SAGE, lw=1.9)
ax.text(13.46, 1.10, "✓", ha="center", va="center", fontsize=11.0, fontweight="bold", color=SAGE, zorder=7)

# Ready? -> No -> Next Scan -> feedback to ①
ax.plot([12.60, 12.60, 13.52, 13.52], [1.71, 1.94, 1.94, 4.24], color=OCHRE, lw=1.7, ls="--", zorder=5)
arr((13.52, 4.24), (14.22, 4.24), c=OCHRE, lw=1.7, ls="--")
ax.text(13.06, 2.08, "✗", ha="center", va="center", fontsize=11.0, fontweight="bold", color=OCHRE, zorder=7)
arr((14.22, 4.52), (13.16, 4.52), c=OCHRE, lw=1.7, ls="--")

out_png = "/data/yjliu/robot/NWMM/results/motivation/figures/system_overview_v3.png"
out_pdf = "/data/yjliu/robot/NWMM/results/motivation/figures/system_overview_v3.pdf"
plt.savefig(out_png, dpi=240, bbox_inches="tight", pad_inches=0.06)
plt.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
print("Saved restrained human-style:", out_png)
