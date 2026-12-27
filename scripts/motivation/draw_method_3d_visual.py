import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon

plt.rcParams["font.family"] = "DejaVu Sans"

fig, ax = plt.subplots(figsize=(14.0, 5.2), dpi=240)
ax.set_xlim(0, 14.0)
ax.set_ylim(0, 5.2)
ax.axis("off")
fig.patch.set_facecolor("white")

# Restrained human-crafted academic palette (NO borders, NO rainbow pills!)
INK   = "#1F2937"
MUTED = "#4B5563"
BLUE  = "#2B5B84"
GRAY  = "#9CA3AF"
LIGHT = "#E5E7EB"
SAGE  = "#2F6F5E"
TERRA = "#B45339"
WHITE = "#FFFFFF"

ZONE_TOP = "#FBF4EC"   # muted warm sand (borderless)
ZONE_BOT = "#EFF5F2"   # muted pale sage (borderless)


def zone(x, y, w, h, fc, r=0.22):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                                facecolor=fc, edgecolor="none", linewidth=0, zorder=1))


def arr(p1, p2, c=INK, lw=1.8, rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, connectionstyle=f"arc3,rad={rad}",
                                 arrowstyle="-|>,head_length=6.5,head_width=4.0",
                                 color=c, lw=lw, zorder=6))


# =============================================================================
# TOP MODULE: How 3D Model Is Built (single borderless muted sand background)
# =============================================================================
zone(0.18, 2.74, 13.64, 2.28, ZONE_TOP)
ax.text(0.50, 4.72, "1.  Online Explicit 3D Construction  (No 3DGS, Zero Training)",
        ha="left", va="center", fontsize=12.0, fontweight="bold", color=INK, zorder=4)

# Visual 1a: VLM Box + Foreground Depth (floating directly on sand background)
ax.add_patch(Rectangle((0.68, 3.44), 1.48, 0.86, fc="#E5E7EB", ec="#9CA3AF", lw=0.9, zorder=3))
ax.add_patch(Rectangle((1.24, 3.58), 0.72, 0.56, fc="#C7D9E8", ec=BLUE, lw=1.3, ls="--", zorder=4))
ax.text(1.60, 3.86, "2D Box", ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLUE, zorder=5)

ax.add_patch(Rectangle((2.46, 3.44), 0.68, 0.86, fc=BLUE, ec="none", zorder=3))
ax.text(2.80, 3.87, "FG", ha="center", va="center", fontsize=8.8, fontweight="bold", color=WHITE, zorder=4)
ax.add_patch(Rectangle((3.24, 3.44), 0.68, 0.86, fc="#D1D5DB", ec="none", zorder=3))
ax.text(3.58, 3.87, "Wall ×", ha="center", va="center", fontsize=8.0, color=TERRA, fontweight="bold", zorder=4)
ax.text(2.30, 3.06, "Foreground Depth Filter", ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK, zorder=4)

arr((4.25, 3.87), (4.88, 3.87), c=INK, lw=1.9)

# Visual 1b: 2 cm Sparse Voxel Grid (floating directly on sand background)
gx0, gy0, cs = 5.18, 3.44, 0.28
cols = [
    [GRAY,  GRAY,  "#7CA3C4", "#E5E7EB"],
    [GRAY,  BLUE,  BLUE,      "#F3D7B6"],
    [WHITE, "#F3D7B6", "#F3D7B6", "#F3D7B6"],
]
for rr in range(3):
    for cc in range(4):
        fc = cols[rr][cc]
        ec = "#C88A4B" if fc == "#F3D7B6" else "#CBD5E1"
        ax.add_patch(Rectangle((gx0 + cc*cs, gy0 + rr*cs), cs-0.02, cs-0.02, fc=fc, ec=ec, lw=0.8, zorder=3))

for idx, (lbl, col) in enumerate([("Target Voxels", BLUE), ("Chassis Obstacles (≤0.7m)", GRAY), ("Occluded Gaps", "#C88A4B")]):
    yy = 4.10 - idx * 0.28
    ax.add_patch(Rectangle((6.54, yy), 0.30, 0.14, fc=col, ec="none", zorder=3))
    ax.text(6.94, yy + 0.07, lbl, ha="left", va="center", fontsize=8.8, color=INK, zorder=4)
ax.text(7.00, 3.06, "Multi-View 2 cm Sparse Voxels", ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK, zorder=4)

arr((9.28, 3.87), (9.90, 3.87), c=INK, lw=1.9)

# Visual 1c: Online 3D Center & 2D PCA Surface Normal (floating directly)
ax.add_patch(Rectangle((10.50, 4.14), 2.55, 0.20, fc=BLUE, ec="none", zorder=3))
ax.add_patch(Circle((11.775, 4.24), 0.09, fc="#EAB308", ec=INK, lw=0.8, zorder=4))
arr((11.775, 4.12), (11.775, 3.46), c=SAGE, lw=2.5)
ax.text(11.35, 3.76, "3D Center", ha="right", va="center", fontsize=9.0, fontweight="bold", color=BLUE, zorder=4)
ax.text(12.15, 3.76, "PCA Surface\nNormal", ha="left", va="center", fontsize=9.0, fontweight="bold", color=SAGE, zorder=4)
ax.text(11.78, 3.06, "Online Center & Normal", ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK, zorder=4)

# =============================================================================
# BOTTOM MODULE: How 3D Adjusts Position (single borderless muted sage background)
# =============================================================================
zone(0.18, 0.18, 13.64, 2.28, ZONE_BOT)
ax.text(0.50, 2.16, "2.  3D-Guided Base Pose Adjustment  (GPU Zero-Render, 20.5 ms)",
        ha="left", va="center", fontsize=12.0, fontweight="bold", color=INK, zorder=4)

# Visual 2a: Candidate Grid + Collision Pruning (floating directly)
ax.add_patch(Rectangle((0.68, 1.66), 3.10, 0.13, fc="#CBD5E1", ec="none", zorder=3))
ax.add_patch(Rectangle((1.48, 1.04), 0.26, 0.62, fc=GRAY, ec="none", zorder=3))
ax.add_patch(Rectangle((2.55, 1.56), 0.78, 0.14, fc=BLUE, ec="none", zorder=4))
for cx in [0.95, 1.38, 1.98, 2.48, 2.96, 3.44]:
    for cy in [0.86, 1.24]:
        if 1.28 < cx < 1.88 and cy > 1.0:
            ax.text(cx, cy, "×", ha="center", va="center", fontsize=11.5, fontweight="bold", color=TERRA, zorder=4)
        else:
            ax.add_patch(Circle((cx, cy), 0.068, fc="#93B5D1", ec=BLUE, lw=0.7, zorder=4))
ax.text(2.24, 0.48, "Sample Poses & Prune Collisions", ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK, zorder=4)

arr((4.25, 1.26), (4.88, 1.26), c=INK, lw=1.9)

# Visual 2b: Clean plain-text 4-term scoring list (NO rainbow pills!)
ax.text(6.95, 1.72, "Zero-Render GPU Scoring", ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK, zorder=4)
terms = [
    ("1. Unoccluded Visibility", 5.05, 1.38),
    ("2. Chassis Margin",        7.52, 1.38),
    ("3. Monotonic Reach",       5.05, 1.02),
    ("4. PCA Normal Align",      7.52, 1.02),
]
for txt, xx, yy in terms:
    ax.add_patch(Circle((xx - 0.12, yy), 0.045, fc=BLUE, zorder=4))
    ax.text(xx, yy, txt, ha="left", va="center", fontsize=9.2, color=INK, zorder=4)
ax.text(6.95, 0.48, "Batched 3D Projection (49 Hz)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK, zorder=4)

arr((9.28, 1.26), (9.90, 1.26), c=INK, lw=1.9)

# Visual 2c: Real S0 Drive -> Frozen S1 (clean, restrained)
ax.add_patch(Circle((10.35, 1.26), 0.18, fc="#93B5D1", ec=BLUE, lw=1.2, zorder=4))
ax.text(10.35, 1.26, "R", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK, zorder=5)
arr((10.58, 1.26), (11.58, 1.26), c=SAGE, lw=2.2)
ax.text(11.08, 1.50, "20 Hz S0", ha="center", va="center", fontsize=8.8, fontweight="bold", color=SAGE, zorder=4)
ax.add_patch(Circle((11.80, 1.26), 0.18, fc=SAGE, ec=INK, lw=1.1, zorder=4))
ax.text(11.80, 1.26, "p*", ha="center", va="center", fontsize=8.8, fontweight="bold", color=WHITE, zorder=5)
arr((12.04, 1.26), (12.44, 1.26), c=INK, lw=2.0)
ax.add_patch(FancyBboxPatch((12.48, 1.00), 1.04, 0.52, boxstyle="round,pad=0.0,rounding_size=0.08",
                            fc=BLUE, ec="none", zorder=4))
ax.text(13.00, 1.26, "Run S1", ha="center", va="center", fontsize=9.2, fontweight="bold", color=WHITE, zorder=5)
ax.text(11.88, 0.48, "Real Base Drive → Frozen Policy", ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK, zorder=4)

out_png = "/data/yjliu/robot/NWMM/results/motivation/figures/method_3d_visual.png"
out_pdf = "/data/yjliu/robot/NWMM/results/motivation/figures/method_3d_visual.pdf"
plt.savefig(out_png, dpi=240, bbox_inches="tight", pad_inches=0.06)
plt.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
print("Saved clean human-style:", out_png)
