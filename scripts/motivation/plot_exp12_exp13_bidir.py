import os, glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "/data/yjliu/robot/NWMM/results/motivation"
FIG = "/data/yjliu/robot/NWMM/docs/figures/active_sensing_ppt"

e12, e13, e11 = [], [], []
for f in sorted(glob.glob(f"{RES}/exp12_3d_to_s1_bc_xfmr_L*.json")):
    e12.extend(json.load(open(f))["trials"])
for f in sorted(glob.glob(f"{RES}/exp13_bidir_bc_xfmr_L*.json")):
    e13.extend(json.load(open(f))["trials"])
for f in sorted(glob.glob(f"{RES}/exp11_local_fallback_bc_xfmr_L*.json")):
    e11.extend(json.load(open(f))["trials"])

print(f"=== EXP 12: S1.5 3D-Map -> S1 Action Coupling (5 Unseen Kitchens, N={len(e12)}) ===")
sr_po = np.mean([r["sr_pose_only"] for r in e12]) * 100
sr_3d_res = np.mean([r["sr_3d_gmm"] for r in e12]) * 100
sr_3d_full = np.mean([r["sr_3d_full_s1"] for r in e12]) * 100
ms_c = np.mean([r["coupling_ms"] for r in e12])
print(f"  S1.5 Pose-Only (S1 Blind to 3D Map):         SR = {sr_po:5.1f}%")
print(f"  + 3D-Map Approach Residual & Obs Shield:     SR = {sr_3d_res:5.1f}%  (+{sr_3d_res - sr_po:.1f} pp, {ms_c:.2f} ms/step)")
print(f"  + 3D Stall Override:                         SR = {sr_3d_full:5.1f}%")
for L in [1, 4, 7, 8, 9]:
    sub = [r for r in e12 if r["layout_id"] == L]
    v_po = np.mean([r["sr_pose_only"] for r in sub]) * 100
    v_3d = np.mean([r["sr_3d_gmm"] for r in sub]) * 100
    print(f"    L{L} (n={len(sub)}): PoseOnly={v_po:5.1f}% -> +3D_Res={v_3d:5.1f}%")

print("\n=== EXP 13 vs EXP 11: S1.5 -> S2 3D Feedback Coupling (Local Qwen2.5-VL-3B) ===")
for reg in ["small", "medium", "large"]:
    s11 = [r for r in e11 if r["regime"] == reg]
    s13 = [r for r in e13 if r["regime"] == reg]
    c11 = np.mean([r["cerr_loc_cm"] for r in s11])
    p11 = np.mean([r["loc_err_cm"] for r in s11])
    c13 = np.mean([r["c_err_cm"] for r in s13])
    p13 = np.mean([r["final_err_cm"] for r in s13])
    print(f"  {reg:6s}: One-Way S2->S1.5 c_err={c11:5.1f}cm err={p11:5.1f}cm | Bidir S2<->S1.5 c_err={c13:5.1f}cm err={p13:5.1f}cm")

ov_c11 = np.mean([r["cerr_loc_cm"] for r in e11])
ov_c13 = np.mean([r["c_err_cm"] for r in e13])
ov_p11 = np.mean([r["loc_err_cm"] for r in e11])
ov_p13 = np.mean([r["final_err_cm"] for r in e13])
sm_c11 = np.mean([r["cerr_loc_cm"] for r in e11 if r["regime"] == "small"])
sm_c13 = np.mean([r["c_err_cm"] for r in e13 if r["regime"] == "small"])
sm_p11 = np.mean([r["loc_err_cm"] for r in e11 if r["regime"] == "small"])
sm_p13 = np.mean([r["final_err_cm"] for r in e13 if r["regime"] == "small"])
print(f"  Overall Local VLM 3D Centroid Err: One-Way={ov_c11:.1f}cm -> Bidir S2<->S1.5={ov_c13:.1f}cm")
print(f"  Overall Local VLM Base Pose Err:   One-Way={ov_p11:.1f}cm -> Bidir S2<->S1.5={ov_p13:.1f}cm")
print(f"  Small (Close-FOV) Centroid Err:    One-Way={sm_c11:.1f}cm -> Bidir S2<->S1.5={sm_c13:.1f}cm")
print(f"  Small (Close-FOV) Base Pose Err:   One-Way={sm_p11:.1f}cm -> Bidir S2<->S1.5={sm_p13:.1f}cm")

# Plot summary figure
plt.rcParams["font.family"] = "DejaVu Serif"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1), dpi=220)

cats = ["Pooled\n(5 Kitchens)", "Unseen L7\n(Preserved)", "Unseen L8\n(Previously 0%)"]
po_vals = [
    sr_po,
    np.mean([r["sr_pose_only"] for r in e12 if r["layout_id"] == 7]) * 100,
    np.mean([r["sr_pose_only"] for r in e12 if r["layout_id"] == 8]) * 100,
]
c3d_vals = [
    sr_3d_res,
    np.mean([r["sr_3d_gmm"] for r in e12 if r["layout_id"] == 7]) * 100,
    np.mean([r["sr_3d_gmm"] for r in e12 if r["layout_id"] == 8]) * 100,
]
x = np.arange(len(cats))
w = 0.34
b1 = ax1.bar(x - w / 2, po_vals, width=w, color="#94A3B8", edgecolor="#0F172A", lw=0.9, label="S1.5 Pose-Only (S1 Blind)")
b2 = ax1.bar(x + w / 2, c3d_vals, width=w, color="#0F766E", edgecolor="#0F172A", lw=0.9, label="S1.5 -> S1 3D Residual (0.4 ms)")
ax1.set_xticks(x)
ax1.set_xticklabels(cats, fontsize=9.8)
ax1.set_ylim(0, 132)
ax1.set_ylabel("Frozen S1 Success Rate (%)", fontsize=10.8, fontweight="bold")
ax1.set_title("(a) S1.5 3D Map -> S1 Action Coupling", fontsize=11.3, fontweight="bold", color="#1D4E89", pad=8)
ax1.grid(axis="y", ls="--", alpha=0.35)
ax1.legend(loc="upper left", fontsize=8.5, frameon=True)
for b in list(b1) + list(b2):
    v = b.get_height()
    ax1.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

cats2 = ["Close-FOV\nCentroid Err", "Close-FOV\nBase Pose Err", "Overall\nBase Pose Err"]
ow_vals = [sm_c11, sm_p11, ov_p11]
bi_vals = [sm_c13, sm_p13, ov_p13]
x2 = np.arange(len(cats2))
b3 = ax2.bar(x2 - w / 2, ow_vals, width=w, color="#DC2626", alpha=0.80, edgecolor="#0F172A", lw=0.9, label="One-Way S2 -> S1.5")
b4 = ax2.bar(x2 + w / 2, bi_vals, width=w, color="#1D4E89", edgecolor="#0F172A", lw=0.9, label="Bidirectional S2 <-> S1.5")
ax2.set_xticks(x2)
ax2.set_xticklabels(cats2, fontsize=9.8)
ax2.set_ylim(0, max(ow_vals) + 14)
ax2.set_ylabel("3D / Pose Error (cm, Lower = Better)", fontsize=10.8, fontweight="bold")
ax2.set_title("(b) S1.5 -> S2 3D Feedback (Local Qwen2.5-VL)", fontsize=11.3, fontweight="bold", color="#1D4E89", pad=8)
ax2.grid(axis="y", ls="--", alpha=0.35)
ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
for b in list(b3) + list(b4):
    v = b.get_height()
    ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

for ax in (ax1, ax2):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
plt.tight_layout(pad=1.2)
out_fig = f"{FIG}/fig_exp12_exp13_bidir_coupling.png"
plt.savefig(out_fig, dpi=220)
print("Saved figure:", out_fig)
