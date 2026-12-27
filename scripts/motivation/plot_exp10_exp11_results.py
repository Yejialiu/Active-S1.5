"""
Aggregate Exp 10 (S2-S1.5-S1 Coupling Ablation & Latency/VRAM) and
Exp 11 (Pure Cloud Limitation vs. 100% Local Edge Stack & Offline Fallback),
print full pooled tables, and save publication-ready figures for PPT.
"""
import os
import glob
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = "/data/yjliu/robot/NWMM/results/motivation"
FIG_DIR = "/data/yjliu/robot/NWMM/docs/figures/active_sensing_ppt"
os.makedirs(FIG_DIR, exist_ok=True)


def load_trials(pattern):
    trials, meta = [], []
    for f in sorted(glob.glob(os.path.join(RES_DIR, pattern))):
        d = json.load(open(f))
        trials.extend(d["trials"])
        meta.append(d)
    return trials, meta


def main():
    e10, e10_meta = load_trials("exp10_coupling_bc_xfmr_L*.json")
    e11, e11_meta = load_trials("exp11_local_fallback_bc_xfmr_L*.json")

    print("=" * 72)
    print(f"EXP 10: S2-S1.5-S1 COUPLING ABLATION (5 Unseen Kitchens, N={len(e10)})")
    print("=" * 72)
    sr_dir = np.mean([r["sr_direct"] for r in e10]) * 100
    sr_geo = np.mean([r["sr_geom_only"] for r in e10]) * 100
    sr_cpl = np.mean([r["sr_coupled_s15"] for r in e10]) * 100
    err_init = np.mean([r["init_err_cm"] for r in e10])
    err_geo = np.mean([r["geom_err_cm"] for r in e10])
    err_cpl = np.mean([r["s15_err_cm"] for r in e10])
    ms_vox = np.mean([r["voxel_build_ms"] for r in e10])
    ms_plan = np.mean([r["plan_ms"] for r in e10])
    ms_replan = np.mean([r["replan_ms"] for r in e10])
    vram_mb = np.mean([d["peak_vram_mb"] for d in e10_meta])

    print(f"  (a) Uncoupled S2 -> S1 Direct:      SR = {sr_dir:5.1f}% | Base Err = {err_init:5.1f} cm")
    print(f"  (b) Decoupled 3D-Geom-Only:         SR = {sr_geo:5.1f}% | Base Err = {err_geo:5.1f} cm")
    print(f"  (c) Tightly Coupled S2-S1.5-S1:     SR = {sr_cpl:5.1f}% | Base Err = {err_cpl:5.1f} cm")
    print(f"  Lightweight Profiling: VoxelBuild={ms_vox:.1f}ms | GPU PoseOpt={ms_plan:.1f}ms | Replan={ms_replan:.1f}ms | Peak VRAM={vram_mb:.0f} MB")

    print("\n" + "=" * 72)
    print(f"EXP 11: CLOUD LIMITATION vs 100% LOCAL EDGE & OFFLINE FALLBACK (N={len(e11)})")
    print("=" * 72)
    sr_cd = np.mean([r["sr_cloud_direct"] for r in e11]) * 100
    sr_co = 0.0
    sr_fb = np.mean([r["sr_offline_fallback"] for r in e11]) * 100
    sr_loc = np.mean([r["sr_local_edge_full"] for r in e11]) * 100
    err_fb = np.mean([r["fb_err_cm"] for r in e11])
    err_loc = np.mean([r["loc_err_cm"] for r in e11])
    cf_fb = np.mean([r["fb_coll_free"] for r in e11]) * 100
    cf_loc = np.mean([r["loc_coll_free"] for r in e11]) * 100
    vlm1_ms = np.mean([r["vlm_ms_1view"] for r in e11])
    plan11_ms = np.mean([r["plan_ms_loc"] for r in e11])

    print(f"  (1) Pure Cloud S2 -> S1 (Ideal):    SR = {sr_cd:5.1f}% | Err = {np.mean([r['init_err_cm'] for r in e11]):5.1f} cm")
    print(f"  (2) Pure Cloud S2 (Offline):        SR = {sr_co:5.1f}% (Unavailable)")
    print(f"  (3) Offline S1.5 Fallback (1-Shot): SR = {sr_fb:5.1f}% | Err = {err_fb:5.1f} cm | Coll-Free = {cf_fb:5.1f}%")
    print(f"  (4) 100% Local Edge Stack (Full):   SR = {sr_loc:5.1f}% | Err = {err_loc:5.1f} cm | Coll-Free = {cf_loc:5.1f}%")
    print(f"  Local Latency: Qwen2.5-VL-3B (1-view)={vlm1_ms:.0f}ms | S1.5 GPU Opt={plan11_ms:.1f}ms")

    print("\n  Regime Breakdown (Exp 11):")
    reg_stats = {}
    for reg in ["small", "medium", "large"]:
        sub = [r for r in e11 if r["regime"] == reg]
        s_cd = np.mean([r["sr_cloud_direct"] for r in sub]) * 100
        s_fb = np.mean([r["sr_offline_fallback"] for r in sub]) * 100
        s_loc = np.mean([r["sr_local_edge_full"] for r in sub]) * 100
        e_fb = np.mean([r["fb_err_cm"] for r in sub])
        e_loc = np.mean([r["loc_err_cm"] for r in sub])
        reg_stats[reg] = (s_cd, s_fb, s_loc, e_fb, e_loc)
        print(f"    {reg:6s} (n={len(sub):2d}): CloudDirect={s_cd:4.1f}% | OfflineFB={s_fb:4.1f}% ({e_fb:4.1f}cm) | LocalEdge={s_loc:4.1f}% ({e_loc:4.1f}cm)")

    # Save JSON summary
    summary = {
        "exp10": {
            "n": len(e10), "sr_direct": sr_dir, "sr_geom_only": sr_geo, "sr_coupled_s15": sr_cpl,
            "err_init_cm": err_init, "err_geom_cm": err_geo, "err_coupled_cm": err_cpl,
            "voxel_build_ms": ms_vox, "plan_ms": ms_plan, "replan_ms": ms_replan, "peak_vram_mb": vram_mb,
        },
        "exp11": {
            "n": len(e11), "sr_cloud_direct": sr_cd, "sr_cloud_offline": sr_co,
            "sr_offline_fallback": sr_fb, "sr_local_edge_full": sr_loc,
            "err_fb_cm": err_fb, "err_loc_cm": err_loc,
            "coll_free_fb": cf_fb, "coll_free_loc": cf_loc,
            "vlm_ms_1view": vlm1_ms, "plan_ms": plan11_ms,
            "regimes": {k: {"cloud_direct": v[0], "offline_fb": v[1], "local_edge": v[2], "err_fb": v[3], "err_loc": v[4]} for k, v in reg_stats.items()},
        },
    }
    with open(os.path.join(RES_DIR, "exp10_exp11_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # -------------------------------------------------------------------------
    # Figure 1: Exp 10 Coupling Ablation (SR & Base Pose Error)
    # -------------------------------------------------------------------------
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1), dpi=220)
    labels = ["Uncoupled\nS2 → S1", "Decoupled\n3D Geom-Only", "Tightly Coupled\nS2–S1.5–S1"]
    colors = ["#94A3B8", "#D97706", "#0F766E"]

    bars1 = ax1.bar(labels, [sr_dir, sr_geo, sr_cpl], color=colors, width=0.52, edgecolor="#0F172A", lw=0.9)
    ax1.set_ylim(0, max(50, sr_cpl + 15))
    ax1.set_ylabel("Task Success Rate (%)", fontsize=11, fontweight="bold")
    ax1.set_title("(a) Coupling Ablation (5 Unseen Kitchens)", fontsize=11.5, fontweight="bold", color="#1D4E89", pad=8)
    ax1.grid(axis="y", ls="--", alpha=0.35)
    for b, v in zip(bars1, [sr_dir, sr_geo, sr_cpl]):
        ax1.text(b.get_x() + b.get_width()/2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=10.5, fontweight="bold")

    bars2 = ax2.bar(labels, [err_init, err_geo, err_cpl], color=colors, width=0.52, edgecolor="#0F172A", lw=0.9)
    ax2.axhline(15.0, color="#DC2626", ls="--", lw=1.6, label="S1 Execution Basin (15 cm)")
    ax2.set_ylim(0, max(45, max(err_init, err_geo) + 8))
    ax2.set_ylabel("Mean Base Position Error (cm)", fontsize=11, fontweight="bold")
    ax2.set_title(f"(b) Spatial Gap Closure (GPU Opt: {ms_plan:.1f} ms)", fontsize=11.5, fontweight="bold", color="#1D4E89", pad=8)
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=9.0, frameon=True)
    for b, v in zip(bars2, [err_init, err_geo, err_cpl]):
        ax2.text(b.get_x() + b.get_width()/2, v + 1.0, f"{v:.1f} cm", ha="center", va="bottom", fontsize=10.5, fontweight="bold")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=1.2)
    f1_path = os.path.join(FIG_DIR, "fig_exp10_coupling.png")
    plt.savefig(f1_path, dpi=220)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Exp 11 Pure Cloud Limitation vs Local Edge & Offline Fallback
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1), dpi=220)
    m_labels = ["Pure Cloud\n(Offline)", "Pure Cloud\n(Ideal Net)", "Offline S1.5\nFallback", "100% Local\nEdge Stack"]
    m_vals = [sr_co, sr_cd, sr_fb, sr_loc]
    m_cols = ["#DC2626", "#94A3B8", "#2563EB", "#0F766E"]

    b1 = ax1.bar(m_labels, m_vals, color=m_cols, width=0.55, edgecolor="#0F172A", lw=0.9)
    ax1.set_ylim(0, max(45, max(m_vals) + 12))
    ax1.set_ylabel("Task Success Rate (%)", fontsize=11, fontweight="bold")
    ax1.set_title("(a) Cloud Limitation vs. Local Edge Stack", fontsize=11.5, fontweight="bold", color="#1D4E89", pad=8)
    ax1.grid(axis="y", ls="--", alpha=0.35)
    for b, v in zip(b1, m_vals):
        ax1.text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=10.2, fontweight="bold")

    # Right panel: Regime breakdown (Medium & Large vs Small close-range FOV bleed)
    regs = ["Small\n(Close FOV)", "Medium\n(r≤35 cm)", "Large\n(r≤50 cm)"]
    x = np.arange(len(regs))
    w = 0.26
    cd_r = [reg_stats[k][0] for k in ["small", "medium", "large"]]
    fb_r = [reg_stats[k][1] for k in ["small", "medium", "large"]]
    loc_r = [reg_stats[k][2] for k in ["small", "medium", "large"]]

    ax2.bar(x - w, cd_r, width=w, color="#94A3B8", edgecolor="#0F172A", lw=0.8, label="Pure Cloud Direct")
    ax2.bar(x, fb_r, width=w, color="#2563EB", edgecolor="#0F172A", lw=0.8, label="Offline S1.5 Fallback")
    ax2.bar(x + w, loc_r, width=w, color="#0F766E", edgecolor="#0F172A", lw=0.8, label="100% Local Edge Full")
    ax2.set_xticks(x)
    ax2.set_xticklabels(regs, fontsize=9.8)
    ax2.set_ylim(0, max(65, max(fb_r + loc_r) + 15))
    ax2.set_ylabel("Task Success Rate (%)", fontsize=11, fontweight="bold")
    ax2.set_title("(b) Local Edge Performance by Arrival Regime", fontsize=11.5, fontweight="bold", color="#1D4E89", pad=8)
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.6, frameon=True)
    for xi, (v1, v2) in enumerate(zip(fb_r, loc_r)):
        if v1 > 0:
            ax2.text(xi, v1 + 1.5, f"{v1:.0f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#1D4E89")
        if v2 > 0:
            ax2.text(xi + w, v2 + 1.5, f"{v2:.0f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#0F766E")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=1.2)
    f2_path = os.path.join(FIG_DIR, "fig_exp11_local_edge_fallback.png")
    plt.savefig(f2_path, dpi=220)
    plt.close(fig)

    print(f"\nSaved figures:\n  {f1_path}\n  {f2_path}")


if __name__ == "__main__":
    main()
