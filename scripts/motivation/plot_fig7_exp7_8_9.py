import os
import json
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_trials(pattern):
    trials = []
    for p in sorted(glob.glob(pattern)):
        d = json.load(open(p))
        trials.extend(d["trials"])
    return trials


def main():
    exp8b = load_trials("/data/yjliu/robot/NWMM/results/motivation/exp8b_p1_bc_xfmr_CloseSingleDoor_L*.json")
    exp9 = load_trials("/data/yjliu/robot/NWMM/results/motivation/exp9_zeropriv_bc_xfmr_L*.json")
    exp9b = load_trials("/data/yjliu/robot/NWMM/results/motivation/exp9b_stepback_bc_xfmr_L*.json")

    k8 = {(t["layout_id"], t["regime"], t["arrival_idx"]): t for t in exp8b}
    k9 = {(t["layout_id"], t["regime"], t["arrival_idx"]): t for t in exp9}
    k9b = {(t["layout_id"], t["regime"], t["arrival_idx"]): t for t in exp9b}
    common = sorted(set(k8) & set(k9) & set(k9b))

    print(f"Loaded: exp8b={len(exp8b)}, exp9={len(exp9)}, exp9b={len(exp9b)}, shared={len(common)}")

    def stats(name, trials, sr_key):
        n = len(trials)
        ok = sum(t[sr_key] for t in trials)
        fe = np.mean([t["final_err_cm"] for t in trials])
        femed = np.median([t["final_err_cm"] for t in trials])
        ce = np.mean([t["centroid_err_cm"] for t in trials]) if "centroid_err_cm" in trials[0] else 0.0
        sm = [t for t in trials if t["regime"] == "small"]
        ml = [t for t in trials if t["regime"] in ("medium", "large")]
        sm_fe = np.mean([t["final_err_cm"] for t in sm]) if sm else 0.0
        sm_ce = np.mean([t["centroid_err_cm"] for t in sm]) if (sm and "centroid_err_cm" in sm[0]) else 0.0
        ml_sr = 100.0 * sum(t[sr_key] for t in ml) / len(ml) if ml else 0.0
        print(f"{name:32s}: SR={ok:2d}/{n:2d} ({100*ok/n:5.1f}%) | final={fe:4.1f}cm (med {femed:4.1f}cm) | small_err={sm_fe:4.1f}cm | c_err={ce:4.1f}cm (small {sm_ce:4.1f}cm) | med+lg SR={ml_sr:5.1f}%")
        return {
            "n": n, "ok": ok, "sr": 100.0 * ok / n,
            "final_err_cm": float(fe), "median_final_err_cm": float(femed),
            "small_final_err_cm": float(sm_fe), "centroid_err_cm": float(ce),
            "small_centroid_err_cm": float(sm_ce), "med_large_sr": float(ml_sr),
        }

    s8 = stats("Exp 8b (Oracle-Seg + Real S0)", [k8[k] for k in common], "p1_s0_success")
    s9 = stats("Exp 9  (Zero-Priv VLM)", [k9[k] for k in common], "success")
    s9b = stats("Exp 9b (Zero-Priv + StepBack)", [k9b[k] for k in common], "success")
    s9b_all = stats("Exp 9b ALL (N=29)", exp9b, "success")

    summary = {
        "shared_n": len(common),
        "exp8b_sr": s8["sr"],
        "exp9_sr": s9["sr"],
        "exp9b_sr": s9b["sr"],
        "exp9b_all_sr": s9b_all["sr"],
        "exp9_final_err_cm": s9["final_err_cm"],
        "exp9b_final_err_cm": s9b["final_err_cm"],
        "exp9_small_err_cm": s9["small_final_err_cm"],
        "exp9b_small_err_cm": s9b["small_final_err_cm"],
        "exp9_c_err_cm": s9["centroid_err_cm"],
        "exp9b_c_err_cm": s9b["centroid_err_cm"],
        "exp9_small_c_err_cm": s9["small_centroid_err_cm"],
        "exp9b_small_c_err_cm": s9b["small_centroid_err_cm"],
        "med_large_sr": max(s9["med_large_sr"], s9b["med_large_sr"]),
        "med_err": s9b["median_final_err_cm"],
    }
    with open("/data/yjliu/robot/NWMM/results/motivation/exp9b_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Regenerate crisp, zero-overlap Figure 7
    plt.rcParams["font.family"] = "DejaVu Serif"
    plt.rcParams["axes.edgecolor"] = "#334155"
    plt.rcParams["axes.linewidth"] = 0.9

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.1), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: Real-Time GPU Speedup
    ax = axes[0]
    labels = ["CPU Loop\n(Exp 4)", "GPU Batched\n(Exp 7 P0)"]
    vals = [814.8, 20.5]
    bars = ax.bar(labels, vals, color=["#94A3B8", "#1D4E89"], width=0.50, edgecolor="#1E293B", lw=0.8)
    ax.set_ylabel("S1.5 Planning Latency (ms)", fontsize=10.5, fontweight="bold")
    ax.set_title("(a) GPU Vectorized 3D Scoring\n(39.7x Speedup -> 49 Hz)", fontsize=11, fontweight="bold", color="#1D4E89", pad=8)
    ax.set_ylim(0, 960)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 22, f"{v:.1f} ms", ha="center", va="bottom", fontsize=10.2, fontweight="bold")
    ax.annotate("39.7x faster\n(49 Hz real-time)", xy=(1.0, 95), xytext=(0.50, 540),
                arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.6),
                fontsize=9.3, fontweight="bold", color="#B91C1C", ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#DC2626", lw=0.9))

    # Panel B: LIBERO-90 Cross-Suite Tangential Detour
    ax = axes[1]
    metrics = ["Collision\nBlocked (↓)", "Strict\nSR (↑)", "Loose\nSR (↑)"]
    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax.bar(x - w/2, [80.0, 60.0, 92.0], w, label="Before Detour (Exp 7b)", color="#94A3B8", edgecolor="#1E293B", lw=0.8)
    b2 = ax.bar(x + w/2, [4.0, 64.0, 100.0], w, label="Tangential Detour (Exp 8a)", color="#0F766E", edgecolor="#1E293B", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9.8)
    ax.set_ylabel("Rate (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("(b) Cross-Suite LIBERO-90 (25 Unseen)\nTangential Detour Backtracking", fontsize=11, fontweight="bold", color="#1D4E89", pad=8)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.3, loc="upper left", frameon=True)
    for bg in [b1, b2]:
        for b in bg:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width()/2, h + 2, f"{h:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel C: Full Ablation Ladder (Zero-Teleport & Zero-Privilege)
    ax = axes[2]
    stages = ["S2 Direct\n(Exp 4)", "Oracle\nTeleport\n(Exp 7)", "Oracle\nReal S0\n(Exp 8b)", "Zero-Priv\nVLM+S0\n(Exp 9)", "VLM+S0\nMed+Lg\n(Exp 9)"]
    srs = [0.0, 20.7, s8["sr"], max(s9["sr"], s9b["sr"]), s9["med_large_sr"]]
    if s9b["sr"] > s9["sr"]:
        stages[3] = "Zero-Priv\nStepBack\n(Exp 9b)"
        stages[4] = "StepBack\nMed+Lg\n(Exp 9b)"
        srs[4] = s9b["med_large_sr"]
    cols = ["#CBD5E1", "#60A5FA", "#2563EB", "#1D4E89", "#D97706"]
    bars = ax.bar(stages, srs, color=cols, width=0.56, edgecolor="#1E293B", lw=0.8)
    ax.set_ylabel("CloseSingleDoor SR (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("(c) Zero-Teleport & Zero-Privilege\n(5 Unseen RoboCasa Kitchens, bc_xfmr)", fontsize=11, fontweight="bold", color="#1D4E89", pad=8)
    ax.set_ylim(0, max(srs) + 12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.tick_params(axis="x", labelsize=8.0)
    for b, v in zip(bars, srs):
        ax.text(b.get_x() + b.get_width()/2, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

    plt.tight_layout(w_pad=2.0)
    out_png = "/data/yjliu/robot/NWMM/results/motivation/figures/fig7_system_upgrades_exp7_8_9.png"
    out_pdf = "/data/yjliu/robot/NWMM/results/motivation/figures/fig7_system_upgrades_exp7_8_9.pdf"
    plt.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    print("Saved updated:", out_png)


if __name__ == "__main__":
    main()
