"""
Aggregate and plot Exp 5 End-to-End SOTA WAM (14 GB GAM) Validation Results
across 5 strictly unseen held-out LIBERO-Spatial tasks (task_ids = 1, 3, 5, 7, 9)
and 3 S2 coarse arrival error regimes (small / medium / large).
"""
import os
import json
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = "/data/yjliu/robot/NWMM/results/motivation"
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

TASK_IDS = [1, 3, 5, 7, 9]
REGIMES = ["small", "medium", "large"]
REGIME_LABELS = {
    "small": "Small S2 Error\n(r≤20 cm, ±20°)",
    "medium": "Medium S2 Error\n(r≤35 cm, ±45°)",
    "large": "Large S2 Error\n(r≤50 cm, ±90°)",
}


def summarize(eps):
    n = len(eps)
    return {
        "n": n,
        "direct_sr": float(np.mean([e["direct_success"] for e in eps])),
        "s15_sr": float(np.mean([e["s15_success"] for e in eps])),
        "direct_hits": int(sum(e["direct_success"] for e in eps)),
        "s15_hits": int(sum(e["s15_success"] for e in eps)),
        "init_xy_cm": float(np.mean([e["xy_err_init_cm"] for e in eps])),
        "init_yaw_deg": float(np.mean([e["yaw_err_init_deg"] for e in eps])),
        "final_xy_cm": float(np.mean([e["xy_err_final_cm"] for e in eps])),
        "final_yaw_deg": float(np.mean([e["yaw_err_final_deg"] for e in eps])),
        "strict_5cm_10deg_pct": float(
            np.mean([(e["xy_err_final_cm"] <= 5.0 and e["yaw_err_final_deg"] <= 10.0) for e in eps]) * 100.0
        ),
        "mean_refine_steps": float(np.mean([e["n_refine_steps"] for e in eps])),
        "median_refine_ms": float(np.median([e["refine_ms"] for e in eps])),
        "mean_direct_steps": float(np.mean([e["direct_steps"] for e in eps])),
        "mean_s15_steps": float(np.mean([e["s15_steps"] for e in eps])),
    }


def main():
    all_eps = []
    by_task = {}
    for tid in TASK_IDS:
        p = os.path.join(RESULTS_DIR, f"exp5_wam_gam_T{tid}.json")
        d = json.load(open(p))
        eps = d["episodes"]
        all_eps.extend(eps)
        by_task[str(tid)] = {"task_name": d["task_name"], **summarize(eps)}

    overall = summarize(all_eps)
    by_regime = {reg: summarize([e for e in all_eps if e["regime"] == reg]) for reg in REGIMES}

    summary = {"overall": overall, "by_regime": by_regime, "by_task": by_task}
    out_json = os.path.join(RESULTS_DIR, "exp5_wam_gam_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("=" * 90)
    print("EXP 5: SOTA WAM (14 GB GAM) END-TO-END VALIDATION ON 5 UNSEEN LIBERO-SPATIAL TASKS")
    print("=" * 90)
    for tid in TASK_IDS:
        s = by_task[str(tid)]
        print(
            f"  Task {tid}: Direct={s['direct_sr']*100:5.1f}% ({s['direct_hits']}/{s['n']}) -> "
            f"S1.5+WAM={s['s15_sr']*100:5.1f}% ({s['s15_hits']}/{s['n']}) | "
            f"Err: {s['init_xy_cm']:4.1f}cm/{s['init_yaw_deg']:4.1f}° -> {s['final_xy_cm']:4.1f}cm/{s['final_yaw_deg']:4.1f}° | "
            f"{s['task_name']}"
        )
    print("-" * 90)
    print(
        f"  OVERALL (N={overall['n']}, 90 rollouts): "
        f"Direct={overall['direct_sr']*100:5.1f}% ({overall['direct_hits']}/{overall['n']}) -> "
        f"S1.5+WAM={overall['s15_sr']*100:5.1f}% ({overall['s15_hits']}/{overall['n']}) "
        f"(+{(overall['s15_sr']-overall['direct_sr'])*100:.1f} pp)\n"
        f"  Pose Error: {overall['init_xy_cm']:.1f}cm/{overall['init_yaw_deg']:.1f}° -> "
        f"{overall['final_xy_cm']:.1f}cm/{overall['final_yaw_deg']:.1f}° | "
        f"<=5cm/10°: {overall['strict_5cm_10deg_pct']:.1f}% | "
        f"Avg steps: {overall['mean_refine_steps']:.2f} | Median latency: {overall['median_refine_ms']:.0f} ms"
    )
    print("\n  BY S2 ARRIVAL ERROR REGIME:")
    for reg in REGIMES:
        s = by_regime[reg]
        print(
            f"    {reg:6s} (init {s['init_xy_cm']:4.1f}cm/{s['init_yaw_deg']:4.1f}°, N={s['n']}): "
            f"Direct={s['direct_sr']*100:5.1f}% ({s['direct_hits']}/{s['n']}) -> "
            f"S1.5+WAM={s['s15_sr']*100:5.1f}% ({s['s15_hits']}/{s['n']}) | "
            f"Final={s['final_xy_cm']:.1f}cm/{s['final_yaw_deg']:.1f}°"
        )

    # --- Plot 3-panel publication figure ---
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=200)
    c_direct = "#9E9E9E"
    c_s15 = "#0072B2"
    c_acc = "#D55E00"

    # Panel A: End-to-End Manipulation SR by S2 Error Regime
    ax = axes[0]
    xr = np.arange(len(REGIMES) + 1)
    w = 0.34
    r_stats = [by_regime[r] for r in REGIMES] + [overall]
    r_labels = [REGIME_LABELS[r] for r in REGIMES] + ["Overall\n(45 Episodes)"]
    b1 = ax.bar(xr - w / 2, [s["direct_sr"] * 100 for s in r_stats], w, label="S2 Direct → 14GB GAM WAM", color=c_direct)
    b2 = ax.bar(xr + w / 2, [s["s15_sr"] * 100 for s in r_stats], w, label="S2 + S1.5 → 14GB GAM WAM", color=c_s15)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, color="#555555")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c_s15)
    ax.set_xticks(xr)
    ax.set_xticklabels(r_labels, fontsize=8.5)
    ax.set_ylabel("End-to-End Manipulation SR (%)")
    ax.set_title("(a) 14 GB SOTA WAM SR Under S2 Arrival Errors")
    ax.set_ylim(0, 118)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Per-Unseen-Task Breakdown
    ax = axes[1]
    xt = np.arange(len(TASK_IDS))
    t_stats = [by_task[str(t)] for t in TASK_IDS]
    b1 = ax.bar(xt - w / 2, [s["direct_sr"] * 100 for s in t_stats], w, label="S2 Direct", color=c_direct)
    b2 = ax.bar(xt + w / 2, [s["s15_sr"] * 100 for s in t_stats], w, label="S2 + S1.5 (Ours)", color=c_s15)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8, color="#555555")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c_s15)
    ax.set_xticks(xt)
    ax.set_xticklabels([f"Unseen\nTask {t}" for t in TASK_IDS], fontsize=8.5)
    ax.set_ylabel("End-to-End Manipulation SR (%)")
    ax.set_title("(b) Generalization Across 5 Unseen Held-Out Tasks")
    ax.set_ylim(0, 128)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: Pose Error Reduction (XY cm & Yaw deg)
    ax = axes[2]
    xc = np.arange(len(REGIMES))
    b1 = ax.bar(xc - w / 2, [by_regime[r]["init_xy_cm"] for r in REGIMES], w, label="S2 Arrival XY Error (cm)", color=c_direct)
    b2 = ax.bar(xc + w / 2, [by_regime[r]["final_xy_cm"] for r in REGIMES], w, label="After S1.5 XY Error (cm)", color=c_s15)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c_s15)
    ax.axhline(5.0, color=c_acc, linestyle=":", lw=1.8, label="5 cm Manipulation Basin")
    ax.set_xticks(xc)
    ax.set_xticklabels([REGIME_LABELS[r] for r in REGIMES], fontsize=8.5)
    ax.set_ylabel("Mean Base XY Error (cm)")
    ax.set_title("(c) S1.5 Closed-Loop Alignment (~200 ms, 2.4 Steps)")
    ax.set_ylim(0, 54)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout()
    png_path = os.path.join(FIG_DIR, "fig5_sota_wam_gam_e2e.png")
    pdf_path = os.path.join(FIG_DIR, "fig5_sota_wam_gam_e2e.pdf")
    plt.savefig(png_path, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    print(f"\nSaved {out_json}\nSaved {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
