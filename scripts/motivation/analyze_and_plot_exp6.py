"""
Aggregate and plot Exp 6 (Real Navigation Stopping Errors + SOTA VLA pi0.5 & SOTA WAM GAM
End-to-End Accuracy under SOTA Navigation Arrival Errors).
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


def main():
    # --- 1. Aggregate Exp 6A (Real RoboCasa Nav across 5 unseen kitchens) ---
    nav_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "exp6a_nav_L*.json")))
    objnav = {"d_stop_1.0m": [], "d_stop_0.8m": [], "d_stop_0.6m": []}
    bc_nav = []
    for f in nav_files:
        d = json.load(open(f))
        for k in objnav:
            objnav[k].extend(d["objectnav"].get(k, []))
        bc_nav.extend(d.get("bc_nav_from_far", []))

    exp6a_summary = {"objectnav": {}, "bc_nav_from_far": {}}
    print("=" * 92)
    print("EXP 6A: REAL NAVIGATION STOPPING ERRORS ON 5 UNSEEN ROBOCASA KITCHENS")
    print("=" * 92)
    for k, recs in objnav.items():
        s = {
            "n": len(recs),
            "mean_xy_err_cm": float(np.mean([r["xy_err_to_canonical_cm"] for r in recs])),
            "median_xy_err_cm": float(np.median([r["xy_err_to_canonical_cm"] for r in recs])),
            "mean_yaw_err_deg": float(np.mean([r["yaw_err_to_canonical_deg"] for r in recs])),
            "manip_sr": float(np.mean([r["manip_success"] for r in recs])),
            "manip_hits": int(sum(r["manip_success"] for r in recs)),
        }
        exp6a_summary["objectnav"][k] = s
        print(
            f"  ObjectNav {k} (N={s['n']:2d}): mean_xy={s['mean_xy_err_cm']:4.1f}cm "
            f"(med {s['median_xy_err_cm']:4.1f}cm), mean_yaw={s['mean_yaw_err_deg']:4.1f}°, "
            f"Direct Manip SR={s['manip_sr']*100:4.1f}% ({s['manip_hits']}/{s['n']})"
        )

    bcs = {
        "n": len(bc_nav),
        "mean_start_cm": float(np.mean([r["start_dist_cm"] for r in bc_nav])),
        "mean_closest_cm": float(np.mean([r["min_xy_err_cm"] for r in bc_nav])),
        "mean_end_cm": float(np.mean([r["end_xy_err_cm"] for r in bc_nav])),
        "mean_end_yaw_deg": float(np.mean([r["end_yaw_err_deg"] for r in bc_nav])),
        "sr": float(np.mean([r["success"] for r in bc_nav])),
        "hits": int(sum(r["success"] for r in bc_nav)),
    }
    exp6a_summary["bc_nav_from_far"] = bcs
    print(
        f"  BC-Nav 1500-demo from far (N={bcs['n']:2d}): start={bcs['mean_start_cm']:.0f}cm -> "
        f"closest={bcs['mean_closest_cm']:.1f}cm, end={bcs['mean_end_cm']:.1f}cm/{bcs['mean_end_yaw_deg']:.1f}°, "
        f"E2E SR={bcs['sr']*100:4.1f}% ({bcs['hits']}/{bcs['n']})"
    )

    # --- 2. Load Exp 6B (3B VLA pi0.5) & Exp 5 (14 GB WAM GAM) on exact same 45 episodes ---
    vla = json.load(open(os.path.join(RESULTS_DIR, "exp6b_sota_vla_pi05_e2e.json")))
    wam = json.load(open(os.path.join(RESULTS_DIR, "exp5_wam_gam_summary.json")))

    print("\n" + "=" * 92)
    print("EXP 6B + EXP 5: SOTA VLA (3B pi0.5) vs SOTA WAM (14 GB GAM) ON SAME 45 UNSEEN EPISODES")
    print("=" * 92)
    for reg in ["small", "medium", "large"]:
        vr = vla["by_regime"][reg]
        wr = wam["by_regime"][reg]
        print(
            f"  [{reg:6s} init {wr['init_xy_cm']:4.1f}cm/{wr['init_yaw_deg']:4.1f}°] "
            f"3B VLA pi0.5: Direct={vr['direct_sr']*100:5.1f}% -> S1.5={vr['s15_sr']*100:5.1f}% | "
            f"14GB WAM GAM: Direct={wr['direct_sr']*100:5.1f}% -> S1.5={wr['s15_sr']*100:5.1f}%"
        )
    print(
        f"  [OVERALL N=45 (180 rollouts)] "
        f"3B VLA pi0.5: Direct={vla['direct_sr']*100:5.1f}% ({vla['direct_hits']}/45) -> S1.5={vla['s15_sr']*100:5.1f}% ({vla['s15_hits']}/45) | "
        f"14GB WAM GAM: Direct={wam['overall']['direct_sr']*100:5.1f}% ({wam['overall']['direct_hits']}/45) -> S1.5={wam['overall']['s15_sr']*100:5.1f}% ({wam['overall']['s15_hits']}/45)"
    )

    out_json = os.path.join(RESULTS_DIR, "exp6_unified_summary.json")
    with open(out_json, "w") as f:
        json.dump({"exp6a_real_nav": exp6a_summary, "exp6b_vla_pi05": vla["by_regime"], "exp6b_vla_overall": {"direct_sr": vla["direct_sr"], "s15_sr": vla["s15_sr"]}, "exp5_wam_gam": wam["by_regime"], "exp5_wam_overall": wam["overall"]}, f, indent=2)

    # --- 3. Plot 3-panel publication figure ---
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.5), dpi=200)

    # Panel A: Real Navigation Stopping Error vs Manipulation Basin
    ax = axes[0]
    nav_labels = ["ObjectNav\n(d≤0.6 m)", "ObjectNav\n(d≤0.8 m)", "ObjectNav\n(d≤1.0 m)", "BC-Nav 1500\n(Closest)"]
    nav_errs = [
        exp6a_summary["objectnav"]["d_stop_0.6m"]["mean_xy_err_cm"],
        exp6a_summary["objectnav"]["d_stop_0.8m"]["mean_xy_err_cm"],
        exp6a_summary["objectnav"]["d_stop_1.0m"]["mean_xy_err_cm"],
        bcs["mean_closest_cm"],
    ]
    nav_colors = ["#E69F00", "#D55E00", "#CC79A7", "#7F7F7F"]
    bars = ax.bar(np.arange(len(nav_labels)), nav_errs, 0.55, color=nav_colors)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 2.0, f"{h:.1f} cm", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.axhline(5.0, color="#0072B2", linestyle="--", lw=1.8, label="Manipulation Basin (~5 cm)")
    ax.axhspan(0, 10.0, color="#0072B2", alpha=0.10)
    ax.set_xticks(np.arange(len(nav_labels)))
    ax.set_xticklabels(nav_labels, fontsize=8.5)
    ax.set_ylabel("Measured Base XY Error to Basin (cm)")
    ax.set_title("(a) Real Nav Arrival Errors (5 Unseen Kitchens)")
    ax.set_ylim(0, max(nav_errs) + 22)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: 3B SOTA VLA (OpenPI pi0.5) Direct vs +S1.5
    ax = axes[1]
    regs = ["small", "medium", "large"]
    rlabels = ["Small Nav Err\n(17 cm, 10°)", "Medium Nav Err\n(30 cm, 27°)", "Large Nav Err\n(42 cm, 40°)", "Overall\n(45 Eps)"]
    x = np.arange(4)
    w = 0.34
    vla_dir = [vla["by_regime"][r]["direct_sr"] * 100 for r in regs] + [vla["direct_sr"] * 100]
    vla_s15 = [vla["by_regime"][r]["s15_sr"] * 100 for r in regs] + [vla["s15_sr"] * 100]
    b1 = ax.bar(x - w / 2, vla_dir, w, label="Nav Direct → 3B VLA (π0.5)", color="#9E9E9E")
    b2 = ax.bar(x + w / 2, vla_s15, w, label="Nav + S1.5 → 3B VLA (π0.5)", color="#009E73")
    for b in b1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, color="#555555")
    for b in b2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#009E73")
    ax.set_xticks(x)
    ax.set_xticklabels(rlabels, fontsize=8.2)
    ax.set_ylabel("End-to-End Manipulation SR (%)")
    ax.set_title("(b) 3B SOTA VLA (OpenPI π0.5) Under Nav Errors")
    ax.set_ylim(0, 122)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: 14 GB SOTA WAM (GAM) Direct vs +S1.5
    ax = axes[2]
    wam_dir = [wam["by_regime"][r]["direct_sr"] * 100 for r in regs] + [wam["overall"]["direct_sr"] * 100]
    wam_s15 = [wam["by_regime"][r]["s15_sr"] * 100 for r in regs] + [wam["overall"]["s15_sr"] * 100]
    b1 = ax.bar(x - w / 2, wam_dir, w, label="Nav Direct → 14GB WAM (GAM)", color="#9E9E9E")
    b2 = ax.bar(x + w / 2, wam_s15, w, label="Nav + S1.5 → 14GB WAM (GAM)", color="#0072B2")
    for b in b1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, color="#555555")
    for b in b2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0072B2")
    ax.set_xticks(x)
    ax.set_xticklabels(rlabels, fontsize=8.2)
    ax.set_ylabel("End-to-End Manipulation SR (%)")
    ax.set_title("(c) 14 GB SOTA WAM (GAM) Under Nav Errors")
    ax.set_ylim(0, 122)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout()
    png = os.path.join(FIG_DIR, "fig6_sota_nav_plus_sota_vla_wam.png")
    pdf = os.path.join(FIG_DIR, "fig6_sota_nav_plus_sota_vla_wam.pdf")
    plt.savefig(png, bbox_inches="tight")
    plt.savefig(pdf, bbox_inches="tight")
    print(f"\nSaved {out_json}\nSaved {png} and {pdf}")


if __name__ == "__main__":
    main()
