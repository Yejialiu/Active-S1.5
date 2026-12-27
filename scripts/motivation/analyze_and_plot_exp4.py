"""
Aggregate and plot Exp 4 End-to-End Online 3D + S2/S1.5/S1 Validation Results
across 5 unseen RoboCasa kitchens (Layouts 1, 4, 7, 8, 9), 3 S2 arrival error regimes,
and 3 (task, S1 policy) configurations.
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

CONFIGS = [
    ("bc_xfmr", "CloseSingleDoor", "CloseSingleDoor\n(S1: BC-Xfmr)"),
    ("bc_xfmr_nav", "CloseSingleDoor", "CloseSingleDoor\n(S1: BC-Nav 1500)"),
    ("bc_xfmr", "TurnOnMicrowave", "TurnOnMicrowave\n(S1: BC-Xfmr)"),
]
REGIMES = ["small", "medium", "large"]
REGIME_LABELS = {
    "small": "Small S2 Error\n(~21 cm, 15°)",
    "medium": "Medium S2 Error\n(~39 cm, 25°)",
    "large": "Large S2 Error\n(~56 cm, 30°)",
}


def load_group(policy, task):
    pattern = os.path.join(RESULTS_DIR, f"exp4_{policy}_{task}_L*.json")
    files = sorted(glob.glob(pattern))
    trials = []
    for f in files:
        with open(f) as fp:
            trials.extend(json.load(fp)["trials"])
    return trials


def summarize(trials):
    if not trials:
        return {}
    n = len(trials)
    return {
        "n": n,
        "direct_sr": float(np.mean([r["direct_success"] for r in trials])),
        "bestview_sr": float(np.mean([r["bestview_success"] for r in trials])),
        "sv3d_sr": float(np.mean([r["s15_singleview_success"] for r in trials])),
        "s15_sr": float(np.mean([r["s15_full_success"] for r in trials])),
        "direct_hits": int(sum(r["direct_success"] for r in trials)),
        "bestview_hits": int(sum(r["bestview_success"] for r in trials)),
        "sv3d_hits": int(sum(r["s15_singleview_success"] for r in trials)),
        "s15_hits": int(sum(r["s15_full_success"] for r in trials)),
        "init_err_cm": float(np.mean([r["init_err_m"] * 100.0 for r in trials])),
        "bv_err_cm": float(np.mean([r["bv_final_err_m"] * 100.0 for r in trials])),
        "sv3d_err_cm": float(np.mean([r["sv_final_err_m"] * 100.0 for r in trials])),
        "s15_err_cm": float(np.mean([r["full_final_err_m"] * 100.0 for r in trials])),
        "vox_gain_pct": float(
            np.mean(
                [
                    (r["as_target_voxels"] - r["sv_target_voxels"])
                    / max(1, r["sv_target_voxels"])
                    * 100.0
                    for r in trials
                ]
            )
        ),
        "obs_vox_gain_pct": float(
            np.mean(
                [
                    (r["as_obstacle_voxels"] - r["sv_obstacle_voxels"])
                    / max(1, r["sv_obstacle_voxels"])
                    * 100.0
                    for r in trials
                ]
            )
        ),
        "plan_ms": float(np.mean([r["plan_ms_full"] for r in trials])),
        "mv_frac_pct": float(np.mean([r["as_multiview_frac"] * 100.0 for r in trials])),
        "scan_travel_m": float(np.mean([r["scan_travel_m"] for r in trials])),
    }


def main():
    all_trials = []
    summary = {"by_config": {}, "by_regime": {}, "overall": {}}

    print("=" * 92)
    print("EXP 4 END-TO-END ONLINE 3D + S2/S1.5/S1 VALIDATION (5 UNSEEN ROBOCASA KITCHENS)")
    print("=" * 92)

    for policy, task, label in CONFIGS:
        trials = load_group(policy, task)
        all_trials.extend(trials)
        s = summarize(trials)
        key = f"{policy}_{task}"
        summary["by_config"][key] = s
        print(
            f"\n[{task} | {policy}] N={s['n']} episodes ({s['n']*4} rollouts):\n"
            f"  SR (%):  S2_Direct={s['direct_sr']*100:5.1f}% ({s['direct_hits']}/{s['n']}) | "
            f"BestView={s['bestview_sr']*100:5.1f}% ({s['bestview_hits']}/{s['n']}) | "
            f"S1.5-SingleView={s['sv3d_sr']*100:5.1f}% ({s['sv3d_hits']}/{s['n']}) | "
            f"S1.5-Full={s['s15_sr']*100:5.1f}% ({s['s15_hits']}/{s['n']})\n"
            f"  Err(cm): Init={s['init_err_cm']:4.1f} -> BV={s['bv_err_cm']:4.1f} | "
            f"SV3D={s['sv3d_err_cm']:4.1f} | S1.5-Full={s['s15_err_cm']:4.1f}\n"
            f"  3D Map:  Target Vox +{s['vox_gain_pct']:.1f}%, Obs Vox +{s['obs_vox_gain_pct']:.1f}%, "
            f"Multi-View={s['mv_frac_pct']:.1f}%, Zero-Render Plan={s['plan_ms']:.0f} ms"
        )

    summary["overall"] = summarize(all_trials)
    for reg in REGIMES:
        sub = [r for r in all_trials if r["regime"] == reg]
        summary["by_regime"][reg] = summarize(sub)

    ov = summary["overall"]
    print("\n" + "-" * 92)
    print(
        f"[OVERALL POOLED] N={ov['n']} episodes ({ov['n']*4} real MuJoCo rollouts):\n"
        f"  SR (%):  S2_Direct={ov['direct_sr']*100:5.1f}% ({ov['direct_hits']}/{ov['n']}) | "
        f"BestView={ov['bestview_sr']*100:5.1f}% ({ov['bestview_hits']}/{ov['n']}) | "
        f"S1.5-SingleView={ov['sv3d_sr']*100:5.1f}% ({ov['sv3d_hits']}/{ov['n']}) | "
        f"S1.5-Full={ov['s15_sr']*100:5.1f}% ({ov['s15_hits']}/{ov['n']})\n"
        f"  Err(cm): Init={ov['init_err_cm']:4.1f} -> BV={ov['bv_err_cm']:4.1f} | "
        f"SV3D={ov['sv3d_err_cm']:4.1f} | S1.5-Full={ov['s15_err_cm']:4.1f}\n"
        f"  3D Map:  Target Vox +{ov['vox_gain_pct']:.1f}%, Obs Vox +{ov['obs_vox_gain_pct']:.1f}%, "
        f"Zero-Render Plan={ov['plan_ms']:.0f} ms"
    )
    print("\n[BY S2 ARRIVAL ERROR REGIME]")
    for reg in REGIMES:
        sr = summary["by_regime"][reg]
        print(
            f"  {reg:6s} (init {sr['init_err_cm']:4.1f} cm, N={sr['n']}): "
            f"Direct={sr['direct_sr']*100:4.1f}% | BV={sr['bestview_sr']*100:4.1f}% | "
            f"SV3D={sr['sv3d_sr']*100:4.1f}% | S1.5-Full={sr['s15_sr']*100:4.1f}% | "
            f"FinalErr: BV={sr['bv_err_cm']:4.1f}cm, S1.5={sr['s15_err_cm']:4.1f}cm"
        )

    out_json = os.path.join(RESULTS_DIR, "exp4_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_json}")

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

    colors = {
        "direct": "#9E9E9E",
        "bv": "#E69F00",
        "sv3d": "#56B4E9",
        "s15": "#0072B2",
    }

    # Panel A: End-to-End SR by Task / S1 Policy
    ax = axes[0]
    x = np.arange(len(CONFIGS) + 1)
    w = 0.19
    keys = [f"{p}_{t}" for p, t, _ in CONFIGS]
    xlabels = [lbl for _, _, lbl in CONFIGS] + ["Pooled\n(All Tasks)"]
    stats_list = [summary["by_config"][k] for k in keys] + [summary["overall"]]

    vals_direct = [s["direct_sr"] * 100 for s in stats_list]
    vals_bv = [s["bestview_sr"] * 100 for s in stats_list]
    vals_sv3d = [s["sv3d_sr"] * 100 for s in stats_list]
    vals_s15 = [s["s15_sr"] * 100 for s in stats_list]

    b1 = ax.bar(x - 1.5 * w, vals_direct, w, label="S2 Direct (No Align)", color=colors["direct"])
    b2 = ax.bar(x - 0.5 * w, vals_bv, w, label="S2 + Best-View 3D", color=colors["bv"])
    b3 = ax.bar(x + 0.5 * w, vals_sv3d, w, label="S2 + S1.5 (Single-View)", color=colors["sv3d"])
    b4 = ax.bar(x + 1.5 * w, vals_s15, w, label="S2 + S1.5 (Active Scan)", color=colors["s15"])

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            if h >= 1.0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel("End-to-End Task Success Rate (%)")
    ax.set_title("(a) End-to-End SR Across Tasks & S1 Policies")
    ax.set_ylim(0, max(vals_s15 + vals_sv3d) + 12)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: End-to-End SR vs. S2 Coarse Arrival Error Regime
    ax = axes[1]
    xr = np.arange(len(REGIMES))
    r_stats = [summary["by_regime"][r] for r in REGIMES]
    ax.plot(xr, [s["direct_sr"] * 100 for s in r_stats], "o--", color=colors["direct"], lw=2.0, label="S2 Direct")
    ax.plot(xr, [s["bestview_sr"] * 100 for s in r_stats], "s--", color=colors["bv"], lw=2.0, label="S2 + Best-View")
    ax.plot(xr, [s["sv3d_sr"] * 100 for s in r_stats], "^-", color=colors["sv3d"], lw=2.0, label="S2 + S1.5 (Single-View)")
    ax.plot(xr, [s["s15_sr"] * 100 for s in r_stats], "D-", color=colors["s15"], lw=2.5, markersize=7, label="S2 + S1.5 (Active Scan)")
    for i, s in enumerate(r_stats):
        ax.annotate(f"{s['s15_sr']*100:.1f}%", (xr[i], s["s15_sr"] * 100 + 1.8), ha="center", fontsize=8.5, color=colors["s15"], fontweight="bold")
        ax.annotate(f"{s['direct_sr']*100:.1f}%", (xr[i], s["direct_sr"] * 100 + 1.5), ha="center", fontsize=8, color="#666666")
    ax.set_xticks(xr)
    ax.set_xticklabels([REGIME_LABELS[r] for r in REGIMES], fontsize=8.5)
    ax.set_ylabel("Pooled End-to-End Success Rate (%)")
    ax.set_title("(b) Robustness Under S2 Arrival Error Regimes")
    ax.set_ylim(-2, max(s["s15_sr"] * 100 for s in r_stats) + 12)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: Residual Base-Pose Error (cm) Reduction
    ax = axes[2]
    xc = np.arange(len(REGIMES))
    w3 = 0.25
    ax.bar(xc - w3, [s["init_err_cm"] for s in r_stats], w3, label="S2 Arrival Error", color=colors["direct"])
    ax.bar(xc, [s["bv_err_cm"] for s in r_stats], w3, label="After Best-View 3D", color=colors["bv"])
    ax.bar(xc + w3, [s["s15_err_cm"] for s in r_stats], w3, label="After S1.5 Zero-Render", color=colors["s15"])
    for i, s in enumerate(r_stats):
        ax.text(xc[i] - w3, s["init_err_cm"] + 1.0, f"{s['init_err_cm']:.0f}", ha="center", fontsize=8)
        ax.text(xc[i], s["bv_err_cm"] + 1.0, f"{s['bv_err_cm']:.1f}", ha="center", fontsize=8)
        ax.text(xc[i] + w3, s["s15_err_cm"] + 1.0, f"{s['s15_err_cm']:.1f}", ha="center", fontsize=8, fontweight="bold", color=colors["s15"])
    ax.axhline(5.0, color="#D55E00", linestyle=":", lw=1.5, label="5 cm Basin Threshold")
    ax.set_xticks(xc)
    ax.set_xticklabels([REGIME_LABELS[r] for r in REGIMES], fontsize=8.5)
    ax.set_ylabel("Mean Base Position Error (cm)")
    ax.set_title("(c) Zero-Render 3D Pose Error Reduction")
    ax.set_ylim(0, 68)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout()
    png_path = os.path.join(FIG_DIR, "fig4_e2e_s2_s15_s1_validation.png")
    pdf_path = os.path.join(FIG_DIR, "fig4_e2e_s2_s15_s1_validation.pdf")
    plt.savefig(png_path, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved figures: {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
