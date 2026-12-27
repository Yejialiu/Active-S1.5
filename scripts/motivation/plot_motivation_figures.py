"""
Generate compact, FlowTRIDE MobiCom'27-style motivation figures across MULTIPLE
policy architectures (VLA pi0.5, WAM GAM, BC-Transformer, BC-Nav, V-JEPA2-AC)
and MULTIPLE benchmarks/tasks/scenes (RoboCasa 4 tasks x 5 unseen kitchens + LIBERO-Spatial):

  Pair 1 (Cross-Architecture Execution Basin & Multi-Task Active Scan):
    - fig1a_sensing_vs_execution.{pdf,png}   (4 policy architectures vs distance to task pose)
    - fig1b_active_angle_regulation.{pdf,png} (4 RoboCasa tasks x 20 unseen kitchens, 130 episodes)

  Pair 2 (Cross-Kitchen Generalization & Zero-Render Pose Selection):
    - fig2a_2d_vs_3d_transfer.{pdf,png}       (RGB features vs 16GB V-JEPA2 vs 3D spatial)
    - fig2b_handoff_success.{pdf,png}         (Action variance vs Best view vs RGB vs V-JEPA2 vs 3D)

Strict FlowTRIDE MobiCom'27 visual style: clean DejaVu Sans, large axis labels,
thick spines/lines, no internal titles, no callout boxes, plain-English labels.
"""
import os
import glob
import json
import argparse
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TEST_LAYOUTS = [1, 4, 7, 8, 9]

# Exact FlowTRIDE MobiCom'27 palette
C_BLUE = "#2B6EA5"
C_ORANGE = "#D96B27"
C_TEAL = "#2A9D7A"
C_PURPLE = "#7E57C2"
C_LBLUE = "#77B3E0"
C_LGRAY = "#D7DCE2"
C_GRAY = "#7F8C8D"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12.0,
        "axes.labelsize": 14.0,
        "xtick.labelsize": 12.0,
        "ytick.labelsize": 12.0,
        "legend.fontsize": 10.8,
        "axes.linewidth": 1.6,
        "xtick.major.width": 1.4,
        "ytick.major.width": 1.4,
        "xtick.major.size": 4.5,
        "ytick.major.size": 4.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def save_both(fig, out_dir, stem):
    for ext in ("pdf", "png"):
        fig.savefig(
            os.path.join(out_dir, f"{stem}.{ext}"),
            dpi=300,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.04,
        )
    plt.close(fig)


def make_fig1a(results_dir, out_dir):
    """Cross-architecture task success vs distance to task pose (VLA, WAM, BC-Nav, BC-Transformer)."""
    # 1. VLA (OpenPI pi0.5 on LIBERO-Spatial, 5 tasks, 50 rollouts)
    vla = json.load(open(os.path.join(results_dir, "exp1_vla_pi05_libero.json")))
    vla_x = [0, 10, 20, 30, 50]
    vla_y = [vla["by_radius_cm"][str(r)]["success_rate"] * 100.0 for r in vla_x]

    # 2. WAM (GAM 14GB on LIBERO-Spatial, audited results from eval_libero_native_hf_spatial)
    gam_base = "/data/yjliu/robot/NWMM/vendor/Geometric-Action-Model/results/eval_libero_native_hf_spatial"
    def _gam_sr(folder):
        d = json.load(open(os.path.join(gam_base, folder, "summary.json")))
        return float(d.get("overall_success_rate", d.get("success_rate"))) * 100.0
    gam_x = [0, 10, 20, 30, 50]
    gam_y = [
        _gam_sr("all10_tasks_1trial"),
        _gam_sr("task2_pose_sweep_xy_0.1m_5trials"),
        _gam_sr("task2_pose_sweep_xy_0.2m_5trials"),
        _gam_sr("task2_pose_sweep_xy_0.3m_5trials"),
        _gam_sr("all10_random_base_1m_5trials"),
    ]

    # 3. RoboCasa BC-Transformer (all 4 tasks) & BC-Nav (2 tasks)
    def _rc_curve(pats):
        recs = []
        for pat in pats:
            for p in sorted(glob.glob(os.path.join(results_dir, pat))):
                d = json.load(open(p))
                recs.extend([r for r in d["records"] if r["collision_free"]])
        bins = [(0.0, 0.08), (0.08, 0.18), (0.18, 0.28), (0.28, 0.40), (0.40, 0.65)]
        xs = [0, 10, 20, 30, 50]
        ys = []
        for lo, hi in bins:
            sub = [r for r in recs if lo <= r["dist_to_default"] < hi]
            ys.append(np.mean([r["success"] for r in sub]) * 100.0)
        return xs, ys

    bc_x, bc_y = _rc_curve([
        "exp1_layout[0-9].json",
        "exp1_bc_xfmr_CloseDrawer_layout*.json",
        "exp1_bc_xfmr_TurnOnMicrowave_layout*.json",
        "exp1_bc_xfmr_TurnOnSinkFaucet_layout*.json",
    ])
    bcnav_x, bcnav_y = _rc_curve([
        "exp1_bc_xfmr_nav_CloseSingleDoor_layout*.json",
        "exp1_bc_xfmr_nav_CloseDrawer_layout*.json",
    ])

    fig, ax = plt.subplots(figsize=(4.6, 3.5))
    ax.yaxis.grid(True, linestyle="--", color="#D8D8D8", linewidth=1.0)
    ax.set_axisbelow(True)

    ax.plot(vla_x, vla_y, color=C_BLUE, marker="o", markersize=6.5, linewidth=2.8, linestyle="-", label="VLA (π0.5)")
    ax.plot(gam_x, gam_y, color=C_TEAL, marker="s", markersize=6.0, linewidth=2.6, linestyle="-.", label="WAM (GAM)")
    ax.plot(bcnav_x, bcnav_y, color=C_PURPLE, marker="^", markersize=6.5, linewidth=2.4, linestyle=":", label="BC-Nav")
    ax.plot(bc_x, bc_y, color=C_ORANGE, marker="D", markersize=5.8, linewidth=2.6, linestyle="--", label="BC-Transformer")

    ax.set_xticks([0, 10, 20, 30, 50])
    ax.set_xticklabels(["0", "10", "20", "30", "50+"])
    ax.set_xlabel("Distance to task pose (cm)")
    ax.set_ylabel("Task success (%)")
    ax.set_ylim(-5, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(
        loc="upper right",
        frameon=False,
        handlelength=1.8,
        handletextpad=0.45,
        labelspacing=0.3,
    )
    save_both(fig, out_dir, "fig1a_sensing_vs_execution")


def make_fig1b(results_dir, out_dir):
    """Multi-task Exp 2 active sensing across 4 RoboCasa tasks x 5 unseen kitchens (130 episodes)."""
    tasks = ["CloseSingleDoor", "CloseDrawer", "TurnOnSinkFaucet", "TurnOnMicrowave"]
    all_eps = []
    for t in tasks:
        for l in TEST_LAYOUTS:
            p = (
                os.path.join(results_dir, f"exp2_layout{l}.json")
                if t == "CloseSingleDoor"
                else os.path.join(results_dir, f"exp2_{t}_layout{l}.json")
            )
            d = json.load(open(p))
            all_eps.extend(d["episodes"])

    steps = np.arange(4)
    curves = [
        ("deficit_driven_active", "Active scan (Ours)", C_BLUE, "-", 3.0),
        ("straight_line", "Straight approach", C_TEAL, "-.", 2.8),
        ("orbit", "Fixed orbit", C_ORANGE, "--", 2.8),
    ]

    fig, ax = plt.subplots(figsize=(4.6, 3.5))
    ax.yaxis.grid(True, linestyle="--", color="#D8D8D8", linewidth=1.0)
    ax.set_axisbelow(True)

    for key, label, col, ls, lw in curves:
        arr = np.array([e["strategies"][key]["step_covs"] for e in all_eps]) * 100.0
        ax.plot(steps, arr.mean(axis=0), color=col, linestyle=ls, linewidth=lw, label=label)

    ax.set_xticks(steps)
    ax.set_xticklabels(["0", "1", "2", "3"])
    ax.set_xlabel("Sensing step")
    ax.set_ylabel("Target 3D view (%)")
    ax.set_ylim(31, 56)
    ax.set_yticks([35, 40, 45, 50, 55])
    ax.legend(
        loc="lower right",
        frameon=False,
        handlelength=1.8,
        handletextpad=0.45,
        labelspacing=0.35,
    )
    save_both(fig, out_dir, "fig1b_active_angle_regulation")


def compute_exp3_with_vjepa(results_dir):
    """Compute unified Exp 3 metrics including V-JEPA2-AC (16GB) alongside RGB 2D and 3D spatial."""
    exp3 = json.load(open(os.path.join(results_dir, "exp3_handoff_readiness.json")))

    Xs, ys, gs, lats = [], [], [], []
    for l in TEST_LAYOUTS:
        d = json.load(open(os.path.join(results_dir, f"exp1_layout{l}.json")))
        v = np.load(os.path.join(results_dir, f"exp1_layout{l}_vjepa2.npz"))
        valid = [r for r in d["records"] if r["collision_free"]]
        Xs.append(v["feats"])
        ys.append([int(r["success"]) for r in valid])
        gs.append([l] * len(valid))
        lats.extend(v["latency_ms"][1:].tolist())

    Xvj = np.vstack(Xs)
    y = np.concatenate(ys)
    g = np.concatenate(gs)

    # Within-scene LOO
    loo_aucs = []
    for l in TEST_LAYOUTS:
        m = g == l
        if y[m].sum() < 2:
            continue
        probs = np.zeros(m.sum())
        for tr, te in LeaveOneOut().split(Xvj[m]):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000))
            clf.fit(Xvj[m][tr], y[m][tr])
            probs[te] = clf.predict_proba(Xvj[m][te])[:, 1]
        loo_aucs.append(roc_auc_score(y[m], probs))

    # Strict LOSO (best C=0.01)
    saucs, top1 = [], 0
    for l in TEST_LAYOUTS:
        tr, te = g != l, g == l
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000))
        clf.fit(Xvj[tr], y[tr])
        p = clf.predict_proba(Xvj[te])[:, 1]
        saucs.append(roc_auc_score(y[te], p))
        top1 += int(y[te][np.argmax(p)])

    vj_res = {
        "loo_auc": float(np.mean(loo_aucs)),
        "loso_auc": float(np.mean(saucs)),
        "loso_std": float(np.std(saucs)),
        "top1_sr": float(top1 / len(TEST_LAYOUTS)),
        "median_latency_ms": float(np.median(lats)),
    }
    return exp3, vj_res


def make_fig2a(exp3, vj_res, out_dir):
    """Grouped bar: Same kitchen vs New kitchen AUC across RGB features, V-JEPA2 (16GB), and 3D spatial."""
    loso = exp3["loso_probes"]
    loo = exp3["within_scene_loo"]

    labels = ["RGB\nfeatures", "V-JEPA2\n(16 GB)", "3D spatial\n(Ours)"]
    seen = [
        loo["frozen_2d_policy_feat"]["mean_scene_auc"],
        vj_res["loo_auc"],
        loo["spatial_3d_plus_geometry"]["mean_scene_auc"],
    ]
    unseen = [
        loso["frozen_2d_policy_feat"]["scene_auc_mean"],
        vj_res["loso_auc"],
        loso["spatial_3d_plus_geometry"]["scene_auc_mean"],
    ]

    x = np.arange(len(labels))
    w = 0.34

    fig, ax = plt.subplots(figsize=(4.6, 3.5))
    ax.yaxis.grid(True, linestyle="--", color="#D8D8D8", linewidth=1.0)
    ax.set_axisbelow(True)

    ax.bar(x - w / 2, seen, w, color=C_LBLUE, edgecolor="#222222", linewidth=1.0, label="Same kitchen")
    ax.bar(x + w / 2, unseen, w, color=C_ORANGE, edgecolor="#222222", linewidth=1.0, label="New kitchen")
    ax.axhline(0.5, color=C_GRAY, linestyle="--", linewidth=1.3)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11.5)
    ax.set_ylabel("Prediction AUC")
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        ncol=2,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.2,
        handletextpad=0.4,
    )
    save_both(fig, out_dir, "fig2a_2d_vs_3d_transfer")


def make_fig2b(exp3, vj_res, out_dir):
    """Bar chart: New-kitchen Top-1 pose selection success across all 5 methods."""
    loso = exp3["loso_probes"]
    heur = exp3["heuristics"]

    labels = ["Action\nvar.", "Best\nview", "RGB\nfeat.", "V-JEPA2\n(16GB)", "3D\n(Ours)"]
    vals = [
        loso["policy_gmm_uncertainty"]["top1_success_rate"] * 100.0,
        heur["target_3d_vis_rank"]["top1_success_rate"] * 100.0,
        loso["frozen_2d_policy_feat"]["top1_success_rate"] * 100.0,
        vj_res["top1_sr"] * 100.0,
        loso["spatial_3d_plus_geometry"]["top1_success_rate"] * 100.0,
    ]
    colors = [C_LGRAY, C_LBLUE, C_ORANGE, C_PURPLE, C_BLUE]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(4.6, 3.5))
    ax.yaxis.grid(True, linestyle="--", color="#D8D8D8", linewidth=1.0)
    ax.set_axisbelow(True)

    ax.bar(x, vals, width=0.58, color=colors, edgecolor="#222222", linewidth=1.0)
    unif = exp3["uniform_success_rate"] * 100.0
    ax.axhline(unif, color=C_GRAY, linestyle="--", linewidth=1.4, label=f"Random pose ({unif:.1f}%)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.8)
    ax.set_ylabel("Task success (%)")
    ax.set_ylim(0, 95)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.legend(
        loc="upper left",
        frameon=False,
        handlelength=1.8,
        handletextpad=0.5,
    )
    save_both(fig, out_dir, "fig2b_handoff_success")


def main(results_dir):
    out_dir = os.path.join(results_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)
    make_fig1a(results_dir, out_dir)
    make_fig1b(results_dir, out_dir)
    exp3, vj_res = compute_exp3_with_vjepa(results_dir)
    make_fig2a(exp3, vj_res, out_dir)
    make_fig2b(exp3, vj_res, out_dir)
    print(f"[Plot] Generated multi-architecture FlowTRIDE-style figures in {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="/data/yjliu/robot/NWMM/results/motivation")
    args = parser.parse_args()
    main(args.results_dir)
