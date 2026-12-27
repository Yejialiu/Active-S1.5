"""
Motivation Experiment 3:
  Zero-Render Handoff Readiness Analysis (Leave-One-Scene-Out across 5 Unseen RoboCasa Kitchens).

Evaluates lightweight zero-render predictors of frozen bc_xfmr execution readiness:
  - Heuristic baselines:
      * Random / Uniform collision-free pose
      * Max Target 3D Visibility (demonstrating Sensing != Execution)
      * Min Distance-to-Target
      * Policy GMM Variance (native scalar uncertainty)
  - Learned lightweight linear probes (strict Leave-One-Scene-Out CV across layouts [1, 4, 7, 8, 9]):
      * Frozen 2D Policy Encoder Features (208-D)  [+ within-scene LOO comparison]
      * Policy GMM Uncertainty (4-D)
      * Zero-Render 3D Spatial Coverage (4-D)
      * Relative 3D Geometry (2-D)
      * Zero-Render 3D Spatial + Geometry (6-D)
      * Zero-Render 3D Spatial + Geometry + GMM (10-D)

Saves full results (per-scene AUCs, OOF ROC/PR curves, Top-K handoff success, latency stats)
to /data/yjliu/robot/NWMM/results/motivation/exp3_handoff_readiness.json.
"""
import os
import json
import time
import argparse
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve


TEST_LAYOUTS = [1, 4, 7, 8, 9]


def load_exp1_dataset(results_dir):
    all_recs = []
    all_feats = []
    per_layout_meta = {}
    for l in TEST_LAYOUTS:
        jpath = os.path.join(results_dir, f"exp1_layout{l}.json")
        fpath = os.path.join(results_dir, f"exp1_layout{l}_feats.npz")
        with open(jpath) as f:
            d = json.load(f)
        feats = np.load(fpath)["feats"]
        per_layout_meta[str(l)] = {
            "layout_id": l,
            "target_fixture": d["target_fixture"],
            "lang": d["lang"],
            "n_valid": d["n_valid"],
            "n_success": d["n_success"],
            "success_rate": d["success_rate"],
            "ref_target_voxels": d["ref_target_voxels"],
            "ref_obstacle_voxels": d["ref_obstacle_voxels"],
        }
        for r in d["records"]:
            if r["collision_free"]:
                rec = dict(r)
                rec["layout_id"] = l
                all_recs.append(rec)
                all_feats.append(feats[r["feat_idx"]])

    X_feat = np.stack(all_feats, axis=0)
    y = np.array([int(r["success"]) for r in all_recs], dtype=np.int32)
    groups = np.array([r["layout_id"] for r in all_recs], dtype=np.int32)
    return all_recs, X_feat, y, groups, per_layout_meta


def evaluate_score_array(scores, y, groups):
    """Evaluate a ranking score array across scenes (AUC, AP, Top-1/3/5 handoff SR, ROC curve)."""
    oof_auc = float(roc_auc_score(y, scores))
    oof_ap = float(average_precision_score(y, scores))
    fpr, tpr, _ = roc_curve(y, scores)
    prec, rec, _ = precision_recall_curve(y, scores)

    per_scene = {}
    scene_aucs = []
    top1_hits = []
    top3_srs = []
    top5_srs = []

    for l in TEST_LAYOUTS:
        m = groups == l
        yte = y[m]
        ste = scores[m]
        s_auc = float(roc_auc_score(yte, ste))
        s_ap = float(average_precision_score(yte, ste))
        order = np.argsort(-ste)
        t1 = int(yte[order[0]])
        t3 = float(yte[order[: min(3, len(yte))]].mean())
        t5 = float(yte[order[: min(5, len(yte))]].mean())
        scene_aucs.append(s_auc)
        top1_hits.append(t1)
        top3_srs.append(t3)
        top5_srs.append(t5)
        per_scene[str(l)] = {
            "auc": s_auc,
            "ap": s_ap,
            "top1_success": t1,
            "top3_success_rate": t3,
            "top5_success_rate": t5,
            "n_poses": int(len(yte)),
            "n_success": int(yte.sum()),
        }

    return {
        "oof_auc": oof_auc,
        "oof_ap": oof_ap,
        "scene_auc_mean": float(np.mean(scene_aucs)),
        "scene_auc_std": float(np.std(scene_aucs)),
        "top1_success_count": int(np.sum(top1_hits)),
        "top1_success_rate": float(np.mean(top1_hits)),
        "top3_success_rate": float(np.mean(top3_srs)),
        "top5_success_rate": float(np.mean(top5_srs)),
        "per_scene": per_scene,
        "roc_fpr": [float(x) for x in fpr],
        "roc_tpr": [float(x) for x in tpr],
        "pr_precision": [float(x) for x in prec],
        "pr_recall": [float(x) for x in rec],
    }


def evaluate_loso_linear_probe(X, y, groups, C=0.2):
    """Strict Leave-One-Scene-Out cross-validation with L2-regularized LogisticRegression."""
    oof_probs = np.zeros(len(y), dtype=np.float64)
    infer_times_ms = []
    coef_list = []

    for l in TEST_LAYOUTS:
        tr = groups != l
        te = groups == l
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=0),
        )
        clf.fit(X[tr], y[tr])
        t0 = time.perf_counter()
        probs = clf.predict_proba(X[te])[:, 1]
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, int(te.sum()))
        infer_times_ms.append(dt_ms)
        oof_probs[te] = probs
        coef_list.append(clf.named_steps["logisticregression"].coef_[0].tolist())

    res = evaluate_score_array(oof_probs, y, groups)
    res["probe_infer_ms_per_pose"] = float(np.mean(infer_times_ms))
    res["n_features"] = int(X.shape[1])
    res["C"] = float(C)
    res["mean_abs_coef"] = [float(x) for x in np.mean(np.abs(coef_list), axis=0)]
    res["mean_coef"] = [float(x) for x in np.mean(coef_list, axis=0)]
    return res


def evaluate_within_scene_loo(X, y, groups, C=0.1):
    """Within-scene Leave-One-Out CV to quantify in-scene separability vs cross-scene shift."""
    per_scene = {}
    aucs = []
    for l in TEST_LAYOUTS:
        m = groups == l
        Xl, yl = X[m], y[m]
        if yl.sum() < 2 or (len(yl) - yl.sum()) < 2:
            per_scene[str(l)] = {"auc": None, "n_poses": int(len(yl)), "n_success": int(yl.sum())}
            continue
        loo = LeaveOneOut()
        probs = np.zeros(len(yl), dtype=np.float64)
        for tr, te in loo.split(Xl):
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=0),
            )
            clf.fit(Xl[tr], yl[tr])
            probs[te] = clf.predict_proba(Xl[te])[:, 1]
        auc = float(roc_auc_score(yl, probs))
        aucs.append(auc)
        per_scene[str(l)] = {"auc": auc, "n_poses": int(len(yl)), "n_success": int(yl.sum())}
    return {
        "mean_scene_auc": float(np.mean(aucs)),
        "std_scene_auc": float(np.std(aucs)),
        "per_scene": per_scene,
    }


def main(results_dir):
    all_recs, X_feat, y, groups, per_layout_meta = load_exp1_dataset(results_dir)

    # Feature matrices
    X_vis3d = np.array(
        [[r["target_cov_all"], r["obs_cov_all"], r["target_cov_wrist"], r["target_px_all"]] for r in all_recs],
        dtype=np.float64,
    )
    X_geom = np.array(
        [[r["dist_to_target"], r["heading_err_deg"]] for r in all_recs],
        dtype=np.float64,
    )
    X_gmm = np.array(
        [[r["gmm_total_var"], r["gmm_arm_var"], r["mode_dispersion"], r["mix_entropy"]] for r in all_recs],
        dtype=np.float64,
    )
    X_3d_geom = np.hstack([X_vis3d, X_geom])
    X_3d_geom_gmm = np.hstack([X_vis3d, X_geom, X_gmm])

    # 1. Decoupling correlations (Exp 1 summary statistics)
    corr_metrics = [
        "target_cov_all",
        "obs_cov_all",
        "target_cov_wrist",
        "target_px_all",
        "dist_to_target",
        "dist_to_default",
        "heading_err_deg",
        "fwd",
        "side",
        "gmm_total_var",
        "mix_entropy",
    ]
    exp1_correlations = {}
    for m in corr_metrics:
        vals = np.array([r[m] for r in all_recs], dtype=np.float64)
        r_pb, p_val = stats.pointbiserialr(y, vals)
        exp1_correlations[m] = {
            "r_pointbiserial": float(r_pb),
            "p_value": float(p_val),
            "succ_mean": float(vals[y == 1].mean()),
            "succ_std": float(vals[y == 1].std()),
            "fail_mean": float(vals[y == 0].mean()),
            "fail_std": float(vals[y == 0].std()),
        }

    # 2. Direct zero-training heuristic rankers
    heuristics = {
        "target_3d_vis_rank": evaluate_score_array(
            np.array([r["target_cov_all"] for r in all_recs]), y, groups
        ),
        "neg_obstacle_vis_rank": evaluate_score_array(
            -np.array([r["obs_cov_all"] for r in all_recs]), y, groups
        ),
        "neg_dist_to_target_rank": evaluate_score_array(
            -np.array([r["dist_to_target"] for r in all_recs]), y, groups
        ),
        "neg_heading_err_rank": evaluate_score_array(
            -np.array([r["heading_err_deg"] for r in all_recs]), y, groups
        ),
        "gmm_total_var_rank": evaluate_score_array(
            np.array([r["gmm_total_var"] for r in all_recs]), y, groups
        ),
    }

    # 3. Strict Leave-One-Scene-Out (LOSO) learned linear probes
    loso_probes = {
        "frozen_2d_policy_feat": evaluate_loso_linear_probe(X_feat, y, groups, C=0.1),
        "policy_gmm_uncertainty": evaluate_loso_linear_probe(X_gmm, y, groups, C=0.1),
        "spatial_3d_coverage": evaluate_loso_linear_probe(X_vis3d, y, groups, C=0.2),
        "relative_3d_geometry": evaluate_loso_linear_probe(X_geom, y, groups, C=0.2),
        "spatial_3d_plus_geometry": evaluate_loso_linear_probe(X_3d_geom, y, groups, C=0.2),
        "spatial_3d_geom_gmm": evaluate_loso_linear_probe(X_3d_geom_gmm, y, groups, C=0.2),
    }

    # 4. Within-scene LOO comparison (exposes 2D domain shift vs 3D invariance)
    within_scene_loo = {
        "frozen_2d_policy_feat": evaluate_within_scene_loo(X_feat, y, groups, C=0.1),
        "spatial_3d_plus_geometry": evaluate_within_scene_loo(X_3d_geom, y, groups, C=0.2),
    }

    # 5. Latency summary (excluding first cold CUDA warmup pose per layout)
    warm_latencies = []
    for l in TEST_LAYOUTS:
        l_lats = [r["probe_latency_ms"] for r in all_recs if r["layout_id"] == l]
        warm_latencies.extend(l_lats[1:])  # drop cold-start first forward pass
    all_latencies = [r["probe_latency_ms"] for r in all_recs]

    out = {
        "n_layouts": len(TEST_LAYOUTS),
        "layouts": TEST_LAYOUTS,
        "n_valid_poses": int(len(all_recs)),
        "n_success": int(y.sum()),
        "uniform_success_rate": float(y.mean()),
        "per_layout_meta": per_layout_meta,
        "latency_ms": {
            "all_mean": float(np.mean(all_latencies)),
            "warm_mean": float(np.mean(warm_latencies)),
            "warm_median": float(np.median(warm_latencies)),
            "warm_p95": float(np.percentile(warm_latencies, 95)),
            "linear_probe_ms": float(loso_probes["spatial_3d_plus_geometry"]["probe_infer_ms_per_pose"]),
        },
        "exp1_correlations": exp1_correlations,
        "heuristics": heuristics,
        "loso_probes": loso_probes,
        "within_scene_loo": within_scene_loo,
        "feature_names": {
            "spatial_3d_plus_geometry": [
                "target_cov_all",
                "obs_cov_all",
                "target_cov_wrist",
                "target_px_all",
                "dist_to_target",
                "heading_err_deg",
            ]
        },
    }

    out_path = os.path.join(results_dir, "exp3_handoff_readiness.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"[Exp3] Saved results to {out_path}")
    print(f"  Dataset: {len(all_recs)} valid poses across 5 unseen kitchens, {y.sum()} successes ({y.mean()*100:.1f}%)")
    print(
        f"  Warm policy forward latency: median={out['latency_ms']['warm_median']:.2f} ms "
        f"(p95={out['latency_ms']['warm_p95']:.2f} ms); linear probe={out['latency_ms']['linear_probe_ms']:.4f} ms/pose"
    )
    print("\n--- Summary Table (Strict Leave-One-Scene-Out on Unseen Kitchens) ---")
    print(f"{'Method':32s} | {'OOF AUC':>7s} | {'Scene AUC':>11s} | {'AP':>5s} | {'Top-1':>9s} | {'Top-3':>6s} | {'Top-5':>6s}")
    print("-" * 92)
    rows = [
        ("Target 3D Visibility (rank)", heuristics["target_3d_vis_rank"]),
        ("Policy GMM Variance (rank)", heuristics["gmm_total_var_rank"]),
        ("Frozen 2D Policy Feat (LOSO)", loso_probes["frozen_2d_policy_feat"]),
        ("Policy GMM 4-D Probe (LOSO)", loso_probes["policy_gmm_uncertainty"]),
        ("3D Spatial Coverage (LOSO)", loso_probes["spatial_3d_coverage"]),
        ("Relative 3D Geometry (LOSO)", loso_probes["relative_3d_geometry"]),
        ("3D Spatial + Geometry (LOSO)", loso_probes["spatial_3d_plus_geometry"]),
        ("3D Spatial+Geom+GMM (LOSO)", loso_probes["spatial_3d_geom_gmm"]),
    ]
    for name, r in rows:
        print(
            f"{name:32s} | {r['oof_auc']:7.3f} | {r['scene_auc_mean']:.3f}±{r['scene_auc_std']:.3f} | "
            f"{r['oof_ap']:5.3f} | {r['top1_success_count']}/5 ({r['top1_success_rate']*100:3.0f}%) | "
            f"{r['top3_success_rate']*100:5.1f}% | {r['top5_success_rate']*100:5.1f}%"
        )
    print(
        f"\n  Within-scene LOO AUC (4 scenes with >=2 pos): "
        f"Frozen 2D Feat = {within_scene_loo['frozen_2d_policy_feat']['mean_scene_auc']:.3f} ± {within_scene_loo['frozen_2d_policy_feat']['std_scene_auc']:.3f} "
        f"vs. 3D Spatial+Geom = {within_scene_loo['spatial_3d_plus_geometry']['mean_scene_auc']:.3f} ± {within_scene_loo['spatial_3d_plus_geometry']['std_scene_auc']:.3f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="/data/yjliu/robot/NWMM/results/motivation")
    args = parser.parse_args()
    main(args.results_dir)
