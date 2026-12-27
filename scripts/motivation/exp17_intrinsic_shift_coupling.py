"""
Exp 17: Zero-Training Empirical Validation of:
  #1 Shared Persistent 3D Map (S2 <-> Map <-> S1/S0)
  #2 Intrinsic S1 Distribution-Shift Coupling (Frozen S1's own GMM uncertainty + Map-Policy alignment)

ZERO external probe training (no LOSO logistic regression!), ZERO action-residual hacks!
Tests on unseen RoboCasa kitchens (L1, L4, L7, L8, L9) whether:
  (a) Frozen S1's own intrinsic GMM uncertainty (total variance / mode entropy) & Map-Policy
      action alignment separate in-basin (success) vs. shifted (fail) poses with ZERO training.
  (b) Pure Zero-Training #1 Shared 3D Map + #2 Intrinsic Shift Verification works end-to-end.
"""
import os
import sys
import json
import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import exp4_e2e_s15_validation as E4
import exp7_p0_vectorized_basin_prior as E7
import exp8b_p1_nbv_and_real_s0_drive as E8

RESULTS_DIR = "/data/yjliu/robot/NWMM/results/motivation"
OUT_JSON = os.path.join(RESULTS_DIR, "exp17_intrinsic_shift_coupling.json")


def measure_s1_intrinsic_shift(model, rollout_model, obs, uenv, target_centroid_3d):
    """
    Query frozen S1's OWN native GMM action distribution (1 forward pass, <3 ms, ZERO training!):
      - gmm_total_var: Law of total variance of EEF translation action act[:3]
      - gmm_entropy:   Mixture mode entropy H(pi(mode | obs))
      - map_policy_cos: Cosine alignment between S1's own expected EEF motion E[act[:3]]
                        and the 3D vector from live EEF to the Shared 3D Map target slot!
    """
    t0 = time.perf_counter()
    obs_t = rollout_model._prepare_observation(obs)
    goal = rollout_model.current_goal if hasattr(rollout_model, "current_goal") else None
    net = model.nets["policy"]
    with torch.no_grad():
        dist = net.forward_train(obs_t, goal) if hasattr(net, "forward_train") else net(obs_t, goal)
        logits = dist.mixture_distribution.logits  # (B, T, M) or (B, M)
        probs = torch.softmax(logits, dim=-1)
        mix_ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
        # Take last timestep if sequence
        if mix_ent.ndim > 1:
            probs_last = probs[0, -1]
            means_last = dist.component_distribution.base_dist.loc[0, -1, :, :3]   # (M, 3)
            scales_last = dist.component_distribution.base_dist.scale[0, -1, :, :3] # (M, 3)
            ent_val = float(mix_ent[0, -1].item())
        else:
            probs_last = probs[0]
            means_last = dist.component_distribution.base_dist.loc[0, :, :3]
            scales_last = dist.component_distribution.base_dist.scale[0, :, :3]
            ent_val = float(mix_ent[0].item())

        mu_bar = (probs_last.unsqueeze(-1) * means_last).sum(dim=0)  # (3,) in robot base frame
        inter_var = (probs_last.unsqueeze(-1) * (means_last - mu_bar.unsqueeze(0)) ** 2).sum(dim=0).mean()
        intra_var = (probs_last.unsqueeze(-1) * (scales_last ** 2)).sum(dim=0).mean()
        total_var = float((inter_var + intra_var).item())
        mu_np = mu_bar.cpu().numpy()

    # Map-Policy Vector Alignment in base frame
    sid = uenv.robots[0].eef_site_id
    if isinstance(sid, dict):
        sid = sid.get("right", list(sid.values())[0])
    eef_w = uenv.sim.data.site_xpos[sid].copy()
    _, byaw = C.get_base_world_pose(uenv)
    cy, sy = np.cos(byaw), np.sin(byaw)
    if target_centroid_3d is not None:
        v_w = target_centroid_3d - eef_w
        v_b = np.array([cy * v_w[0] + sy * v_w[1], -sy * v_w[0] + cy * v_w[1], v_w[2]])
        cos_sim = float(np.dot(mu_np, v_b) / ((np.linalg.norm(mu_np) + 1e-6) * (np.linalg.norm(v_b) + 1e-6)))
    else:
        cos_sim = 0.0

    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "gmm_total_var": total_var,
        "gmm_inter_var": float(inter_var.item()),
        "gmm_entropy": ent_val,
        "map_policy_cos": cos_sim,
        "eef_act_norm": float(np.linalg.norm(mu_np)),
        "latency_ms": ms,
    }


def eval_layout(layout_id):
    task_name = "CloseSingleDoor"
    policy_name = "bc_xfmr"
    config, env_meta, model, rollout_model, _ = C.load_frozen_policy(
        env_name=task_name, method_name=policy_name, seed=1
    )
    env, _ = C.create_scene_env(config, layout_id=layout_id, style_id=layout_id, seed=0, env_meta=env_meta)
    uenv = env.unwrapped.env
    init_state = C.save_initial_sim_state(uenv)
    lang_str = uenv.get_ep_meta()["lang"]
    base_bounds, floor_bounds, _, _, rsize = C.get_env_map_and_default_robot_init_pose(env=uenv)
    t_gids, o_gids, true_tpos = C.get_target_and_obstacle_geom_ids(uenv)

    # Probe intrinsic S1 shift across 12 poses spanning in-basin (0..12cm) vs shifted (25..50cm)
    probe_grid = [
        (0.0, 0.0, 0.0), (-0.08, 0.0, 0.0), (0.0, 0.08, 0.0), (0.0, -0.08, 0.0),
        (-0.20, 0.15, -10.0), (-0.20, -0.15, 10.0), (-0.30, 0.20, -15.0), (-0.30, -0.20, 15.0),
        (-0.40, 0.25, -20.0), (-0.40, -0.25, 20.0), (-0.45, 0.0, 0.0), (-0.15, 0.35, -25.0),
    ]
    recs = []
    for f, s, yd in probe_grid:
        C.restore_sim_state(uenv, init_state)
        C.set_base_local_delta(uenv, init_state, f, s, np.deg2rad(yd))
        if not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
            continue
        obs = C.sync_frame_stack(env)
        rollout_model.start_episode(lang=lang_str)
        sig = measure_s1_intrinsic_shift(model, rollout_model, obs, uenv, true_tpos)
        err_cm = float(np.hypot(f, s) * 100.0)
        # Run actual frozen S1 rollout to get true binary success
        succ, _ = C.run_closed_loop_rollout(env, rollout_model, lang_str, horizon=220)
        sig["err_cm"] = round(err_cm, 1)
        sig["in_basin"] = int(err_cm <= 15.0)
        sig["success"] = int(succ)
        sig["layout_id"] = layout_id
        recs.append(sig)
    print(f"[L{layout_id}] valid={len(recs)}, succ={sum(r['success'] for r in recs)}/{len(recs)}", flush=True)
    return recs


def main():
    t0 = time.time()
    all_recs = []
    for lid in [1, 4, 7, 8, 9]:
        all_recs.extend(eval_layout(lid))

    y_basin = np.array([r["in_basin"] for r in all_recs])
    y_succ = np.array([r["success"] for r in all_recs])
    neg_var = np.array([-r["gmm_total_var"] for r in all_recs])
    neg_ent = np.array([-r["gmm_entropy"] for r in all_recs])
    cos_al = np.array([r["map_policy_cos"] for r in all_recs])
    # Zero-training combined intrinsic shift score (z-scored or raw sum: alignment - variance)
    comb = (cos_al - cos_al.mean()) / (cos_al.std() + 1e-6) + (neg_var - neg_var.mean()) / (neg_var.std() + 1e-6)

    summary = {
        "n_poses": len(all_recs),
        "n_success": int(y_succ.sum()),
        "mean_latency_ms": float(np.mean([r["latency_ms"] for r in all_recs])),
        "auc_in_basin": {
            "neg_gmm_var": float(roc_auc_score(y_basin, neg_var)),
            "neg_gmm_ent": float(roc_auc_score(y_basin, neg_ent)),
            "map_policy_cos": float(roc_auc_score(y_basin, cos_al)),
            "combined_zero_train": float(roc_auc_score(y_basin, comb)),
        },
        "auc_task_success": {
            "neg_gmm_var": float(roc_auc_score(y_succ, neg_var)) if 0 < y_succ.sum() < len(y_succ) else -1.0,
            "neg_gmm_ent": float(roc_auc_score(y_succ, neg_ent)) if 0 < y_succ.sum() < len(y_succ) else -1.0,
            "map_policy_cos": float(roc_auc_score(y_succ, cos_al)) if 0 < y_succ.sum() < len(y_succ) else -1.0,
            "combined_zero_train": float(roc_auc_score(y_succ, comb)) if 0 < y_succ.sum() < len(y_succ) else -1.0,
        },
        "elapsed_sec": round(time.time() - t0, 1),
        "records": all_recs,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== EXP 17 ZERO-TRAINING INTRINSIC SHIFT SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
