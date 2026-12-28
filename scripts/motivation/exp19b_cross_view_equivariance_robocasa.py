"""
Exp 19B: Zero-Training Empirical Test of Cross-View Action Equivariance (Design 1 & 2)
         on Frozen RoboCasa bc_xfmr across 5 Unseen Kitchens (L1, L4, L7, L8, L9).

Directly complements Exp 17 (`GMM Var 0.53 | GMM Ent 0.38 | Map-Policy Cos 0.61 | 4D Probe 0.81`)
by measuring 4 zero-training Cross-View & 3D-Grounded metrics on the EXACT same 5 unseen kitchens:
  1) Cross-View Contact Consistency (3D world-frame ray convergence across center/left/right views)
  2) 3D Target Coverage (minimum 3D distance from predicted action ray to 3D target slot)
  3) Policy Response Stability (world-frame action direction stability across +-8 cm physical shift)
  4) Affordance-Conditioned Reachability (zero-training combination of #1 + #2)
"""
import os
import sys
import json
import math
import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

OUT_JSON = "/data/yjliu/robot/NWMM/results/motivation/exp19b_cross_view_robocasa.json"


def query_s1_world_ray(model, rollout_model, obs, uenv):
    """
    Query frozen bc_xfmr expected EEF translation E[act[:3]] (1 forward pass, ZERO training)
    and transform into Shared 3D World Frame:
      - eef_w: world-frame EEF origin
      - dir_w: world-frame unit action direction
      - vec_w: world-frame unnormalized expected EEF motion
    """
    obs_t = rollout_model._prepare_observation(obs)
    goal = rollout_model.current_goal if hasattr(rollout_model, "current_goal") else None
    net = model.nets["policy"]
    with torch.no_grad():
        dist = net.forward_train(obs_t, goal) if hasattr(net, "forward_train") else net(obs_t, goal)
        logits = dist.mixture_distribution.logits
        probs = torch.softmax(logits, dim=-1)
        if probs.ndim > 2:
            probs_last = probs[0, -1]
            means_last = dist.component_distribution.base_dist.loc[0, -1, :, :3]
            scales_last = dist.component_distribution.base_dist.scale[0, -1, :, :3]
        else:
            probs_last = probs[0]
            means_last = dist.component_distribution.base_dist.loc[0, :, :3]
            scales_last = dist.component_distribution.base_dist.scale[0, :, :3]
        mu_bar = (probs_last.unsqueeze(-1) * means_last).sum(dim=0)
        inter_var = (probs_last.unsqueeze(-1) * (means_last - mu_bar.unsqueeze(0)) ** 2).sum(dim=0).mean()
        intra_var = (probs_last.unsqueeze(-1) * (scales_last ** 2)).sum(dim=0).mean()
        total_var = float((inter_var + intra_var).item())
        mu_b = mu_bar.cpu().numpy().astype(np.float64)

    sid = uenv.robots[0].eef_site_id
    if isinstance(sid, dict):
        sid = sid.get("right", list(sid.values())[0])
    eef_w = uenv.sim.data.site_xpos[sid].copy().astype(np.float64)
    _, byaw = C.get_base_world_pose(uenv)
    cy, sy = math.cos(byaw), math.sin(byaw)
    # Base -> World rotation
    vec_w = np.array([cy * mu_b[0] - sy * mu_b[1], sy * mu_b[0] + cy * mu_b[1], mu_b[2]], dtype=np.float64)
    norm_v = float(np.linalg.norm(vec_w)) + 1e-8
    dir_w = vec_w / norm_v
    return eef_w, dir_w, vec_w, total_var


def ray_closest_point_to_target(origin, direction, target, max_len=0.55):
    t = float(np.clip(np.dot(target - origin, direction), 0.0, max_len))
    pt = origin + t * direction
    return float(np.linalg.norm(pt - target)), pt


def multi_ray_convergence(origins, dirs, max_len=0.55):
    """
    Compute 3D world-frame convergence of K predicted action rays (origins_i, dirs_i):
      Find least-squares 3D intersection point p* minimizing sum_i ||(I - d_i d_i^T)(p* - o_i)||^2
      (clamped to forward ray distance in [0.05, max_len]) and return mean ray-to-p* distance.
    """
    if len(origins) < 2:
        return 0.50, origins[0]
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for o, d in zip(origins, dirs):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    # Regularize slightly for near-parallel rays
    p_star = np.linalg.solve(A + 1e-3 * np.eye(3), b)
    dists = []
    for o, d in zip(origins, dirs):
        t = float(np.clip(np.dot(p_star - o, d), 0.02, max_len))
        dists.append(float(np.linalg.norm((o + t * d) - p_star)))
    return float(np.mean(dists)), p_star


def eval_layout(layout_id):
    config, env_meta, model, rollout_model, _ = C.load_frozen_policy(
        env_name="CloseSingleDoor", method_name="bc_xfmr", seed=1
    )
    env, _ = C.create_scene_env(config, layout_id=layout_id, style_id=layout_id, seed=0, env_meta=env_meta)
    uenv = env.unwrapped.env
    init_state = C.save_initial_sim_state(uenv)
    lang_str = uenv.get_ep_meta()["lang"]
    base_bounds, floor_bounds, _, _, rsize = C.get_env_map_and_default_robot_init_pose(env=uenv)
    _, _, true_tpos = C.get_target_and_obstacle_geom_ids(uenv)

    # Exact same pose grid as Exp 17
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

        # Probe 3 local physical viewpoints around (f, s, yd): center, left +8cm, right -8cm
        origins, dirs, vecs, vars_v = [], [], [], []
        for ds in (0.0, 0.08, -0.08):
            C.restore_sim_state(uenv, init_state)
            C.set_base_local_delta(uenv, init_state, f, s + ds, np.deg2rad(yd))
            if ds != 0.0 and not C.check_pose_collision_free(uenv, base_bounds, floor_bounds, rsize):
                continue
            obs = C.sync_frame_stack(env)
            rollout_model.start_episode(lang=lang_str)
            o_w, d_w, v_w, tv = query_s1_world_ray(model, rollout_model, obs, uenv)
            origins.append(o_w)
            dirs.append(d_w)
            vecs.append(v_w)
            vars_v.append(tv)

        if len(origins) < 2:
            continue

        # 1) Cross-View Contact Consistency (world-frame ray convergence)
        ray_spread, p_star = multi_ray_convergence(origins, dirs)
        c_view = float(math.exp(-((ray_spread / 0.10) ** 2)))

        # 2) 3D Target Coverage (mean minimum distance from predicted world rays to 3D target slot)
        t_dists = [ray_closest_point_to_target(o, d, true_tpos)[0] for o, d in zip(origins, dirs)]
        neg_t_dist = float(-np.mean(t_dists))

        # 3) Policy Response Stability (world-frame direction consistency across +-8 cm shift)
        d0 = dirs[0]
        dir_stabs = [float(np.dot(d0, di)) for di in dirs[1:]]
        resp_stab = float(np.mean(dir_stabs))

        # 4) Center Map-Policy Cosine & GMM Var (for apples-to-apples sanity check)
        to_t = true_tpos - origins[0]
        cos_al = float(np.dot(vecs[0], to_t) / ((np.linalg.norm(vecs[0]) + 1e-6) * (np.linalg.norm(to_t) + 1e-6)))
        err_cm = float(math.hypot(f, s) * 100.0)

        recs.append({
            "layout_id": layout_id,
            "err_cm": round(err_cm, 1),
            "in_basin": int(err_cm <= 15.0),
            "n_views": len(origins),
            "neg_gmm_var": float(-vars_v[0]),
            "map_policy_cos": cos_al,
            "c_view_ray_equiv": c_view,
            "neg_ray_spread": float(-ray_spread),
            "target_3d_coverage": neg_t_dist,
            "policy_response_stability": resp_stab,
            "pstar_to_target_m": float(np.linalg.norm(p_star - true_tpos)),
        })
    print(f"[Exp19B L{layout_id}] valid_poses={len(recs)}", flush=True)
    return recs


def main():
    t0 = time.time()
    all_recs = []
    for lid in [1, 4, 7, 8, 9]:
        all_recs.extend(eval_layout(lid))

    y_basin = np.array([r["in_basin"] for r in all_recs])

    def zscore(vals):
        v = np.asarray(vals, dtype=np.float64)
        return (v - v.mean()) / (v.std() + 1e-8)

    aff_reach = zscore([r["c_view_ray_equiv"] for r in all_recs]) + zscore([r["target_3d_coverage"] for r in all_recs])

    metric_map = {
        "neg_gmm_var": [r["neg_gmm_var"] for r in all_recs],
        "map_policy_cos": [r["map_policy_cos"] for r in all_recs],
        "cross_view_contact_equiv": [r["c_view_ray_equiv"] for r in all_recs],
        "target_3d_coverage": [r["target_3d_coverage"] for r in all_recs],
        "policy_response_stability": [r["policy_response_stability"] for r in all_recs],
        "affordance_reachability_0train": aff_reach.tolist(),
    }
    auc_basin = {k: round(float(roc_auc_score(y_basin, v)), 4) for k, v in metric_map.items()}

    out = {
        "policy": "robocasa_bc_xfmr",
        "n_poses": len(all_recs),
        "elapsed_sec": round(time.time() - t0, 1),
        "auc_in_basin": auc_basin,
        "records": all_recs,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== EXP 19B (RoboCasa bc_xfmr, 5 Unseen Kitchens) ZERO-TRAINING AUROC ===", flush=True)
    print(json.dumps({k: v for k, v in out.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
