"""
Exp 19A: Zero-Training Empirical Test of Cross-View Action Equivariance (Design 1 & 2)
         on Frozen OpenPI pi0.5 (3B VLA, Multi-Step Action Chunks) in LIBERO-Spatial.

Tests the foundational hypothesis:
  "Does a frozen manipulation policy exhibit spatially consistent action intentions
   across physical viewpoints, and does this predict real closed-loop execution success
   better than single-view action variance?"

Zero extra training, zero external classifiers!
"""
import os
import sys
import json
import math
import time
import collections
import argparse
import numpy as np

sys.path.insert(0, "/data/yjliu/dllm/external/openpi/packages/openpi-client/src")
sys.path.insert(0, "/data/yjliu/dllm/external/openpi/third_party/libero")

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools, websocket_client_policy


def roc_auc_manual(y_true, y_score):
    """Dependency-free exact ROC-AUC (works in py38 without sklearn)."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return -1.0
    # Pairwise Mann-Whitney U
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / float(len(pos) * len(neg))


def quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def yaw_to_rot3(yaw_rad):
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def apply_base_offset(env, default_pos, default_quat_wxyz, dx, dy):
    inner = getattr(env, "env", env)
    robot = inner.robots[0]
    sim = inner.sim
    root_name = robot.robot_model.root_body
    root_id = int(sim.model.body_name2id(root_name))
    pos = default_pos.copy()
    pos[0] += float(dx)
    pos[1] += float(dy)
    sim.model.body_pos[root_id] = pos
    sim.model.body_quat[root_id] = default_quat_wxyz
    sim.forward()
    bpos = np.asarray(sim.data.get_body_xpos(root_name), dtype=float).copy()
    bquat_wxyz = np.asarray(sim.data.get_body_xquat(root_name), dtype=float).copy()
    bquat_xyzw = bquat_wxyz[[1, 2, 3, 0]]
    robot.base_pos = bpos
    robot.base_ori = bquat_xyzw
    ctrl = getattr(robot, "controller", None)
    if ctrl is not None:
        if callable(getattr(ctrl, "update_base_pose", None)):
            ctrl.update_base_pose(bpos, bquat_xyzw)
        if callable(getattr(ctrl, "reset_goal", None)):
            ctrl.reset_goal()


def query_pi05_chunk(obs, task_desc, client):
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
    wrist_img = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist_img, 224, 224))
    state = np.concatenate(
        (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
    )
    element = {
        "observation/image": img,
        "observation/wrist_image": wrist_img,
        "observation/state": state,
        "prompt": str(task_desc),
    }
    t0 = time.perf_counter()
    chunk = np.asarray(client.infer(element)["actions"], dtype=np.float64)
    ms = (time.perf_counter() - t0) * 1000.0
    return chunk, ms


def chunk_to_world_trajectory(env, obs, chunk, step_scale=0.05):
    """
    Map pi0.5's predicted action chunk (H, 7) from robot base frame into Shared 3D World Frame:
      tau^W_k = eef_world + sum_{j<=k} (step_scale * delta_xyz_j)
    (In LIBERO default orientation yaw=0, base frame axes align with world frame.)
    """
    eef_w = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
    deltas = chunk[:10, :3] * step_scale  # (10, 3)
    traj = eef_w[None, :] + np.cumsum(deltas, axis=0)
    return traj, traj[-1], deltas.sum(axis=0)


def get_scene_target_center(env):
    """Get manipulable target object center on the table (proxy for Shared 3D Map object slot)."""
    inner = getattr(env, "env", env)
    sim = inner.sim
    # In LIBERO-Spatial, target is always a black bowl ("akita_black_bowl")
    pts = []
    for name in sim.model.body_names:
        if "bowl" in name.lower():
            bid = sim.model.body_name2id(name)
            pts.append(np.asarray(sim.data.body_xpos[bid], dtype=np.float64))
    if pts:
        return np.mean(pts, axis=0)
    return np.array([0.0, 0.0, 0.90], dtype=np.float64)


def settle_at_offset(env, init_state, default_pos, default_quat, dx, dy):
    env.reset()
    obs = env.set_init_state(init_state)
    apply_base_offset(env, default_pos, default_quat, dx, dy)
    dummy = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    for _ in range(10):
        obs, _, _, _ = env.step(dummy)
    return obs


def eval_pose_metrics(env, init_state, default_pos, default_quat, dx, dy, task_desc, client):
    """
    Probe frozen pi0.5 at base offset (dx, dy):
      1) Single-view stochastic chunk variance (3 samples at same pose)
      2) Cross-view action equivariance across 3 physical viewpoints:
         center (dx, dy), left (dx, dy + 0.08), right (dx, dy - 0.08)
      3) 3D Target Coverage (predicted world-frame trajectory progress toward 3D object slot)
      4) Policy Response Stability across the 8 cm physical shift
    """
    target_c = get_scene_target_center(env)

    # 1) Center view + 3 stochastic samples (Single-View Variance baseline)
    obs_c = settle_at_offset(env, init_state, default_pos, default_quat, dx, dy)
    sv_ends = []
    sv_trajs = []
    sv_vecs = []
    lat_ms = []
    for _ in range(3):
        ch, ms = query_pi05_chunk(obs_c, task_desc, client)
        traj, end_w, vec_w = chunk_to_world_trajectory(env, obs_c, ch)
        sv_trajs.append(traj)
        sv_ends.append(end_w)
        sv_vecs.append(vec_w)
        lat_ms.append(ms)
    sv_ends = np.asarray(sv_ends)  # (3, 3)
    sv_var = float(np.mean(np.var(sv_ends, axis=0)))
    end_c = sv_ends[0]
    vec_c = sv_vecs[0]
    traj_c = sv_trajs[0]

    # 2) Left & Right physical viewpoint shifts (+8 cm / -8 cm lateral)
    obs_l = settle_at_offset(env, init_state, default_pos, default_quat, dx, dy + 0.08)
    ch_l, _ = query_pi05_chunk(obs_l, task_desc, client)
    traj_l, end_l, vec_l = chunk_to_world_trajectory(env, obs_l, ch_l)

    obs_r = settle_at_offset(env, init_state, default_pos, default_quat, dx, dy - 0.08)
    ch_r, _ = query_pi05_chunk(obs_r, task_desc, client)
    traj_r, end_r, vec_r = chunk_to_world_trajectory(env, obs_r, ch_r)

    # Metric A: Cross-View Contact/Endpoint Equivariance C_view (lower world-frame endpoint variance = better!)
    cv_ends = np.stack([end_c, end_l, end_r], axis=0)  # (3, 3)
    cv_end_var = float(np.mean(np.sum((cv_ends - cv_ends.mean(axis=0, keepdims=True)) ** 2, axis=1)))
    c_view = float(math.exp(-cv_end_var / (0.08 ** 2)))

    # Metric B: Policy Response Stability (how invariant world-frame endpoint is to +-8 cm base shift)
    resp_disp = 0.5 * (float(np.linalg.norm(end_l - end_c)) + float(np.linalg.norm(end_r - end_c)))
    resp_stability = float(-resp_disp / 0.08)

    # Metric C: 3D Target Coverage / Approach Progress (does world-frame trajectory move toward 3D slot?)
    # Measure across all 3 views: distance reduction from start_eef to closest point on predicted trajectory
    progs = []
    min_dists = []
    for obs_v, traj_v in [(obs_c, traj_c), (obs_l, traj_l), (obs_r, traj_r)]:
        eef0 = np.asarray(obs_v["robot0_eef_pos"], dtype=np.float64)
        d0 = float(np.linalg.norm(eef0 - target_c))
        d_min = float(np.min(np.linalg.norm(traj_v - target_c[None, :], axis=1)))
        progs.append(d0 - d_min)
        min_dists.append(d_min)
    target_cov_prog = float(np.mean(progs))
    neg_min_dist = float(-np.mean(min_dists))

    # Metric D: Map-Policy Cosine Alignment (center view)
    to_t = target_c - np.asarray(obs_c["robot0_eef_pos"], dtype=np.float64)
    map_pol_cos = float(np.dot(vec_c, to_t) / ((np.linalg.norm(vec_c) + 1e-6) * (np.linalg.norm(to_t) + 1e-6)))

    return {
        "neg_sv_var": float(-sv_var),
        "sv_var": sv_var,
        "c_view_equiv": c_view,
        "neg_cv_var": float(-cv_end_var),
        "policy_response_stability": resp_stability,
        "target_cov_progress": target_cov_prog,
        "neg_target_min_dist": neg_min_dist,
        "map_policy_cos": map_pol_cos,
        "mean_infer_ms": float(np.mean(lat_ms)),
    }


def rollout_pi05_from_offset(env, init_state, default_pos, default_quat, dx, dy, task_desc, client, max_steps=200):
    obs = settle_at_offset(env, init_state, default_pos, default_quat, dx, dy)
    action_plan = collections.deque()
    for st in range(max_steps):
        if not action_plan:
            ch, _ = query_pi05_chunk(obs, task_desc, client)
            action_plan.extend(ch[:5])
        act = action_plan.popleft()
        obs, _, done, _ = env.step(act.tolist())
        if done:
            return 1, st + 1
    return 0, max_steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8093)
    p.add_argument("--task-ids", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    p.add_argument("--out", type=str, default="/data/yjliu/robot/NWMM/results/motivation/exp19a_cross_view_pi05.json")
    a = p.parse_args()

    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", a.port)
    bench_dict = benchmark.get_benchmark_dict()
    task_suite = bench_dict["libero_spatial"]()

    # 6 poses per task: 2 in-basin (0, 8 cm) + 4 shifted (20, 30, 40, 48 cm) -> 30 total episodes
    pose_offsets = [
        (0.0, 0.0),
        (-0.08, 0.02),
        (-0.18, 0.08),
        (-0.28, -0.10),
        (-0.38, 0.12),
        (-0.46, -0.10),
    ]

    recs = []
    t0 = time.time()
    for tid in a.task_ids:
        task = task_suite.get_task(tid)
        init_states = task_suite.get_task_init_states(tid)
        task_desc = str(task.language)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(7)
        env.reset()
        inner = getattr(env, "env", env)
        root_id = int(inner.sim.model.body_name2id(inner.robots[0].robot_model.root_body))
        default_pos = np.asarray(inner.sim.model.body_pos[root_id], dtype=float).copy()
        default_quat = np.asarray(inner.sim.model.body_quat[root_id], dtype=float).copy()

        init_s = init_states[0]
        for dx, dy in pose_offsets:
            err_cm = float(math.hypot(dx, dy) * 100.0)
            m = eval_pose_metrics(env, init_s, default_pos, default_quat, dx, dy, task_desc, client)
            succ, steps = rollout_pi05_from_offset(env, init_s, default_pos, default_quat, dx, dy, task_desc, client)
            m.update({
                "task_id": int(tid),
                "err_cm": round(err_cm, 1),
                "in_basin": int(err_cm <= 15.0),
                "success": int(succ),
                "steps": int(steps),
            })
            recs.append(m)
            print(
                f"[Exp19A pi0.5 T{tid} err={err_cm:4.1f}cm] succ={succ} | "
                f"C_view={m['c_view_equiv']:.3f} | TgtProg={m['target_cov_progress']:.3f} | "
                f"Cos={m['map_policy_cos']:.3f} | sv_var={m['sv_var']:.2e}",
                flush=True,
            )
        env.close()

    y_basin = np.array([r["in_basin"] for r in recs])
    y_succ = np.array([r["success"] for r in recs])

    def zscore(arr):
        a_np = np.asarray(arr, dtype=np.float64)
        return (a_np - a_np.mean()) / (a_np.std() + 1e-8)

    # Zero-training Affordance-Conditioned Reachability = z(C_view) + z(Target Coverage)
    aff_reach = zscore([r["c_view_equiv"] for r in recs]) + zscore([r["neg_target_min_dist"] for r in recs])

    metric_map = {
        "single_view_chunk_var": [r["neg_sv_var"] for r in recs],
        "map_policy_cos": [r["map_policy_cos"] for r in recs],
        "cross_view_contact_equiv": [r["c_view_equiv"] for r in recs],
        "policy_response_stability": [r["policy_response_stability"] for r in recs],
        "target_3d_coverage_prog": [r["target_cov_progress"] for r in recs],
        "target_3d_min_dist": [r["neg_target_min_dist"] for r in recs],
        "affordance_reachability_0train": aff_reach.tolist(),
    }

    auc_basin = {k: round(roc_auc_manual(y_basin, v), 4) for k, v in metric_map.items()}
    auc_succ = {k: round(roc_auc_manual(y_succ, v), 4) for k, v in metric_map.items()}

    out = {
        "policy": "pi05_libero",
        "n_episodes": len(recs),
        "n_success": int(y_succ.sum()),
        "elapsed_sec": round(time.time() - t0, 1),
        "auc_in_basin": auc_basin,
        "auc_task_success": auc_succ,
        "records": recs,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== EXP 19A (OpenPI pi0.5, LIBERO-Spatial) ZERO-TRAINING AUROC ===", flush=True)
    print(json.dumps({k: v for k, v in out.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
