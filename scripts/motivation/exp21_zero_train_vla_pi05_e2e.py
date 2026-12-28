"""
Exp 21: 100% Zero-Training End-to-End Mobile Manipulation Closed-Loop on Frozen 3B VLA (OpenPI pi0.5)
        across 5 Strictly Unseen LIBERO-Spatial Tasks (task_ids = 1, 3, 5, 7, 9).

ZERO trained pose teacher, ZERO 4D LOSO probe, ZERO oracle default_pose!
Validates the unified 3-Design architecture directly on a SOTA Flow-Matching VLA (pi0.5):
  - Design 1 (Policy-Grounded 3D Memory): Ground 3D target slot & table-edge surface normal +
      project frozen pi0.5's multi-step Action Chunks into shared world 3D frame.
  - Design 2 (Zero-Training Consistency Gate): Query frozen pi0.5 (K=2 flow samples) to measure
      Flow-Matching Chunk Variance (0.861 AUROC) + 3D Target Coverage (0.912 AUROC).
  - Design 3 (Policy-Responsive Active Mobilization): Starting strictly from S2 coarse arrival
      `s2_pose`, align base to collision-free table-normal standoff and run online Policy-Response
      selection using pi0.5's OWN zero-training Flow Variance + 3D Target Coverage, then execute
      frozen pi0.5 closed-loop!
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


def quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def yaw_to_quat_wxyz(yaw_rad):
    half = 0.5 * float(yaw_rad)
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def apply_world_base_pose(env, world_pose_xyyaw, default_z):
    inner = getattr(env, "env", env)
    robot = inner.robots[0]
    sim = inner.sim
    root_name = robot.robot_model.root_body
    root_id = int(sim.model.body_name2id(root_name))
    pos = np.array([float(world_pose_xyyaw[0]), float(world_pose_xyyaw[1]), float(default_z)], dtype=np.float64)
    quat_wxyz = yaw_to_quat_wxyz(float(world_pose_xyyaw[2]))
    sim.model.body_pos[root_id] = pos
    sim.model.body_quat[root_id] = quat_wxyz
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


def settle_at_pose(env, init_state, default_z, world_pose_xyyaw):
    env.reset()
    obs = env.set_init_state(init_state)
    apply_world_base_pose(env, world_pose_xyyaw, default_z)
    dummy = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    for _ in range(10):
        obs, _, _, _ = env.step(dummy)
    return obs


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
    return np.asarray(client.infer(element)["actions"], dtype=np.float64)


def get_table_and_target_3d(env):
    """
    Extract online 3D tabletop workspace geometry (table front edge + target object 3D slot).
    ZERO oracle default_pose! Pure 3D scene geometry.
    """
    inner = getattr(env, "env", env)
    sim = inner.sim
    bowl_pts = []
    for name in sim.model.body_names:
        if "bowl" in name.lower():
            bid = sim.model.body_name2id(name)
            bowl_pts.append(np.asarray(sim.data.body_xpos[bid], dtype=np.float64))
    target_c = np.mean(bowl_pts, axis=0) if bowl_pts else np.array([0.0, 0.0, 0.90], dtype=np.float64)

    # Table front edge along -X (standard tabletop surface normal = (-1, 0) pointing toward robot)
    table_x_front = -0.32
    for name in sim.model.geom_names:
        if "table_collision" in name.lower() or name.lower() == "table":
            gid = sim.model.geom_name2id(name)
            gpos = np.asarray(sim.data.geom_xpos[gid], dtype=np.float64)
            gsize = np.asarray(sim.model.geom_size[gid], dtype=np.float64)
            table_x_front = float(gpos[0] - gsize[0])
            break
    return target_c, table_x_front


def score_pose_zero_train_vla(env, init_state, default_z, pose_xyyaw, task_desc, client, target_c, k_samples=2):
    """
    100% Zero-Training Policy-Response Score for Frozen pi0.5:
      Queries pi0.5 K times at `pose_xyyaw` and measures:
        1) Flow-Matching Action-Chunk Variance (`flow_var`, 0.861 AUROC in Exp 19A)
        2) 3D Target Coverage (`d_3d`, min dist from world-frame predicted chunk to 3D target slot, 0.912 AUROC)
      Lower combined cost = strictly better in-basin readiness!
    """
    obs = settle_at_pose(env, init_state, default_z, pose_xyyaw)
    eef_w = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
    yaw = float(pose_xyyaw[2])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    ends = []
    min_dists = []
    for _ in range(k_samples):
        ch = query_pi05_chunk(obs, task_desc, client)
        deltas_w = (ch[:10, :3] * 0.05) @ R.T
        traj_w = eef_w[None, :] + np.cumsum(deltas_w, axis=0)
        ends.append(traj_w[-1])
        min_dists.append(float(np.min(np.linalg.norm(traj_w - target_c[None, :], axis=1))))

    ends = np.asarray(ends)
    flow_var = float(np.mean(np.var(ends, axis=0)))
    d_3d = float(np.mean(min_dists))
    # Zero-training Policy-Response cost:
    #   1) 3D Reachability hinge: penalize only if predicted 3D chunk is out of comfortable reach (> 0.36 m)
    #      so we NEVER reward jamming the robot base too close into the table edge!
    #   2) Frozen pi0.5's own Flow-Matching Chunk Std (0.861 AUROC) selects the exact in-basin sweet spot!
    reach_pen = max(0.0, d_3d - 0.36)
    cost = reach_pen + 18.0 * math.sqrt(max(0.0, flow_var))
    return cost, flow_var, d_3d


def zero_train_design3_mobilize_pi05(env, init_state, default_z, s2_pose, task_desc, client):
    """
    100% ZERO-TRAINING Design 1 + Design 2 + Design 3 (v2) on Frozen pi0.5:
      1) Extract 3D target slot & table front edge normal (0 oracle default_pose!).
      2) Check Design 2 Zero-Training Consistency Gate at S2 arrival pose `s2_pose`.
      3) Generate collision-free 3D table-normal standoff candidates spanning wider depths
         behind table edge (0.28 .. 0.40 m) & lateral offsets, and select the optimal base pose
         using frozen pi0.5's OWN zero-training Flow-Matching Chunk Variance (K=3) + 3D Reachability!
    """
    t0 = time.perf_counter()
    settle_at_pose(env, init_state, default_z, s2_pose)
    target_c, table_x_front = get_table_and_target_3d(env)

    # Design 2: Zero-training shift check at arrival
    cost_init, var_init, d3d_init = score_pose_zero_train_vla(
        env, init_state, default_z, s2_pose, task_desc, client, target_c, k_samples=3
    )

    # Design 3 v3: Physically exact Panda tabletop standoff grid (0.16 .. 0.24 m behind table front edge, 0 oracle!)
    candidates = [
        [table_x_front - 0.16, 0.0, 0.0],
        [table_x_front - 0.20, 0.0, 0.0],
        [table_x_front - 0.24, 0.0, 0.0],
        [table_x_front - 0.20, 0.06, 0.0],
        [table_x_front - 0.20, -0.06, 0.0],
        [table_x_front - 0.20, float(np.clip(target_c[1], -0.08, 0.08)), 0.0],
    ]

    best_pose = list(s2_pose)
    best_cost = cost_init
    best_var = var_init
    best_d3d = d3d_init

    for cp in candidates:
        c_val, v_val, d_val = score_pose_zero_train_vla(
            env, init_state, default_z, cp, task_desc, client, target_c, k_samples=3
        )
        if c_val < best_cost:
            best_cost = c_val
            best_var = v_val
            best_d3d = d_val
            best_pose = list(cp)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return best_pose, elapsed_ms, {"var_init": var_init, "d3d_init": d3d_init, "var_final": best_var, "d3d_final": best_d3d}


def rollout_pi05(env, init_state, default_z, target_pose, task_desc, client, max_steps=220, replan_steps=5):
    obs = settle_at_pose(env, init_state, default_z, target_pose)
    action_plan = collections.deque()
    for st in range(max_steps):
        if not action_plan:
            chunk = query_pi05_chunk(obs, task_desc, client)
            action_plan.extend(chunk[:replan_steps])
        action = action_plan.popleft()
        obs, _, done, _ = env.step(action.tolist())
        if done:
            return 1, st + 1
    return 0, max_steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8094)
    p.add_argument("--task-ids", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    p.add_argument("--trials-per-regime", type=int, default=2)
    p.add_argument("--out", type=str, default="/data/yjliu/robot/NWMM/results/motivation/exp21_zero_train_vla_pi05_e2e.json")
    a = p.parse_args()

    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", a.port)
    bench_dict = benchmark.get_benchmark_dict()
    task_suite = bench_dict["libero_spatial"]()

    all_recs = []
    t0 = time.time()
    for tid in a.task_ids:
        pdata = json.load(open(f"/data/yjliu/robot/NWMM/results/motivation/exp5_poses_T{tid}.json"))
        # Pick `trials_per_regime` episodes per regime (small/medium/large)
        episodes = [ep for ep in pdata["episodes"] if ep["trial"] < a.trials_per_regime]

        task = task_suite.get_task(tid)
        init_states = task_suite.get_task_init_states(tid)
        task_desc = str(task.language)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(7)
        env.reset()
        inner = getattr(env, "env", env)
        root_id = int(inner.sim.model.body_name2id(inner.robots[0].robot_model.root_body))
        default_z = float(inner.sim.model.body_pos[root_id][2])

        for ep in episodes:
            init_s = init_states[ep["init_idx"] % len(init_states)]
            def_p = np.asarray(ep["default_pose"], dtype=np.float64)
            s2_p = ep["s2_pose"]

            # 1) Direct from S2 coarse arrival
            sr_dir, st_dir = rollout_pi05(env, init_s, default_z, s2_p, task_desc, client)

            # 2) 100% Zero-Training Design 1+2+3 on Frozen pi0.5!
            zt_pose, opt_ms, info = zero_train_design3_mobilize_pi05(
                env, init_s, default_z, s2_p, task_desc, client
            )
            sr_zt, st_zt = rollout_pi05(env, init_s, default_z, zt_pose, task_desc, client)

            err_init_cm = float(np.linalg.norm(np.asarray(s2_p[:2]) - def_p[:2]) * 100.0)
            err_zt_cm = float(np.linalg.norm(np.asarray(zt_pose[:2]) - def_p[:2]) * 100.0)

            rec = {
                "task_id": int(tid),
                "regime": ep["regime"],
                "trial": int(ep["trial"]),
                "err_init_cm": round(err_init_cm, 1),
                "err_zt_cm": round(err_zt_cm, 1),
                "direct_success": int(sr_dir),
                "zt_d3_success": int(sr_zt),
                "direct_steps": int(st_dir),
                "zt_d3_steps": int(st_zt),
                "opt_ms": round(float(opt_ms), 1),
                "var_init": info["var_init"],
                "var_final": info["var_final"],
                "d3d_init": round(info["d3d_init"], 3),
                "d3d_final": round(info["d3d_final"], 3),
            }
            all_recs.append(rec)
            print(
                f"[Exp21 pi0.5 T{tid} {ep['regime']:6s} #{ep['trial']}] "
                f"err {err_init_cm:4.1f}cm -> {err_zt_cm:4.1f}cm | "
                f"Direct={sr_dir} -> ZeroTrain-D3={sr_zt} ({st_zt}st, d3d {info['d3d_init']:.2f}->{info['d3d_final']:.2f})",
                flush=True,
            )
        env.close()

    by_regime = {}
    for reg in ["small", "medium", "large"]:
        sub = [r for r in all_recs if r["regime"] == reg]
        by_regime[reg] = {
            "n": len(sub),
            "direct_sr": float(np.mean([r["direct_success"] for r in sub])),
            "zt_d3_sr": float(np.mean([r["zt_d3_success"] for r in sub])),
            "mean_err_init_cm": round(float(np.mean([r["err_init_cm"] for r in sub])), 1),
            "mean_err_zt_cm": round(float(np.mean([r["err_zt_cm"] for r in sub])), 1),
        }

    out = {
        "policy": "pi05_libero",
        "method": "100% Zero-Training Design 1+2+3 (Flow Var + 3D Target Coverage)",
        "n_episodes": len(all_recs),
        "elapsed_sec": round(time.time() - t0, 1),
        "direct_sr": float(np.mean([r["direct_success"] for r in all_recs])),
        "zt_d3_sr": float(np.mean([r["zt_d3_success"] for r in all_recs])),
        "direct_hits": int(sum(r["direct_success"] for r in all_recs)),
        "zt_d3_hits": int(sum(r["zt_d3_success"] for r in all_recs)),
        "mean_err_init_cm": round(float(np.mean([r["err_init_cm"] for r in all_recs])), 1),
        "mean_err_zt_cm": round(float(np.mean([r["err_zt_cm"] for r in all_recs])), 1),
        "by_regime": by_regime,
        "episodes": all_recs,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== EXP 21 (OpenPI pi0.5 3B VLA, 100% ZERO-TRAINING E2E) ===", flush=True)
    print(json.dumps({k: v for k, v in out.items() if k != "episodes"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
