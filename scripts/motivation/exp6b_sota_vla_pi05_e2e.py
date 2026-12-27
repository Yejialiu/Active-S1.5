"""
Exp 6B: SOTA VLA (OpenPI pi0.5, 3B) End-to-End Evaluation on the EXACT SAME 45
Unseen-Task Navigation-Arrival Episodes as Exp 5 (14 GB GAM WAM).

Evaluates:
  - S2_Nav_Direct -> 3B SOTA VLA (pi0.5)
  - S2_Nav + S1.5 (3D-DA3 Closed-Loop Alignment) -> 3B SOTA VLA (pi0.5)
across 5 strictly unseen held-out LIBERO-Spatial tasks (task_ids = 1, 3, 5, 7, 9)
x 3 navigation arrival error regimes (small ~17cm, medium ~30cm, large ~42cm) x 3 trials
= 45 episodes (90 real 3B VLA closed-loop rollouts).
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


def rollout_pi05(env, init_state, default_z, target_pose, task_desc, client, max_steps=220, replan_steps=5):
    env.reset()
    obs = env.set_init_state(init_state)
    apply_world_base_pose(env, target_pose, default_z)

    dummy_act = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    for _ in range(10):
        obs, _, _, _ = env.step(dummy_act)

    action_plan = collections.deque()
    success = False
    steps = 0
    for st in range(max_steps):
        if not action_plan:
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
            chunk = client.infer(element)["actions"]
            action_plan.extend(chunk[:replan_steps])
        action = action_plan.popleft()
        obs, _, done, _ = env.step(action.tolist())
        steps = st + 1
        if done:
            success = True
            break
    return success, steps


def run_eval(port, task_ids, out_path, max_steps=220):
    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
    bench_dict = benchmark.get_benchmark_dict()
    task_suite = bench_dict["libero_spatial"]()

    all_recs = []
    t0 = time.time()
    for tid in task_ids:
        poses_path = f"/data/yjliu/robot/NWMM/results/motivation/exp5_poses_T{tid}.json"
        pdata = json.load(open(poses_path))
        episodes = pdata["episodes"]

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
            s_dir, st_dir = rollout_pi05(env, init_s, default_z, ep["s2_pose"], task_desc, client, max_steps=max_steps)
            s_s15, st_s15 = rollout_pi05(env, init_s, default_z, ep["s15_pose"], task_desc, client, max_steps=max_steps)
            rec = dict(ep)
            rec.update({
                "direct_success": int(s_dir),
                "direct_steps": int(st_dir),
                "s15_success": int(s_s15),
                "s15_steps": int(st_s15),
            })
            all_recs.append(rec)
            print(
                f"[VLA pi0.5 T{tid} | {ep['regime']:6s} #{ep['trial']}] "
                f"err {ep['xy_err_init_cm']:4.1f}cm/{ep['yaw_err_init_deg']:4.1f}° -> "
                f"{ep['xy_err_final_cm']:4.1f}cm/{ep['yaw_err_final_deg']:4.1f}° | "
                f"pi0.5 SR: Direct={int(s_dir)} ({st_dir}st) | S1.5={int(s_s15)} ({st_s15}st)",
                flush=True,
            )
        env.close()

    by_regime = {}
    for reg in ["small", "medium", "large"]:
        sub = [r for r in all_recs if r["regime"] == reg]
        by_regime[reg] = {
            "n": len(sub),
            "direct_sr": float(np.mean([r["direct_success"] for r in sub])),
            "s15_sr": float(np.mean([r["s15_success"] for r in sub])),
            "direct_hits": int(sum(r["direct_success"] for r in sub)),
            "s15_hits": int(sum(r["s15_success"] for r in sub)),
        }

    out = {
        "elapsed_sec": float(time.time() - t0),
        "n": len(all_recs),
        "direct_sr": float(np.mean([r["direct_success"] for r in all_recs])),
        "s15_sr": float(np.mean([r["s15_success"] for r in all_recs])),
        "direct_hits": int(sum(r["direct_success"] for r in all_recs)),
        "s15_hits": int(sum(r["s15_success"] for r in all_recs)),
        "by_regime": by_regime,
        "episodes": all_recs,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"\nDONE pi0.5 VLA in {out['elapsed_sec']:.1f}s | "
        f"Overall Direct={out['direct_sr']*100:.1f}% ({out['direct_hits']}/{out['n']}) -> "
        f"S1.5={out['s15_sr']*100:.1f}% ({out['s15_hits']}/{out['n']})",
        flush=True,
    )
    print("BY REGIME:", json.dumps(by_regime, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8092)
    p.add_argument("--task-ids", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    p.add_argument("--out", type=str, required=True)
    a = p.parse_args()
    run_eval(a.port, a.task_ids, a.out)
