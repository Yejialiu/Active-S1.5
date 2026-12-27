"""
Motivation Exp 1 (VLA Architecture: OpenPI pi0.5) on LIBERO-Spatial:
Evaluates closed-loop task execution success of frozen pi05_libero (VLA)
across 5 LIBERO-Spatial tasks and base pose offsets r in {0, 10, 20, 30, 50} cm.

Uses the exact same MuJoCo robot-root base-pose perturbation mechanism as GAM (WAM)
in NWMM/vendor/Geometric-Action-Model/src/robot/evaluation/rollout_env.py.
"""
import os
import sys
import json
import math
import time
import collections
import argparse
import numpy as np

# Add openpi client & libero paths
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


def run_sweep(port=8091, task_ids=(0, 1, 2, 3, 4), radii_cm=(0, 10, 20, 30, 50), trials=2, max_steps=220, out_path=None):
    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
    bench_dict = benchmark.get_benchmark_dict()
    task_suite = bench_dict["libero_spatial"]()

    records = []
    t_all = time.time()

    for tid in task_ids:
        task = task_suite.get_task(tid)
        init_states = task_suite.get_task_init_states(tid)
        task_desc = str(task.language)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(7)
        env.reset()

        inner = getattr(env, "env", env)
        robot = inner.robots[0]
        sim = inner.sim
        root_id = int(sim.model.body_name2id(robot.robot_model.root_body))
        default_pos = np.asarray(sim.model.body_pos[root_id], dtype=float).copy()
        default_quat = np.asarray(sim.model.body_quat[root_id], dtype=float).copy()

        for r_cm in radii_cm:
            r_m = r_cm / 100.0
            for tr in range(trials):
                env.reset()
                obs = env.set_init_state(init_states[tr % len(init_states)])
                # Apply deterministic offset along backward/lateral directions
                if r_m > 0:
                    ang = np.deg2rad(180.0 + (tr * 35.0 - 17.5))  # back off away from table
                    dx = r_m * np.cos(ang)
                    dy = r_m * np.sin(ang)
                else:
                    dx, dy = 0.0, 0.0
                apply_base_offset(env, default_pos, default_quat, dx, dy)
                # Settle 10 wait steps
                dummy = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
                for _ in range(10):
                    obs, _, _, _ = env.step(dummy)

                action_plan = collections.deque()
                success = False
                steps = 0
                for step in range(max_steps):
                    if not action_plan:
                        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
                        wrist_img = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist_img, 224, 224))
                        state = np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        )
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist_img,
                            "observation/state": state,
                            "prompt": task_desc,
                        }
                        chunk = client.infer(element)["actions"]
                        action_plan.extend(chunk[:5])
                    act = action_plan.popleft()
                    obs, rew, done, info = env.step(act.tolist())
                    steps = step + 1
                    if done:
                        success = True
                        break

                rec = {
                    "policy": "pi05_libero",
                    "architecture": "VLA",
                    "suite": "libero_spatial",
                    "task_id": int(tid),
                    "task": task_desc,
                    "radius_cm": float(r_cm),
                    "dx_m": float(dx),
                    "dy_m": float(dy),
                    "trial": int(tr),
                    "success": bool(success),
                    "steps": int(steps),
                }
                records.append(rec)
                print(
                    f"[VLA pi0.5][task={tid} r={r_cm:2d}cm tr={tr}] succ={int(success)} ({steps}st)",
                    flush=True,
                )
        env.close()

    by_radius = {}
    for r_cm in radii_cm:
        sub = [r for r in records if r["radius_cm"] == float(r_cm)]
        by_radius[str(r_cm)] = {
            "n": len(sub),
            "n_success": sum(int(r["success"]) for r in sub),
            "success_rate": float(np.mean([r["success"] for r in sub])),
        }

    out = {
        "policy": "pi05_libero",
        "architecture": "VLA",
        "suite": "libero_spatial",
        "task_ids": list(task_ids),
        "radii_cm": list(radii_cm),
        "trials_per_condition": trials,
        "elapsed_sec": time.time() - t_all,
        "by_radius_cm": by_radius,
        "records": records,
    }
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[VLA pi0.5] DONE in {out['elapsed_sec']:.1f}s -> {out_path}", flush=True)
    for k, v in by_radius.items():
        print(f"  r={k:>2s}cm: {v['n_success']}/{v['n']} ({v['success_rate']*100:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--out", type=str, default="/data/yjliu/robot/NWMM/results/motivation/exp1_vla_pi05_libero.json")
    args = parser.parse_args()
    run_sweep(port=args.port, out_path=args.out)
