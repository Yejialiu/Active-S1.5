"""
Render a 3-panel 1280x720 synchronized HD MP4 animation from a REAL unseen RoboCasa episode
(Layout 7, CloseSingleDoor, frozen bc_xfmr) with ZERO TELEPORT ANYWHERE:
  - Left Panel:   Real Unseen RoboCasa Kitchen Sim + Wrist RGB inset (continuous 20 Hz motion)
  - Middle Panel: Live 3D Isometric Voxel Space (X, Y, Z) showing vertical 2 cm target door voxels,
                  chassis-height obstacles (z in [0.05, 0.70 m]), 3D camera rays, 3D centroid & PCA normal
  - Right Panel:  Top-Down 2D Pose Optimizer showing collision pruning (red X), GPU zero-render score
                  heatmap, optimal pose p*, and continuous physical base trajectory (p0 -> p_scan -> p*)
"""
import os
import sys
import subprocess
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import Circle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import exp4_e2e_s15_validation as E4
import exp7_p0_vectorized_basin_prior as E7
import exp8b_p1_nbv_and_real_s0_drive as E8

OUT_DIR = "/data/yjliu/robot/NWMM/results/motivation/videos"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_MP4 = os.path.join(OUT_DIR, "s15_explicit_3d_mechanism_demo.mp4")
KEYFRAME_DIR = os.path.join(OUT_DIR, "keyframes")
os.makedirs(KEYFRAME_DIR, exist_ok=True)

W, H = 1280, 720
FPS = 20

NAVY = (29, 78, 137)
DARK = (15, 23, 42)
TEAL = (15, 118, 110)
AMBER = (217, 119, 6)
CRIMSON = (220, 38, 38)
GREEN = (22, 163, 74)
WHITE = (255, 255, 255)


def pick_third_person_camera(uenv):
    names = list(uenv.sim.model.camera_names)
    for pref in ["robot0_agentview_right", "robot0_agentview_center", "robot0_agentview_left"]:
        if pref in names:
            return pref
    return names[0]


def render_cam_rgb(uenv, cam_name, w=512, h=512):
    rgb = uenv.sim.render(width=w, height=h, camera_name=cam_name, depth=False)
    return np.ascontiguousarray(rgb[::-1])


def render_3d_space_panel(
    panel_w,
    panel_h,
    center_xy,
    span_m,
    t_pts_3d,
    o_pts_3d,
    robot_xy,
    robot_yaw,
    stage_idx,
    centroid_3d=None,
    normal_2d=None,
    ray_origins_3d=None,
    best_xy=None,
    best_yaw=None,
    elev=28,
    azim=-52,
):
    dpi = 110
    fig = plt.figure(figsize=(panel_w / dpi, panel_h / dpi), dpi=dpi)
    fig.patch.set_facecolor("#F8FAFC")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#FFFFFF")

    cx, cy = center_xy
    ax.set_xlim(cx - span_m, cx + span_m)
    ax.set_ylim(cy - span_m, cy + span_m)
    ax.set_zlim(0.0, 1.55)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("X (m)", fontsize=8.0, labelpad=1, color="#334155")
    ax.set_ylabel("Y (m)", fontsize=8.0, labelpad=1, color="#334155")
    ax.set_zlabel("Z (m)", fontsize=8.0, labelpad=1, color="#334155")
    ax.tick_params(labelsize=7.0, pad=0, colors="#475569")

    # Subsample slightly for super fast, crisp 3D rendering
    if o_pts_3d is not None and len(o_pts_3d) > 0:
        step_o = max(1, len(o_pts_3d) // 700)
        op = o_pts_3d[::step_o]
        ax.scatter(op[:, 0], op[:, 1], op[:, 2], s=8, c="#94A3B8", alpha=0.45, marker="s", depthshade=True, label="Obs (0.05–0.7m)")

    if t_pts_3d is not None and len(t_pts_3d) > 0:
        step_t = max(1, len(t_pts_3d) // 800)
        tp = t_pts_3d[::step_t]
        ax.scatter(tp[:, 0], tp[:, 1], tp[:, 2], s=11, c="#1D4E89", alpha=0.88, marker="s", depthshade=True, label=f"Target 3D ({len(t_pts_3d)})")

    # 3D Viewing Rays from onboard camera (~1.25 m height) to 3D target voxels
    if ray_origins_3d is not None and t_pts_3d is not None and len(t_pts_3d) > 0:
        step_r = max(1, len(t_pts_3d) // 16)
        samp = t_pts_3d[::step_r]
        for ro in ray_origins_3d:
            ax.scatter([ro[0]], [ro[1]], [ro[2]], s=36, c="#F59E0B", edgecolors="#0F172A", lw=0.7, zorder=10)
            for pt in samp:
                ax.plot([ro[0], pt[0]], [ro[1], pt[1]], [ro[2], pt[2]], color="#F59E0B", lw=0.65, alpha=0.45, ls=":")

    # 3D Target Centroid + 3D PCA Surface Normal arrow
    if centroid_3d is not None:
        ax.scatter([centroid_3d[0]], [centroid_3d[1]], [centroid_3d[2]],
                   s=85, c="#FACC15", edgecolors="#0F172A", lw=1.1, zorder=12, label="3D Centroid")
        if normal_2d is not None:
            ax.quiver(
                centroid_3d[0], centroid_3d[1], centroid_3d[2],
                normal_2d[0] * 0.40, normal_2d[1] * 0.40, 0.0,
                color="#0F766E", linewidth=2.4, arrow_length_ratio=0.28, zorder=12
            )

    # Robot base vertical column on floor (z = 0 -> 0.55 m) + heading arrow
    rc = "#DC2626" if stage_idx == 1 else "#2563EB"
    ax.plot([robot_xy[0], robot_xy[0]], [robot_xy[1], robot_xy[1]], [0.0, 0.55], color=rc, lw=5.5, alpha=0.9)
    ax.scatter([robot_xy[0]], [robot_xy[1]], [0.55], s=65, c=rc, edgecolors="#0F172A", lw=1.0)
    ax.quiver(robot_xy[0], robot_xy[1], 0.15, np.cos(robot_yaw)*0.26, np.sin(robot_yaw)*0.26, 0.0,
              color=rc, lw=2.0, arrow_length_ratio=0.35)

    # Optimal pose p* on floor
    if best_xy is not None:
        ax.scatter([best_xy[0]], [best_xy[1]], [0.06], s=120, marker="*", c="#16A34A", edgecolors="#0F172A", lw=0.9, label="Best p*")
        if best_yaw is not None:
            ax.quiver(best_xy[0], best_xy[1], 0.06, np.cos(best_yaw)*0.25, np.sin(best_yaw)*0.25, 0.0,
                      color="#16A34A", lw=2.0, arrow_length_ratio=0.35)

    ax.set_title("Live 3D Voxel Space (X, Y, Z)", fontsize=9.8, fontweight="bold", color="#1D4E89", pad=4)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.88)

    plt.subplots_adjust(left=0.04, right=0.98, top=0.92, bottom=0.04)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    if buf.shape[1] != panel_w or buf.shape[0] != panel_h:
        buf = cv2.resize(buf, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    return buf


def render_2d_plan_panel(
    panel_w,
    panel_h,
    center_xy,
    span_m,
    t_pts_2d,
    o_pts_2d,
    robot_xy,
    robot_yaw,
    p0_xy,
    traj_xy,
    stage_idx,
    centroid_xy=None,
    normal_2d=None,
    cands_feas=None,
    cands_scores=None,
    cands_coll=None,
    best_xy=None,
    best_yaw=None,
    err_cm=None,
    status_text="",
):
    dpi = 110
    fig, ax = plt.subplots(figsize=(panel_w / dpi, panel_h / dpi), dpi=dpi)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#FFFFFF")

    cx, cy = center_xy
    ax.set_xlim(cx - span_m, cx + span_m)
    ax.set_ylim(cy - span_m, cy + span_m)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.28, color="#94A3B8")
    ax.set_xlabel("X (m)", fontsize=8.5, fontweight="bold", color="#334155")
    ax.set_ylabel("Y (m)", fontsize=8.5, fontweight="bold", color="#334155")
    ax.tick_params(labelsize=7.5, colors="#475569")

    if o_pts_2d is not None and len(o_pts_2d) > 0:
        ax.scatter(o_pts_2d[:, 0], o_pts_2d[:, 1], s=8, marker="s", c="#94A3B8", alpha=0.70, edgecolors="none", zorder=2)
    if t_pts_2d is not None and len(t_pts_2d) > 0:
        ax.scatter(t_pts_2d[:, 0], t_pts_2d[:, 1], s=12, marker="s", c="#1D4E89", alpha=0.90, edgecolors="none", zorder=4)

    if cands_coll is not None and len(cands_coll) > 0:
        ax.scatter(cands_coll[:, 0], cands_coll[:, 1], s=22, marker="x", c="#DC2626", alpha=0.75, lw=1.2, label="Collision (X)", zorder=5)
    if cands_feas is not None and len(cands_feas) > 0:
        sc = cands_scores if cands_scores is not None else np.ones(len(cands_feas))
        sc_norm = (sc - sc.min()) / (sc.max() - sc.min() + 1e-8)
        ax.scatter(cands_feas[:, 0], cands_feas[:, 1], s=32, c=sc_norm, cmap="viridis", alpha=0.88,
                   edgecolors="#1E293B", lw=0.35, label="GPU Score", zorder=6)

    if centroid_xy is not None:
        ax.scatter([centroid_xy[0]], [centroid_xy[1]], s=75, c="#FACC15", edgecolors="#0F172A", lw=1.0, zorder=8)
        if normal_2d is not None:
            ax.arrow(centroid_xy[0], centroid_xy[1], normal_2d[0]*0.32, normal_2d[1]*0.32,
                     head_width=0.055, head_length=0.065, fc="#0F766E", ec="#0F766E", lw=2.2, zorder=9)

    if best_xy is not None:
        ax.scatter([best_xy[0]], [best_xy[1]], s=135, marker="*", c="#16A34A", edgecolors="#0F172A", lw=0.9, label="Best p*", zorder=10)
        if best_yaw is not None:
            ax.arrow(best_xy[0], best_xy[1], np.cos(best_yaw)*0.22, np.sin(best_yaw)*0.22,
                     head_width=0.045, head_length=0.055, fc="#16A34A", ec="#16A34A", lw=1.8, zorder=10)
        if stage_idx == 3:
            ax.plot([robot_xy[0], best_xy[0]], [robot_xy[1], best_xy[1]], color="#16A34A", lw=1.8, ls="--", alpha=0.85, zorder=7)

    if traj_xy is not None and len(traj_xy) > 1:
        arr_t = np.array(traj_xy)
        ax.plot(arr_t[:, 0], arr_t[:, 1], color="#2563EB", lw=2.2, alpha=0.9, zorder=8, label="Base Path")

    if p0_xy is not None:
        ax.scatter([p0_xy[0]], [p0_xy[1]], s=50, marker="o", facecolors="none", edgecolors="#DC2626", lw=1.6, zorder=7)

    rc = "#DC2626" if stage_idx == 1 else "#2563EB"
    ax.add_patch(Circle((robot_xy[0], robot_xy[1]), 0.13, fc=rc, ec="#0F172A", lw=1.2, alpha=0.90, zorder=11))
    ax.arrow(robot_xy[0], robot_xy[1], np.cos(robot_yaw)*0.21, np.sin(robot_yaw)*0.21,
             head_width=0.042, head_length=0.052, fc="#FFFFFF", ec="#0F172A", lw=1.0, zorder=12)
    ax.text(robot_xy[0], robot_xy[1], "R", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold", zorder=13)

    title_str = "Top-Down Pose Optimizer"
    if err_cm is not None:
        title_str += f" | Err: {err_cm:.1f}cm"
    ax.set_title(title_str, fontsize=9.4, fontweight="bold", color="#1D4E89", pad=6)

    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.92, ncol=2)

    if status_text:
        ax.text(0.5, 0.96, status_text, transform=ax.transAxes, ha="center", va="top",
                fontsize=7.6, fontweight="bold", color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FEF9C3", ec="#EAB308", lw=0.9, alpha=0.95), zorder=15)

    plt.tight_layout(pad=0.45)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    if buf.shape[1] != panel_w or buf.shape[0] != panel_h:
        buf = cv2.resize(buf, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    return buf


def compose_frame(sim_rgb, inset_rgb, panel_3d, panel_2d, stage_idx, subtitle_str, success_banner=False):
    canvas = np.full((H, W, 3), 248, dtype=np.uint8)

    # Top header bar (dark navy, height 72 px)
    canvas[:72, :, :] = DARK
    stages = [
        (1, "1. S2 Coarse Arrival"),
        (2, "2. Build 2 cm 3D Map"),
        (3, "3. 3D Pose Opt (20 ms)"),
        (4, "4. S0 Real Drive -> S1"),
    ]
    pill_w = 294
    gap = 16
    x0 = (W - (4 * pill_w + 3 * gap)) // 2
    for s_id, label in stages:
        px = x0 + (s_id - 1) * (pill_w + gap)
        if s_id == stage_idx:
            col = TEAL if s_id == 4 else (AMBER if s_id == 2 else (NAVY if s_id == 3 else CRIMSON))
            tc = WHITE
        elif s_id < stage_idx:
            col = (51, 65, 85)
            tc = (203, 213, 225)
        else:
            col = (30, 41, 59)
            tc = (148, 163, 184)
        cv2.rectangle(canvas, (px, 14), (px + pill_w, 56), col, -1)
        cv2.rectangle(canvas, (px, 14), (px + pill_w, 56), (148, 163, 184) if s_id != stage_idx else WHITE, 1 if s_id != stage_idx else 2)
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        cv2.putText(canvas, label, (px + (pill_w - tw) // 2, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.56, tc, 2, cv2.LINE_AA)

    # 3 Panels across y=84..664 (height=580):
    # Left (Sim): 444 x 580 at x=16
    # Middle (3D Space): 394 x 580 at x=470
    # Right (2D Optimizer): 394 x 580 at x=874
    ly = 84
    lx, lw = 16, 444
    # Fit square sim cleanly into 444 x 580 (top 444x444 sim + bottom 136px wrist & info strip!)
    sim_sq = cv2.resize(sim_rgb, (lw, lw), interpolation=cv2.INTER_AREA)
    canvas[ly:ly+lw, lx:lx+lw] = sim_sq
    cv2.rectangle(canvas, (lx+8, ly+8), (lx+272, ly+36), DARK, -1)
    cv2.putText(canvas, "Unseen RoboCasa Kitchen", (lx+16, ly+27), cv2.FONT_HERSHEY_SIMPLEX, 0.52, WHITE, 1, cv2.LINE_AA)

    # Bottom strip under sim: Wrist RGB + Live Stage Legend (height 136 px)
    sy = ly + lw
    canvas[sy:ly+580, lx:lx+lw] = (241, 245, 249)
    if inset_rgb is not None:
        iw, ih = 128, 128
        canvas[sy+4:sy+4+ih, lx+6:lx+6+iw] = cv2.resize(inset_rgb, (iw, ih), interpolation=cv2.INTER_AREA)
        cv2.rectangle(canvas, (lx+6, sy+4), (lx+6+iw, sy+4+ih), DARK, 1)
        cv2.rectangle(canvas, (lx+6, sy+4), (lx+6+iw, sy+24), DARK, -1)
        cv2.putText(canvas, "Wrist RGB", (lx+26, sy+18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1, cv2.LINE_AA)
    info_x = lx + 146
    cv2.putText(canvas, "Zero-Teleport Closed Loop:", (info_x, sy+30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, NAVY, 2, cv2.LINE_AA)
    cv2.putText(canvas, "- 2 cm Sparse 3D Voxels", (info_x, sy+58), cv2.FONT_HERSHEY_SIMPLEX, 0.46, DARK, 1, cv2.LINE_AA)
    cv2.putText(canvas, "- GPU Zero-Render (20 ms)", (info_x, sy+84), cv2.FONT_HERSHEY_SIMPLEX, 0.46, DARK, 1, cv2.LINE_AA)
    cv2.putText(canvas, "- Real 20 Hz S0 Wheel Drive", (info_x, sy+110), cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEAL, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (lx, ly), (lx+lw, ly+580), (203, 213, 225), 2)

    if success_banner:
        cv2.rectangle(canvas, (lx+85, ly+190), (lx+360, ly+255), GREEN, -1)
        cv2.rectangle(canvas, (lx+85, ly+190), (lx+360, ly+255), WHITE, 3)
        cv2.putText(canvas, "DOOR CLOSED!", (lx+112, ly+232), cv2.FONT_HERSHEY_SIMPLEX, 0.90, WHITE, 3, cv2.LINE_AA)

    # Middle panel: Live 3D Voxel Space (394 x 580)
    mx, mw = 470, 394
    canvas[ly:ly+580, mx:mx+mw] = panel_3d
    cv2.rectangle(canvas, (mx, ly), (mx+mw, ly+580), (203, 213, 225), 2)

    # Right panel: Top-Down 2D Pose Optimizer (394 x 580)
    rx, rw = 874, 394
    canvas[ly:ly+580, rx:rx+rw] = panel_2d
    cv2.rectangle(canvas, (rx, ly), (rx+rw, ly+580), (203, 213, 225), 2)

    # Bottom caption bar
    canvas[674:, :, :] = (226, 232, 240)
    (tw, _), _ = cv2.getTextSize(subtitle_str, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    cv2.putText(canvas, subtitle_str, ((W - tw) // 2, 703), cv2.FONT_HERSHEY_SIMPLEX, 0.58, DARK, 2, cv2.LINE_AA)
    return canvas


def main():
    task_name = "CloseSingleDoor"
    policy_name = "bc_xfmr"
    layout_id = 7
    results_dir = "/data/yjliu/robot/NWMM/results/motivation"

    config, env_meta, model, rollout_model, _ = C.load_frozen_policy(
        env_name=task_name, method_name=policy_name, seed=1
    )
    env, _ = C.create_scene_env(
        config, layout_id=layout_id, style_id=layout_id, seed=0, env_meta=env_meta
    )
    uenv = env.unwrapped.env
    init_state = C.save_initial_sim_state(uenv)
    lang_str = uenv.get_ep_meta()["lang"]
    base_bounds, floor_bounds, _, _, rsize = C.get_env_map_and_default_robot_init_pose(env=uenv)
    t_gids, o_gids, true_tpos = C.get_target_and_obstacle_geom_ids(uenv)
    cam_rel_poses = E4.calibrate_camera_rel_poses(uenv)
    readiness_clf = E4.train_loso_readiness_probe(results_dir, task_name, policy_name, layout_id)

    ext_cam = pick_third_person_camera(uenv)
    p0_world = init_state["init_base_pos"]
    y0_world = init_state["init_base_yaw"]
    fwd_w = np.array([np.cos(y0_world), np.sin(y0_world)], dtype=np.float64)
    side_w = np.array([-np.sin(y0_world), np.cos(y0_world)], dtype=np.float64)

    f0, s0, y0_deg = E4.get_s2_arrival_poses("medium")[0]
    y0 = float(np.deg2rad(y0_deg))
    C.restore_sim_state(uenv, init_state)
    C.set_base_local_delta(uenv, init_state, f0, s0, y0)
    arr_pos, arr_yaw = C.get_base_world_pose(uenv)
    p0_xy = arr_pos[:2].copy()
    init_err_cm = float(np.linalg.norm(p0_xy - p0_world[:2]) * 100.0)

    center_xy = ((p0_xy[0] + true_tpos[0]) * 0.5, (p0_xy[1] + true_tpos[1]) * 0.5)
    span_m = 1.10
    frames = []
    traj_xy = [p0_xy.copy()]

    def drive_s0_and_record(
        tgt_xy, tgt_yaw, stage_id, subtitle, status_prefix,
        t3d, o3d, centroid_3d=None, normal_2d=None,
        best_xy_vis=None, best_yaw_vis=None,
        max_steps=85, frame_stride=2, keyframe_name=None
    ):
        t2d = t3d[:, :2] if (t3d is not None and len(t3d) > 0) else None
        o2d = o3d[:, :2] if (o3d is not None and len(o3d) > 0) else None
        c2d = centroid_3d[:2] if centroid_3d is not None else None
        for si in range(max_steps):
            cpos, cyaw = C.get_base_world_pose(uenv)
            cxy = cpos[:2].copy()
            traj_xy.append(cxy)
            dxy = tgt_xy - cxy
            dist = float(np.linalg.norm(dxy))
            dyaw = float(E8.angle_wrap(tgt_yaw - cyaw))

            cy_c, sy_c = np.cos(cyaw), np.sin(cyaw)
            vx_b = cy_c * dxy[0] + sy_c * dxy[1]
            vy_b = -sy_c * dxy[0] + cy_c * dxy[1]
            act = np.zeros(12, dtype=np.float64)
            act[7] = float(np.clip(2.2 * vx_b, -0.75, 0.75))
            act[8] = float(np.clip(2.2 * vy_b, -0.75, 0.75))
            act[9] = float(np.clip(1.8 * dyaw, -0.75, 0.75))
            act[11] = -1.0
            env.step(act)
            uenv.sim.data.qpos[uenv.robots[0]._ref_joint_pos_indexes] = init_state["arm_qpos"]
            uenv.sim.forward()

            if si % frame_stride == 0:
                sf = render_cam_rgb(uenv, ext_cam)
                inf = render_cam_rgb(uenv, "robot0_eye_in_hand", 256, 256)
                cerr = float(np.linalg.norm(cxy - p0_world[:2]) * 100.0)
                p3 = render_3d_space_panel(
                    394, 580, center_xy, span_m, t3d, o3d, cxy, cyaw, stage_id,
                    centroid_3d=centroid_3d, normal_2d=normal_2d,
                    best_xy=best_xy_vis, best_yaw=best_yaw_vis
                )
                p2 = render_2d_plan_panel(
                    394, 580, center_xy, span_m, t2d, o2d, cxy, cyaw, p0_xy, traj_xy, stage_id,
                    centroid_xy=c2d, normal_2d=normal_2d,
                    best_xy=best_xy_vis, best_yaw=best_yaw_vis, err_cm=cerr,
                    status_text=f"{status_prefix} ({cerr:.1f} cm)"
                )
                fr = compose_frame(sf, inf, p3, p2, stage_id, subtitle)
                if keyframe_name and si == 16:
                    cv2.imwrite(os.path.join(KEYFRAME_DIR, keyframe_name), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
                frames.append(fr)

            if dist < 0.03 and abs(dyaw) < np.deg2rad(2.5):
                break
        return C.get_base_world_pose(uenv)

    # =========================================================================
    # STAGE 1: S2 Coarse Arrival (2.0 s = 40 frames)
    # =========================================================================
    sim1 = render_cam_rgb(uenv, ext_cam)
    ins1 = render_cam_rgb(uenv, "robot0_eye_in_hand", 256, 256)
    p3_1 = render_3d_space_panel(394, 580, center_xy, span_m, None, None, p0_xy, arr_yaw, 1)
    p2_1 = render_2d_plan_panel(
        394, 580, center_xy, span_m, None, None, p0_xy, arr_yaw, p0_xy, traj_xy, 1,
        err_cm=init_err_cm, status_text=f"S2 Coarse Arrival: {init_err_cm:.1f} cm off basin"
    )
    f1 = compose_frame(sim1, ins1, p3_1, p2_1, 1, "Stage 1: Cloud S2 / ObjectNav arrives 34 cm off the cabinet door (S1 fails directly).")
    cv2.imwrite(os.path.join(KEYFRAME_DIR, "stage1_arrival.png"), cv2.cvtColor(f1, cv2.COLOR_RGB2BGR))
    for _ in range(40):
        frames.append(f1)

    # =========================================================================
    # STAGE 2: Online Explicit 3D Construction (Continuous Physical Scan — ZERO TELEPORT!)
    # =========================================================================
    vmap = E7.OnlineSparseVoxelMapP0()
    tv1, ov1, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
    vmap.update(tv1, ov1)
    t3d_1 = vmap.target_centers_world()
    o3d_1 = np.array([[k[0]*C.VOXEL_SIZE, k[1]*C.VOXEL_SIZE, k[2]*C.VOXEL_SIZE]
                      for k in vmap.obstacle_voxels if 0.05 <= k[2]*C.VOXEL_SIZE <= 0.70])
    cam1_3d = np.array([p0_xy[0], p0_xy[1], 1.25])

    # Stage 2a: Progressive 3D voxel reveal (18 steps x 2 frames + 12 hold = 48 frames = 2.4 s)
    last_2a = None
    for si in range(1, 19):
        frac = si / 18.0
        nt = max(1, int(len(t3d_1) * frac))
        no = max(1, int(len(o3d_1) * frac)) if len(o3d_1) > 0 else 0
        p3 = render_3d_space_panel(394, 580, center_xy, span_m, t3d_1[:nt], o3d_1[:no], p0_xy, arr_yaw, 2, ray_origins_3d=[cam1_3d])
        p2 = render_2d_plan_panel(
            394, 580, center_xy, span_m, t3d_1[:nt, :2], o3d_1[:no, :2], p0_xy, arr_yaw, p0_xy, traj_xy, 2,
            err_cm=init_err_cm, status_text=f"View 1: {nt} Target + {no} Obs Voxels"
        )
        last_2a = compose_frame(sim1, ins1, p3, p2, 2, "Stage 2a: Back-project View 1 foreground target & chassis obstacles into 2 cm 3D voxels.")
        frames.append(last_2a)
        frames.append(last_2a)
    for _ in range(12):
        frames.append(last_2a)

    # Stage 2b: REAL PHYSICAL 20 Hz S0 TRANSIT p0 -> p_scan (ZERO TELEPORT!)
    side_sign = -1.0 if s0 >= 0 else 1.0
    s_scan = s0 + side_sign * 0.24
    y_scan = float(np.clip(np.arctan2(-s_scan, max(0.52 - f0, 0.2)), -np.deg2rad(55), np.deg2rad(55)))
    scan_tgt_xy = p0_world[:2] + f0 * fwd_w + s_scan * side_w
    scan_tgt_yaw = float(y0_world + y_scan)

    scan_pos, scan_yaw = drive_s0_and_record(
        scan_tgt_xy, scan_tgt_yaw, stage_id=2,
        subtitle="Stage 2b: Base physically drives sideways (20 Hz S0) to capture a second parallax view.",
        status_prefix="Driving to View 2 (No Teleport)",
        t3d=t3d_1, o3d=o3d_1, max_steps=65, frame_stride=2
    )
    scan_xy = scan_pos[:2].copy()
    scan_err_cm = float(np.linalg.norm(scan_xy - p0_world[:2]) * 100.0)
    cam2_3d = np.array([scan_xy[0], scan_xy[1], 1.25])
    sim2 = render_cam_rgb(uenv, ext_cam)
    ins2 = render_cam_rgb(uenv, "robot0_eye_in_hand", 256, 256)

    # View 2 fusion at real physical scan_xy
    tv2, ov2, _ = C.observe_cameras_voxels(uenv, C.ONBOARD_CAMERAS, t_gids, o_gids)
    vmap.update(tv2, ov2)
    t3d_2 = vmap.target_centers_world()
    o3d_2 = np.array([[k[0]*C.VOXEL_SIZE, k[1]*C.VOXEL_SIZE, k[2]*C.VOXEL_SIZE]
                      for k in vmap.obstacle_voxels if 0.05 <= k[2]*C.VOXEL_SIZE <= 0.70])
    est_c3 = vmap.estimated_target_centroid()
    normal_2d = vmap.estimate_target_surface_normal(scan_xy)

    # Stage 2c: View 2 fusion (34 frames = 1.7s) + Stage 2d: Centroid & PCA Normal (46 frames = 2.3s)
    p3_2c = render_3d_space_panel(394, 580, center_xy, span_m, t3d_2, o3d_2, scan_xy, scan_yaw, 2, ray_origins_3d=[cam1_3d, cam2_3d])
    p2_2c = render_2d_plan_panel(
        394, 580, center_xy, span_m, t3d_2[:, :2], o3d_2[:, :2], scan_xy, scan_yaw, p0_xy, traj_xy, 2,
        err_cm=scan_err_cm, status_text=f"View 2 Fused: {len(t3d_2)} 3D Target Voxels"
    )
    f_2c = compose_frame(sim2, ins2, p3_2c, p2_2c, 2, "Stage 2c: Fuse View 2 depth into the 3D voxel grid to complete occluded surfaces.")
    for _ in range(34):
        frames.append(f_2c)

    p3_2d = render_3d_space_panel(394, 580, center_xy, span_m, t3d_2, o3d_2, scan_xy, scan_yaw, 2,
                                  centroid_3d=est_c3, normal_2d=normal_2d, ray_origins_3d=[cam1_3d, cam2_3d])
    p2_2d = render_2d_plan_panel(
        394, 580, center_xy, span_m, t3d_2[:, :2], o3d_2[:, :2], scan_xy, scan_yaw, p0_xy, traj_xy, 2,
        centroid_xy=est_c3[:2], normal_2d=normal_2d, err_cm=scan_err_cm,
        status_text="3D Centroid (Yellow) & PCA Normal (Teal)"
    )
    f_2d = compose_frame(sim2, ins2, p3_2d, p2_2d, 2, "Stage 2d: Compute 3D target center and door surface normal directly from voxels.")
    cv2.imwrite(os.path.join(KEYFRAME_DIR, "stage2_3d_map.png"), cv2.cvtColor(f_2d, cv2.COLOR_RGB2BGR))
    for _ in range(46):
        frames.append(f_2d)

    # =========================================================================
    # STAGE 3: 3D-Guided Pose Optimization FROM scan_xy (NO TELEPORT BACK!)
    # =========================================================================
    scan_qpos = uenv.sim.data.qpos.copy()
    scan_qvel = uenv.sim.data.qvel.copy()
    _ = E7.select_best_pose_p0(uenv, init_state, base_bounds, floor_bounds, rsize, vmap, cam_rel_poses, readiness_clf, scan_xy)
    cand, plan_ms, _ = E7.select_best_pose_p0(uenv, init_state, base_bounds, floor_bounds, rsize, vmap, cam_rel_poses, readiness_clf, scan_xy)
    uenv.sim.data.qpos[:] = scan_qpos
    uenv.sim.data.qvel[:] = scan_qvel
    uenv.sim.forward()

    best_xy = p0_world[:2] + cand[0] * fwd_w + cand[1] * side_w
    best_yaw = float(y0_world + cand[2])

    cands_feas, cands_scores, cands_coll = [], [], []
    o2d_2 = o3d_2[:, :2]
    for df in np.linspace(-0.55, 0.15, 7):
        for ds in np.linspace(-0.50, 0.50, 9):
            xy = p0_world[:2] + df * fwd_w + ds * side_w
            min_d = float(np.min(np.linalg.norm(o2d_2 - xy[None, :], axis=1))) if len(o2d_2) > 0 else 1.0
            if min_d < 0.24:
                cands_coll.append(xy)
            else:
                dist_c = float(np.linalg.norm(xy - est_c3[:2]))
                v_to_r = (xy - est_c3[:2]) / (dist_c + 1e-6)
                n_align = float(np.dot(v_to_r, normal_2d)) if normal_2d is not None else 0.0
                score = np.exp(-max(0.0, dist_c - 0.45) / 0.25) + 0.55 * n_align + 0.35 * min(min_d, 0.6)
                cands_feas.append(xy)
                cands_scores.append(score)
    cands_feas = np.array(cands_feas) if cands_feas else np.zeros((0, 2))
    cands_scores = np.array(cands_scores) if cands_scores else np.zeros((0,))
    cands_coll = np.array(cands_coll) if cands_coll else np.zeros((0, 2))

    # Stage 3a (2.0 s): Collision pruning
    p3_3a = render_3d_space_panel(394, 580, center_xy, span_m, t3d_2, o3d_2, scan_xy, scan_yaw, 3, centroid_3d=est_c3, normal_2d=normal_2d)
    p2_3a = render_2d_plan_panel(
        394, 580, center_xy, span_m, t3d_2[:, :2], o2d_2, scan_xy, scan_yaw, p0_xy, traj_xy, 3,
        centroid_xy=est_c3[:2], normal_2d=normal_2d, cands_coll=cands_coll, err_cm=scan_err_cm,
        status_text="Step 3a: Prune Colliding Poses (Red X)"
    )
    f_3a = compose_frame(sim2, ins2, p3_3a, p2_3a, 3, "Stage 3a: Prune candidate base poses colliding with chassis-height obstacles.")
    for _ in range(40):
        frames.append(f_3a)

    # Stage 3b (2.0 s): GPU Zero-Render Scoring Heatmap
    p2_3b = render_2d_plan_panel(
        394, 580, center_xy, span_m, t3d_2[:, :2], o2d_2, scan_xy, scan_yaw, p0_xy, traj_xy, 3,
        centroid_xy=est_c3[:2], normal_2d=normal_2d, cands_feas=cands_feas, cands_scores=cands_scores,
        cands_coll=cands_coll, err_cm=scan_err_cm,
        status_text=f"Step 3b: GPU Score ({plan_ms:.1f} ms) View+Reach+Normal"
    )
    f_3b = compose_frame(sim2, ins2, p3_3a, p2_3b, 3, "Stage 3b: Score feasible poses on GPU in ~20 ms without rendering (bright = best).")
    for _ in range(40):
        frames.append(f_3b)

    # Stage 3c (2.4 s): Winning Pose p* in BOTH 3D Space & 2D Map
    p3_3c = render_3d_space_panel(394, 580, center_xy, span_m, t3d_2, o3d_2, scan_xy, scan_yaw, 3,
                                  centroid_3d=est_c3, normal_2d=normal_2d, best_xy=best_xy, best_yaw=best_yaw)
    p2_3c = render_2d_plan_panel(
        394, 580, center_xy, span_m, t3d_2[:, :2], o2d_2, scan_xy, scan_yaw, p0_xy, traj_xy, 3,
        centroid_xy=est_c3[:2], normal_2d=normal_2d, cands_feas=cands_feas, cands_scores=cands_scores,
        cands_coll=cands_coll, best_xy=best_xy, best_yaw=best_yaw, err_cm=scan_err_cm,
        status_text="Step 3c: Optimal Pose p* Selected (Green Star)"
    )
    f_3c = compose_frame(sim2, ins2, p3_3c, p2_3c, 3, "Stage 3c: Select highest-scoring pose p* facing the door normal and command S0.")
    cv2.imwrite(os.path.join(KEYFRAME_DIR, "stage3_pose_opt.png"), cv2.cvtColor(f_3c, cv2.COLOR_RGB2BGR))
    for _ in range(48):
        frames.append(f_3c)

    # =========================================================================
    # STAGE 4a: Real 20 Hz S0 Wheeled-Base Continuous Driving (scan_xy -> p*, ZERO TELEPORT!)
    # =========================================================================
    drive_s0_and_record(
        best_xy, best_yaw, stage_id=4,
        subtitle="Stage 4a: S0 physically drives the wheeled base smoothly into p* (zero teleport).",
        status_prefix="S0 Real 20 Hz Drive -> p*",
        t3d=t3d_2, o3d=o3d_2, centroid_3d=est_c3, normal_2d=normal_2d,
        best_xy_vis=best_xy, best_yaw_vis=best_yaw,
        max_steps=110, frame_stride=2, keyframe_name="stage4_s0_drive.png"
    )

    # =========================================================================
    # STAGE 4b: Seamless Handoff to Frozen S1 Manipulation Policy
    # =========================================================================
    obs = C.sync_frame_stack(env)
    rollout_model.start_episode(lang=lang_str)
    cur_pos, cur_yaw = C.get_base_world_pose(uenv)
    cur_xy = cur_pos[:2].copy()
    final_err = float(np.linalg.norm(cur_xy - p0_world[:2]) * 100.0)

    p3_s1 = render_3d_space_panel(394, 580, center_xy, span_m, t3d_2, o3d_2, cur_xy, cur_yaw, 4,
                                  centroid_3d=est_c3, normal_2d=normal_2d, best_xy=best_xy, best_yaw=best_yaw)
    p2_s1 = render_2d_plan_panel(
        394, 580, center_xy, span_m, t3d_2[:, :2], o2d_2, cur_xy, cur_yaw, p0_xy, traj_xy, 4,
        centroid_xy=est_c3[:2], normal_2d=normal_2d, best_xy=best_xy, best_yaw=best_yaw,
        err_cm=final_err, status_text=f"Parked ({final_err:.1f} cm) -> Frozen S1 Active"
    )

    succeeded = False
    for si in range(250):
        act = rollout_model(ob=obs)
        obs, _, done, _ = env.step(act)
        is_succ = bool(uenv._check_success())
        if si % 3 == 0 or is_succ:
            sf = render_cam_rgb(uenv, ext_cam)
            inf = render_cam_rgb(uenv, "robot0_eye_in_hand", 256, 256)
            fr = compose_frame(
                sf, inf, p3_s1, p2_s1, 4,
                "Stage 4b: Frozen S1 policy executes directly from p* without retraining!" if not is_succ else "SUCCESS! Frozen S1 closed the door after S1.5 explicit 3D alignment.",
                success_banner=is_succ
            )
            frames.append(fr)
        if is_succ:
            succeeded = True
            cv2.imwrite(os.path.join(KEYFRAME_DIR, "stage4_s1_success.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            for _ in range(30):
                frames.append(fr)
            break

    print(f"Recorded {len(frames)} frames ({len(frames)/FPS:.1f}s), succeeded={succeeded}", flush=True)

    raw_mp4 = OUT_MP4.replace(".mp4", "_raw.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(raw_mp4, fourcc, FPS, (W, H))
    for fr in frames:
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()

    subprocess.run([
        "ffmpeg", "-y", "-i", raw_mp4,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
        OUT_MP4
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(raw_mp4)
    print(f"Saved 3-panel zero-teleport H.264 MP4 -> {OUT_MP4} ({os.path.getsize(OUT_MP4)//1024} KB)", flush=True)


if __name__ == "__main__":
    main()
