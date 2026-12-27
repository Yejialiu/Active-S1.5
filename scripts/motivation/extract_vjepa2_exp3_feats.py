"""
Extract frozen V-JEPA2-AC (16 GB ViT-Giant, 1408-D) visual world-model embeddings
on the exact 145 collision-free grid poses across the 5 unseen RoboCasa kitchens
(Layouts 1, 4, 7, 8, 9) from Exp 1, to benchmark JEPA representation transfer
vs. frozen 2D policy features vs. lightweight zero-render 3D spatial features in Exp 3.
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch

sys.path.insert(0, "/data/yjliu/robot/NWMM")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from nwmm.pose_world_model import JepaWMSContextEncoder


def main(results_dir, layouts=(1, 4, 7, 8, 9)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V-JEPA2] Loading frozen vjepa2_ac_droid on {device}...", flush=True)
    enc = JepaWMSContextEncoder(model_name="vjepa2_ac_droid", freeze_encoder=True).to(device).eval()

    config, env_meta, _, _, _ = C.load_frozen_policy(
        env_name="CloseSingleDoor", method_name="bc_xfmr", seed=1
    )

    for l in layouts:
        jpath = os.path.join(results_dir, f"exp1_layout{l}.json")
        out_npz = os.path.join(results_dir, f"exp1_layout{l}_vjepa2.npz")
        with open(jpath) as f:
            d = json.load(f)
        valid = [r for r in d["records"] if r["collision_free"]]

        env, _ = C.create_scene_env(config, layout_id=l, style_id=l, seed=0, env_meta=env_meta)
        uenv = env.unwrapped.env
        init_state = C.save_initial_sim_state(uenv)

        feats = []
        lat_ms = []
        for r in valid:
            C.set_base_local_delta(uenv, init_state, r["fwd"], r["side"], np.deg2rad(r["dyaw_deg"]))
            imgs = []
            for cam in ["robot0_agentview_left", "robot0_agentview_right"]:
                rgb = uenv.sim.render(width=256, height=256, camera_name=cam, depth=False)[::-1].copy()
                imgs.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
            batch = torch.stack(imgs, dim=0).to(device)  # [2, 3, 256, 256]

            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t0 = time.perf_counter()
            with torch.no_grad():
                emb = enc._encode_visual(batch)  # [2, 1408]
                feat = emb.mean(dim=0).detach().cpu().numpy().astype(np.float32)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            feats.append(feat)

        arr = np.stack(feats, axis=0)
        np.savez_compressed(out_npz, feats=arr, latency_ms=np.array(lat_ms, dtype=np.float32))
        print(
            f"[V-JEPA2][L{l}] Saved {arr.shape} to {out_npz} "
            f"(median latency={np.median(lat_ms[1:]):.1f} ms)",
            flush=True,
        )
        del env


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="/data/yjliu/robot/NWMM/results/motivation")
    args = parser.parse_args()
    main(args.results_dir)
