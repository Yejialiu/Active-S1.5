"""
Build upgraded figures and refactored presentation (`Yejia_Liu_Active_Sensing_Mobilization_System_12_27.pptx`)
incorporating all new empirical results from Exp 15, Exp 15B, Exp 16, Exp 16B and the 3-way coupled demo:
  1. Positioning vs. 5 Paradigms (explicitly covering S1-Free RUA / Skydive / GPT-Ada, SuperSONIC, pi1, Mobi-pi/N2M, Ours)
  2. Tight Bidirectional Coupling Proof (Upward S1.5->S2 -60% Close-FOV Err, Macro 20.5ms S1 Probe, Micro 0.37ms 3D->S1)
  3. S1-Free RUA Quantitative Comparison + Zero-S2 Self-Adaptation + 20.8 ms Online Drift Recovery (61 cm wheel slip)
  4. Upgraded 3-Way Zero-Privilege Coupled Demo Video (`s2s1_rua_s15_coupled_demo.mp4`)
"""
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

import build_routeA_figures_and_ppt as RA

FIG_DIR = "/data/yjliu/robot/NWMM/docs/figures/active_sensing_ppt"
os.makedirs(FIG_DIR, exist_ok=True)

SRC_PPT = "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_22.pptx"
DST_PPT = "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_27.pptx"
DEMO_MP4 = "/data/yjliu/robot/NWMM/results/motivation/videos/s2s1_rua_s15_coupled_demo.mp4"
DEMO_POSTER = "/data/yjliu/robot/NWMM/results/motivation/videos/keyframes_coupled_1227/part4_coupled_pass.png"

FONT = "Georgia"
NAVY = RGBColor(0x1D, 0x4E, 0x89)
DARK = RGBColor(0x0F, 0x17, 0x2A)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
LIGHT_BG = RGBColor(0xF1, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def draw_rua_and_resilience_figure():
    """
    Panel (a): Quantitative Comparison vs. S1-Free RUA Paradigms & Zero-S2 Mode (5 Unseen Kitchens, N=28).
    Panel (b): Disconnected / Offline Survival & Real-Time 61 cm Wheel-Slip Drift Recovery (Exp 11 & Exp 16).
    """
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.25), dpi=230)

    # Panel (a): S1-Free RUA vs Zero-S2 vs Local Edge Coupled S1.5+S1
    labels_a = [
        "Standard\nS2 → S1\n(Coarse p₀)",
        "S1-Free RUA\nDirect (VLM\n→3D OSC)",
        "Ideal 5Hz RUA\nUpper Bound\n(Oracle→OSC)",
        "Zero-S2 Mode\n(S1 Jacobian+\n3D Protrusion)",
        "Ours: Edge S2\n↔ S1.5 ↔ S1\n(0-Privilege)",
    ]
    vals_a = [0.0, 0.0, 7.1, 6.9, 28.6]
    cols_a = ["#94A3B8", "#7E22CE", "#A855F7", "#0284C7", "#0F766E"]
    b_a = ax1.bar(labels_a, vals_a, color=cols_a, width=0.56, edgecolor="#0F172A", lw=0.9)
    ax1.set_ylim(0, 42)
    ax1.set_ylabel("Unseen Kitchen Success Rate (%)", fontsize=10.3, fontweight="bold")
    ax1.set_title("(a) S1-Free RUA vs. Zero-S2 vs. Coupled Edge Stack", fontsize=10.8, fontweight="bold", color="#1D4E89", pad=8)
    ax1.tick_params(axis="x", labelsize=7.9)
    ax1.grid(axis="y", ls="--", alpha=0.35)
    for b, v in zip(b_a, vals_a):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

    ax1.annotate(
        "92.9% fail on hinge\ncontact / reach @ p₀\neven w/ 5Hz perfect 3D!",
        xy=(2, 7.1), xytext=(1.55, 22.5),
        fontsize=7.8, fontweight="bold", color="#6B21A8", ha="center",
        arrowprops=dict(arrowstyle="->", color="#7E22CE", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.24", fc="#FAF5FF", ec="#7E22CE", lw=0.9),
    )
    ax1.annotate(
        "L8: 40.0% SR\n(0 VLM, 0 Cloud)",
        xy=(3, 6.9), xytext=(3.05, 16.5),
        fontsize=7.7, fontweight="bold", color="#0369A1", ha="center",
        arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0F9FF", ec="#0284C7", lw=0.8),
    )
    ax1.annotate(
        "Coarse Arrival: 44.4%\nMatches Oracle Seg!",
        xy=(4, 28.6), xytext=(3.55, 34.8),
        fontsize=8.0, fontweight="bold", color="#0F766E", ha="center",
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.24", fc="#F0FDFA", ec="#0F766E", lw=0.9),
    )

    # Panel (b): Cloud Dropout Fallback & 61 cm Mid-Execution Physical Wheel-Slip Recovery
    labels_b = [
        "Pure Cloud\nOffline\n(Blackout)",
        "S2 Dropout\n0-Query 3D\nFallback",
        "61 cm Slip\nFrozen S1\n(No Recovery)",
        "61 cm Slip +\nS1.5 20.8 ms\nGPU Recovery",
    ]
    vals_b = [0.0, 21.4, 0.0, 28.6]
    cols_b = ["#DC2626", "#2563EB", "#EF4444", "#0F766E"]
    b_b = ax2.bar(labels_b, vals_b, color=cols_b, width=0.52, edgecolor="#0F172A", lw=0.9)
    ax2.set_ylim(0, 42)
    ax2.set_ylabel("Unseen Kitchen Success Rate (%)", fontsize=10.3, fontweight="bold")
    ax2.set_title("(b) Offline Survival & Real-Time Drift Recovery (N=28)", fontsize=10.8, fontweight="bold", color="#1D4E89", pad=8)
    ax2.tick_params(axis="x", labelsize=8.3)
    ax2.grid(axis="y", ls="--", alpha=0.35)
    for b, v in zip(b_b, vals_b):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

    ax2.annotate(
        "20.8 ms GPU Replan\n0 VLM Re-Queries!\n(L7: 0% → 83.3%)",
        xy=(3, 28.6), xytext=(2.25, 33.8),
        fontsize=8.1, fontweight="bold", color="#0F766E", ha="center",
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec="#0F766E", lw=0.9),
    )

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout(pad=1.15)
    out = os.path.join(FIG_DIR, "fig_1227_rua_and_resilience.png")
    plt.savefig(out, dpi=230)
    plt.close(fig)
    return out


def build_ppt_1227():
    fig_2x2 = RA.draw_routeA_2x2_figure()
    fig_arch = RA.draw_bidirectional_architecture()
    fig_rua = draw_rua_and_resilience_figure()

    shutil.copy2(SRC_PPT, DST_PPT)
    prs = Presentation(DST_PPT)
    blank = prs.slide_layouts[6]

    # 1) Slide 2 (idx 1): Upgraded Edge-First Positioning Background
    s_bg = prs.slides[1]
    RA.clear_slide(s_bg)
    RA.set_white_bg(s_bg)
    RA.add_title(s_bg, "Background: The Semantic-to-Physical Embodiment Gap")
    RA.add_bullets(
        s_bg, 0.65, 1.55, 12.00, 5.20,
        [
            (
                "2D Semantics ≠ 3D Physical Execution",
                "High-level S2 VLMs / video agents generalize semantics, but stop ~35–40 cm off "
                "and suffer close-range 2D FOV bleed & live occlusions in unseen scenes."
            ),
            (
                "Breaks Both S1 Policies & S1-Free RUA",
                "Frozen VLA/WAM (π0.5, GAM) collapse outside a ~15 cm basin (0% SR), while S1-free "
                "RUA (VLM → 3D IK/OSC) fails on arm reach limits & hinged contact arcs (0–7.1% SR)."
            ),
            (
                "Our Focus — On-Device Local 3D Runtime",
                "Build a lightweight (<2 GB, 20.5 ms), zero-retraining 3D coupling layer (S1.5) "
                "that runs 100% on-device across Edge-S2, Cloud+Local, and Zero-S2 modes."
            ),
        ],
        pt=20.5, space_after=24
    )

    # 2) Slide 7 (idx 6): Two Core Challenges
    s_ch = prs.slides[6]
    RA.clear_slide(s_ch)
    RA.set_white_bg(s_ch)
    RA.add_title(s_ch, "Two Core Challenges")
    RA.add_bullets(
        s_ch, 0.65, 1.60, 12.00, 5.15,
        [
            (
                "1. Tight Bidirectional S2 ↔ S1.5 ↔ S1 Coupling",
                "S1.5 cannot be an isolated 3D add-on (pure 3D geometry = 0% SR). It must audit S2's "
                "close-FOV 2D boxes upward, align S0 into S1's camera/kinematic basin, and steer S1's "
                "20 Hz EEF trajectory & drift recovery downward."
            ),
            (
                "2. Real-Time Lightweight & Disconnected Edge Execution",
                "Cloud-only RUA/S2 fails offline (0% SR) and streams heavy video; 3DGS/world models "
                "are too slow. We need a zero-render 3D runtime (~20 ms pose opt, 0.37 ms/step S1 "
                "guidance, <2 GB VRAM) that survives S2 dropouts and Zero-S2 operation."
            ),
        ],
        pt=21.0, space_after=26
    )

    # 3) Slide 10 (idx 9): Bidirectional Coupled Architecture
    s_ov = prs.slides[9]
    RA.clear_slide(s_ov)
    RA.set_white_bg(s_ov)
    RA.add_title(s_ov, "System Overview: Bidirectional S2 / Zero-S2 ↔ S1.5 ↔ S1/S0")
    RA.add_picture_fit(s_ov, fig_arch, 0.25, 1.25, 12.83, 5.85)

    # 4) Slide 14 (idx 13): Upgraded 3-Way Zero-Privilege Coupled Demo Video
    s_demo = prs.slides[13]
    RA.clear_slide(s_demo)
    RA.set_white_bg(s_demo)
    RA.add_title(s_demo, "Demo: S2+S1 (Fail) vs. S1-Free RUA (Fail) vs. Coupled S1.5 (Pass)")
    s_demo.shapes.add_movie(
        DEMO_MP4,
        Inches(0.75), Inches(1.22), Inches(11.83), Inches(6.00),
        poster_frame_image=DEMO_POSTER,
        mime_type="video/mp4",
    )

    # 5) Remove old external demo slide (idx 14)
    if len(prs.slides) >= 15:
        RA.delete_slide(prs, 14)

    # 6) Add Comprehensive 5-Paradigm Positioning Slide (including S1-Free RUA / Skydive / GPT-Ada!)
    s_cmp = prs.slides.add_slide(blank)
    RA.set_white_bg(s_cmp)
    RA.add_title(s_cmp, "Positioning vs. Emerging Embodied AI Paradigms")

    rows, cols = 6, 6
    tbl_shape = s_cmp.shapes.add_table(rows, cols, Inches(0.42), Inches(1.25), Inches(12.48), Inches(4.85))
    tbl = tbl_shape.table
    col_widths = [2.32, 1.82, 1.88, 1.88, 2.28, 2.30]
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    headers = ["Paradigm", "S1 Policy?", "Edge / Offline", "Explicit 3D", "Spatial / Contact Handling", "Key Limitation (Measured)"]
    data = [
        ["S1-Free Video RUA\n(Skydive / GPT-Ada)", "NO S1\n(VLM→IK/OSC)", "Cloud Video\n(Offline: 0%)", "None\n(2D Video)", "5 Hz 3D waypoints;\nno base basin opt", "0–7.1% SR: arm reach\n& hinge contact slip"],
        ["Edge Full-Stack\n(NVIDIA SuperSONIC)", "Retrained S1\n(GR00T / Qwen)", "100% On-Device\n(Jetson Thor)", "Implicit\n(RGB Tokens)", "Brute-force Isaac RL\nunified S1+S0", "Heavy Thor compute &\nretrain per embodiment"],
        ["Action-Native VLA\n(π1 ~7m / π0.5 / GAM)", "Heavy S1\n(3B–14GB)", "Local S1\n(+ Opt. S2)", "None /\nLatent WM", "Multi-clock flow S1;\nneeds ~15 cm basin", "0% SR at 42 cm S2\ncoarse arrival shift"],
        ["3DGS / Prior Bridge\n(Mobi-π / N2M)", "Frozen S1", "Local, Slow\n(Min. 3DGS)", "Offline 3DGS\nor No 3D", "Open-loop view render\nor static pose prior", "Too slow online; blind\nto live occlusions"],
        ["Ours: Coupled S1.5\n(Edge / Zero-S2)", "Frozen S1\n(0 Retrain)", "100% Edge +\nZero-S2 Mode", "Online 2 cm\nSparse Voxels", "S1.5↔S2 + 20ms S0 +\n0.37ms 3D→S1 + Rec.", "20.5ms, <2GB, lifts\nπ0.5→97.8%, Rec→28.6%"],
    ]

    for ci, h in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = FONT
        r.font.size = Pt(13.5)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for ri, row in enumerate(data, start=1):
        is_ours = (ri == 5)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xEC, 0xFD, 0xF5) if is_ours else (WHITE if ri % 2 == 1 else LIGHT_BG)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(11.8)
            r.font.bold = is_ours or (ci == 0)
            r.font.color.rgb = TEAL if is_ours else DARK

    tb = s_cmp.shapes.add_textbox(Inches(0.48), Inches(6.22), Inches(12.36), Inches(0.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "Key Insight: Removing S1 (RUA) does NOT remove the physical base-reach & hinge-contact gap (0–7.1% SR). S1.5 bridges 2D semantics and 20 Hz local contact compliance on-device with zero retraining."
    r.font.name = FONT
    r.font.size = Pt(15.0)
    r.font.bold = True
    r.font.color.rgb = NAVY

    RA.move_slide(prs, len(prs.slides) - 1, 3)

    # 7) Add Result Slide 3: Bidirectional S2 <-> S1.5 <-> S1 Coupling (2x2 Proof)
    s_r3 = prs.slides.add_slide(blank)
    RA.set_white_bg(s_r3)
    RA.add_title(s_r3, "Results: Step-by-Step S2 ↔ S1.5 ↔ S1 Coupling Proof")
    RA.add_picture_fit(s_r3, fig_2x2, 0.35, 1.25, 12.63, 4.75)
    tb3 = s_r3.shapes.add_textbox(Inches(0.48), Inches(6.18), Inches(12.36), Inches(0.82))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p3 = tf3.paragraphs[0]
    p3.alignment = PP_ALIGN.CENTER
    r3 = p3.add_run()
    r3.text = "Decoupled 3D geometry (0%) & pure 3D→S1 without base move (0%) both fail. Macro S1.5↔S1 (25.0%) + 0.37 ms Micro 3D→S1 reaches 32.1% (L8: 0%→75%); upward S1.5→S2 cuts close-FOV error by 60%."
    r3.font.name = FONT
    r3.font.size = Pt(15.2)
    r3.font.bold = True
    r3.font.color.rgb = DARK

    # 8) Add Result Slide 4: S1-Free RUA Comparison, Zero-S2 Mode & 20.8 ms Drift Recovery
    s_r4 = prs.slides.add_slide(blank)
    RA.set_white_bg(s_r4)
    RA.add_title(s_r4, "Results: S1-Free RUA vs. Local Edge, Zero-S2 & Drift Recovery")
    RA.add_picture_fit(s_r4, fig_rua, 0.35, 1.25, 12.63, 4.75)
    tb4 = s_r4.shapes.add_textbox(Inches(0.48), Inches(6.18), Inches(12.36), Inches(0.82))
    tf4 = tb4.text_frame
    tf4.word_wrap = True
    p4 = tf4.paragraphs[0]
    p4.alignment = PP_ALIGN.CENTER
    r4 = p4.add_run()
    r4.text = "S1-free RUA fails (0% direct; 7.1% even w/ 5 Hz perfect 3D). Local Edge S2+S1.5+S1 hits 28.6% (44.4% coarse), Zero-S2 reaches 40% on L8 (0 VLM), and 20.8 ms GPU replanning recovers 28.6% after 61 cm slip."
    r4.font.name = FONT
    r4.font.size = Pt(14.8)
    r4.font.bold = True
    r4.font.color.rgb = DARK

    RA.move_slide(prs, len(prs.slides) - 2, 13)
    RA.move_slide(prs, len(prs.slides) - 1, 14)

    # 9) Upgrade Core Novelty Slide (idx 15)
    s_nov = prs.slides[15]
    RA.clear_slide(s_nov)
    RA.set_white_bg(s_nov)
    RA.add_title(s_nov, "Core Contributions")
    RA.add_bullets(
        s_nov, 0.65, 1.55, 12.00, 5.20,
        [
            (
                "1. Embodiment Gap Proof Across S1 & S1-Free Paradigms",
                "Proves 35–42 cm arrival breaks SOTA VLA/WAM (π0.5, GAM → 0%) AND S1-free 5 Hz RUA "
                "(0–7.1% SR), while S1.5 lifts frozen π0.5 to 97.8% and GAM to 93.3% with zero retraining."
            ),
            (
                "2. Bidirectional Dual-Rate 3D Coupling (S2 ↔ S1.5 ↔ S1)",
                "Upward 3D audit cuts S2 close-FOV error by 60%; Macro GPU S1-probe aligns S0 in "
                "20.5 ms (49 Hz); Micro 0.37 ms 3D→S1 residual lifts L8 0%→75% & recovers 61 cm slip in 20.8 ms."
            ),
            (
                "3. 100% On-Device & Zero-S2 Disconnected Autonomy",
                "Zero-privilege local Qwen2.5-VL-3B + S1.5 + 20 Hz S0 matches Oracle seg (28.6%), "
                "sustains 21.4% under S2 dropout, and unlocks 40% on L8 even in 0-VLM Zero-S2 mode."
            ),
        ],
        pt=19.8, space_after=22
    )

    prs.save(DST_PPT)
    print(f"Saved upgraded 12_27 PPT -> {DST_PPT} ({len(prs.slides)} slides, {os.path.getsize(DST_PPT)//1024} KB)")


if __name__ == "__main__":
    build_ppt_1227()
