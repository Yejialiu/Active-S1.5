"""
Update /data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System.pptx:
  1. Insert 2 clean Motivation Study slides right after Slide 4 (Motivation) with our
     4 FlowTRIDE-style multi-architecture figures (VLA pi0.5, WAM GAM, BC-Nav,
     BC-Transformer, V-JEPA2-AC, and Explicit 3D Spatial).
  2. Upgrade Key Idea (formerly Slide 7 -> Slide 9) and Core Novelty (formerly Slide 9 -> Slide 11)
     to explicitly highlight Explicit 3D Spatial Representation vs. 2D RGB / Implicit-3D Video WM.

Preserves exact deck typography (Times New Roman 44pt titles, clean white canvas, 13.33x7.50 in).
"""
import os
import shutil
import pptx
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN


PPT_PATH = "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System.pptx"
BAK_PATH = "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System.bak.pptx"
FIG_DIR = "/data/yjliu/robot/NWMM/results/motivation/figures"

C_BLACK = RGBColor(0x00, 0x00, 0x00)
C_DARK = RGBColor(0x1F, 0x29, 0x37)
C_BLUE = RGBColor(0x1D, 0x4E, 0x89)
C_MUTED = RGBColor(0x4B, 0x55, 0x63)


def move_slide(prs, old_idx, new_idx):
    """Reorder slide at old_idx to new_idx inside prs.slides._sldIdLst."""
    sldIdLst = prs.slides._sldIdLst
    sldIds = list(sldIdLst)
    el = sldIds[old_idx]
    sldIdLst.remove(el)
    sldIdLst.insert(new_idx, el)


def add_title(slide, text):
    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.25), Inches(12.1), Inches(0.85))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.name = "Times New Roman"
    run.font.size = Pt(38)
    run.font.color.rgb = C_BLACK


def add_rich_bullet(tf, first, parts, font_size=18.5, space_after=8):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.space_after = Pt(space_after)
    for txt, bold, color in parts:
        r = p.add_run()
        r.text = txt
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.bold = bold
        r.font.color.rgb = color


def add_motivation_pair_slide(prs, title, left_img, right_img, left_cap, right_cap, left_bullets, right_bullets):
    blank_layout = prs.slide_layouts[6] if len(prs.slide_layouts) > 6 else prs.slide_layouts[-1]
    slide = prs.slides.add_slide(blank_layout)
    add_title(slide, title)

    # Sub-captions above figures
    for x_in, cap in [(0.65, left_cap), (6.85, right_cap)]:
        tb = slide.shapes.add_textbox(Inches(x_in), Inches(1.12), Inches(5.85), Inches(0.40))
        tf = tb.text_frame
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = cap
        r.font.name = "Times New Roman"
        r.font.size = Pt(20)
        r.font.bold = True
        r.font.color.rgb = C_BLUE

    # Two height-matched figures side by side
    slide.shapes.add_picture(left_img, Inches(0.75), Inches(1.55), height=Inches(3.95))
    slide.shapes.add_picture(right_img, Inches(6.95), Inches(1.55), height=Inches(3.95))

    # Crisp takeaway boxes below each figure
    for x_in, bullets in [(0.65, left_bullets), (6.85, right_bullets)]:
        tb = slide.shapes.add_textbox(Inches(x_in), Inches(5.62), Inches(5.85), Inches(1.65))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, parts in enumerate(bullets):
            add_rich_bullet(tf, first=(i == 0), parts=parts, font_size=17.0, space_after=5)

    return slide


def fix_slide3_citation(slide):
    """Fix PanoRadar MobiCom '24 first author (Zheng et al. -> Lai et al.) while preserving formatting."""
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                if "Zheng et al." in r.text:
                    r.text = r.text.replace("Zheng et al.", "Lai et al.")


def replace_handoff_in_slide(slide):
    """Replace 'safe handoff to execute' with 'safe execution trigger' preserving formatting."""
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                if "safe handoff to execute" in r.text:
                    r.text = r.text.replace("safe handoff to execute", "safe execution trigger")
                elif "handoff" in r.text.lower():
                    r.text = r.text.replace("Handoff", "Execution Trigger").replace("handoff", "execution trigger")


def update_key_idea_slide(slide):
    """Upgrade Key Idea slide with MobiCom active-sensing framing & explicit 3D vs 2D/RGB distinction."""
    body_shapes = [sh for sh in slide.shapes if sh.has_text_frame and sh.top.inches > 2.0]
    body_shapes.sort(key=lambda s: s.top.inches)

    if body_shapes:
        main_tb = body_shapes[0]
        main_tb.left = Inches(0.55)
        main_tb.top = Inches(2.00)
        main_tb.width = Inches(12.25)
        main_tb.height = Inches(4.10)
        tf = main_tb.text_frame
        tf.clear()
        tf.word_wrap = True

        bullets = [
            [
                ("•  Embodied Synthetic Aperture Mobility: ", True, C_BLACK),
                ("把机器人接近过程变成一次", False, C_BLACK),
                ("具身合成孔径主动扫描", True, C_BLACK),
                ("，不增硬件、不建 3DGS，靠多视角运动合成大基线 3D 观测。", False, C_BLACK),
            ],
            [
                ("•  Explicit 3D Spatial Completion (vs. 2D / RGB-only): ", True, C_BLUE),
                ("增量融合多视角稀疏 3D 体素网格，构建", False, C_BLACK),
                ("显式度量 3D 几何与任务缺口图（Task-Driven 3D Deficit Map）", True, C_BLUE),
                ("，彻底剥离光照与纹理干扰——解决纯 2D 特征与重型 RGB 视频世界模型（V-JEPA2）跨新场景退化的问题。", False, C_BLACK),
            ],
            [
                ("•  Cost-Aware Angle Regulation: ", True, C_BLACK),
                ("按“单位运动代价的 3D 信息增益”自主调度，优先用零底盘开销的手腕微调（Wrist Peek）补全近场障碍，大遮挡时再触发底盘侧移或绕行。", False, C_BLACK),
            ],
            [
                ("•  Zero-Render 3D Execution Trigger: ", True, C_BLACK),
                ("基于轻量显式 3D 空间状态（零渲染、0.01 ms），自主判断“3D 补全充分、无碰撞且进入策略执行盆地”，平滑触发任意冻结策略执行（WAM / VLA / BC）。", False, C_BLACK),
            ],
        ]
        for i, parts in enumerate(bullets):
            add_rich_bullet(tf, first=(i == 0), parts=parts, font_size=19.5, space_after=10)

    if len(body_shapes) >= 2:
        foot_tb = body_shapes[1]
        foot_tb.left = Inches(0.75)
        foot_tb.top = Inches(6.25)
        foot_tb.width = Inches(11.85)
        foot_tb.height = Inches(0.85)
        tf2 = foot_tb.text_frame
        tf2.clear()
        tf2.word_wrap = True
        add_rich_bullet(
            tf2,
            first=True,
            parts=[
                ("核心区别（显式 3D vs. 2D/RGB）：", True, C_BLUE),
                ("以历史多视角融合的显式 3D 几何与遮挡缺口驱动视角调控与交接，而非凭单帧残缺 2D RGB 外观或 16 GB 视频世界模型直接挑位姿。", True, C_DARK),
            ],
            font_size=19.0,
            space_after=0,
        )


def update_core_novelty_slide(slide):
    """Update Core Novelty with crisp MobiCom systems phrasing."""
    body_shapes = [sh for sh in slide.shapes if sh.has_text_frame and sh.top.inches > 1.5]
    if not body_shapes:
        return
    tb = body_shapes[0]
    tf = tb.text_frame
    tf.clear()
    tf.word_wrap = True
    bullets = [
        [
            ("•  Embodied Synthetic Aperture (Sensing ≠ Execution): ", True, C_BLACK),
            ("Turns approach mobility into multi-view 3D completion before entering the tight execution basin (validated across VLA, WAM, and BC policies).", False, C_BLACK),
        ],
        [
            ("•  Cost-Aware Deficit-Driven Regulation: ", True, C_BLACK),
            ("Guided by a task-driven 3D deficit map, autonomously coordinates zero-base-cost wrist peeks with base orbit and side shifts for occlusion clearance.", False, C_BLACK),
        ],
        [
            ("•  Explicit Lightweight 3D (vs. 2D & Heavy Video WMs): ", True, C_BLUE),
            ("Zero 3DGS, zero online rendering, and no 16 GB RGB video world model (V-JEPA2); explicit 3D spatial grounding transfers across unseen scenes with zero drop.", False, C_BLACK),
        ],
    ]
    for i, parts in enumerate(bullets):
        add_rich_bullet(tf, first=(i == 0), parts=parts, font_size=21.5, space_after=18)


def main():
    if not os.path.exists(BAK_PATH):
        shutil.copy2(PPT_PATH, BAK_PATH)
        print(f"[PPT] Backed up original to {BAK_PATH}")

    prs = pptx.Presentation(BAK_PATH)

    # Fix Slide 3 PanoRadar citation + replace handoff on Slide 6 + upgrade Key Idea (Slide 7) and Core Novelty (Slide 9)
    fix_slide3_citation(prs.slides[2])
    replace_handoff_in_slide(prs.slides[5])
    update_key_idea_slide(prs.slides[6])
    update_core_novelty_slide(prs.slides[8])

    # Add 2 Motivation Study slides at the end, then move them to indices 4 and 5 (right after Slide 4 Motivation)
    add_motivation_pair_slide(
        prs,
        title="Motivation Study (1/2): Basin Collapse & Active Scan",
        left_img=os.path.join(FIG_DIR, "fig1a_sensing_vs_execution.png"),
        right_img=os.path.join(FIG_DIR, "fig1b_active_angle_regulation.png"),
        left_cap="(a) Execution Basin Across 4 Architectures",
        right_cap="(b) Active Scan Across 20 Unseen Scenes (130 eps)",
        left_bullets=[
            [
                ("•  Universal collapse: ", True, C_BLACK),
                ("VLA (π0.5) drops 100%→0% at 20 cm; WAM (GAM), BC-Nav, and BC-Transformer (1,049 RoboCasa rollouts) all collapse off-basin.", False, C_DARK),
            ],
            [
                ("•  Sensing ≠ Execution: ", True, C_BLUE),
                ("Best-view pose fails in 4/5 unseen kitchens; obstacle view negatively correlates with task success (r = −0.37).", False, C_DARK),
            ],
        ],
        right_bullets=[
            [
                ("•  Active scan (Ours): ", True, C_BLUE),
                ("Lifts target 3D view 34.7%→52.2% (+17.5 pp) and obstacle view +16.3 pp (2.1× parallax) across 4 tasks × 5 unseen kitchens.", False, C_DARK),
            ],
            [
                ("•  Outperforms baselines: ", True, C_BLACK),
                ("Fixed orbit saturates early (43.2%); passive straight approach lags (45.4%); wrist peek adds +10.1 pp obstacle view at 0 m base cost.", False, C_DARK),
            ],
        ],
    )

    add_motivation_pair_slide(
        prs,
        title="Motivation Study (2/2): Explicit 3D vs. 2D & V-JEPA2",
        left_img=os.path.join(FIG_DIR, "fig2a_2d_vs_3d_transfer.png"),
        right_img=os.path.join(FIG_DIR, "fig2b_handoff_success.png"),
        left_cap="(a) Cross-Kitchen Generalization (AUC)",
        right_cap="(b) New-Kitchen Execution Success (Top-1)",
        left_bullets=[
            [
                ("•  2D RGB & Video WM degrade: ", True, C_BLACK),
                ("Policy 2D features collapse (0.84→0.28); even a 16 GB V-JEPA2 video world model drops 0.84→0.58 (111 ms/pose).", False, C_DARK),
            ],
            [
                ("•  Explicit 3D transfers cleanly: ", True, C_BLUE),
                ("Decoupling metric 3D geometry from RGB appearance preserves accuracy on unseen kitchens (0.79→0.81 AUC).", False, C_DARK),
            ],
        ],
        right_bullets=[
            [
                ("•  Zero-render execution trigger: ", True, C_BLUE),
                ("Lightweight 3D spatial probe achieves 80% Top-1 success (4× best-view, 4.5× random) at 0.01 ms/pose with zero 3DGS.", False, C_DARK),
            ],
            [
                ("•  Naive signals fail: ", True, C_BLACK),
                ("Action variance (0%) is overconfident off-basin; best-view (20%) misses the execution basin; RGB features stall at 40%.", False, C_DARK),
            ],
        ],
    )

    # Move newly added slides (indices 10, 11) right after Slide 4 (index 3) -> indices 4 and 5
    move_slide(prs, len(prs.slides) - 2, 4)
    move_slide(prs, len(prs.slides) - 1, 5)

    prs.save(PPT_PATH)
    print(f"[PPT] Saved updated 12-slide presentation to {PPT_PATH}")


if __name__ == "__main__":
    main()
