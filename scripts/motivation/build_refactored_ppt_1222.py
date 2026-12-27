import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from PIL import Image

SRC_BAK = "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_15_2.bak.pptx"
OUT_PPTS = [
    "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_22.pptx",
    "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_15_2.pptx",
]
FIG_DIR = "/data/yjliu/robot/NWMM/results/motivation/figures"

NAVY = RGBColor(0x1D, 0x4E, 0x89)
DARK = RGBColor(0x11, 0x18, 0x27)
SLATE = RGBColor(0x37, 0x41, 0x51)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
CARD_BG = RGBColor(0xF8, 0xFA, 0xFC)
ACCENT_BG = RGBColor(0xEF, 0xF6, 0xFF)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Times New Roman"


def clear_slide_shapes(slide):
    for sh in list(slide.shapes):
        sp = sh._element
        sp.getparent().remove(sp)


def move_slide(prs, old_index, new_index):
    xml_slides = prs.slides._sldIdLst
    slides = list(xml_slides)
    el = slides[old_index]
    xml_slides.remove(el)
    xml_slides.insert(new_index, el)


def set_white_bg(slide):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE


def add_title(slide, text):
    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.25), Inches(12.10), Inches(0.80))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(40)
    r.font.color.rgb = DARK


def add_bullets(slide, left, top, width, height, items, pt=21.5, space_after=18, title_color=NAVY):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, (lead, rest) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        rb = p.add_run()
        rb.text = "•  "
        rb.font.name = FONT
        rb.font.size = Pt(pt)
        rb.font.bold = True
        rb.font.color.rgb = title_color
        if lead:
            rl = p.add_run()
            rl.text = lead + ": "
            rl.font.name = FONT
            rl.font.size = Pt(pt)
            rl.font.bold = True
            rl.font.color.rgb = DARK
        rr = p.add_run()
        rr.text = rest
        rr.font.name = FONT
        rr.font.size = Pt(pt)
        rr.font.color.rgb = SLATE


def add_picture_fit(slide, img_path, left, top, max_w, max_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    if aspect > max_w / max_h:
        w = max_w
        h = max_w / aspect
    else:
        h = max_h
        w = max_h * aspect
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(img_path, Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_table(slide, left, top, width, height, headers, rows, font_pt=13.5):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = FONT
        r.font.size = Pt(font_pt)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows, 1):
        is_hl = (r_idx == len(rows))
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = ACCENT_BG if is_hl else (WHITE if r_idx % 2 == 1 else CARD_BG)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_pt)
            r.font.bold = is_hl or (c_idx == 0)
            r.font.color.rgb = NAVY if (is_hl and c_idx > 0) else DARK


def main():
    prs = Presentation(SRC_BAK)
    blank = prs.slide_layouts[6]

    # Original 11 bak slides (0-indexed):
    # 0: Title
    # 1: Background
    # 2: Related Work
    # 3: Motivation Study: Active Scan  (KEEP untouched)
    # 4: Motivation Study: Explicit 3D  (KEEP untouched)
    # 5: Challenges                     (KEEP & update concisely)
    # 6: Problem Formulation            (KEEP & update concisely with light algebra)
    # 7: Key Idea                       (KEEP & update concisely + 3D visual strip, NO Cost-Aware)
    # 8: System Overview                (Replace with visual-first system_overview_v3.png)
    # 9: Core Novelty                   (KEEP & update concisely, NO Cost-Aware)
    # 10: Demo Video                    (KEEP untouched!)

    # 1) Slide 1: Title
    for sh in prs.slides[0].shapes:
        if sh.has_text_frame and "Autonomous Angle Regulation" in sh.text_frame.text:
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    if "Autonomous Angle Regulation" in r.text:
                        r.text = r.text.replace(
                            "Autonomous Angle Regulation & Completion",
                            "Explicit 3D Grounding & Pose Adjustment for S2–S1–S0"
                        )

    # 2) Slide 2: Background (keep original right-hand robot image)
    for sh in prs.slides[1].shapes:
        if sh.has_text_frame:
            txt = sh.text_frame.text
            if "From Fixed Manipulation" in txt:
                sh.text_frame.paragraphs[0].runs[0].text = "Hierarchical S2 / S1 / S0 Mobile Embodied AI"
            elif "Fixed policies assume" in txt:
                tf = sh.text_frame
                tf.clear()
                bullets = [
                    "Cloud S2 (GPT/VLM) plans & navigates coarsely.",
                    "Local S1 (VLA/WAM) needs a tight execution pose.",
                    "S2 stopping error (34–40 cm) still breaks S1.",
                    "Goal: bridge S2 and frozen S1 via explicit 3D pose adjustment.",
                ]
                for i, b in enumerate(bullets):
                    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                    p.space_after = Pt(12)
                    r = p.add_run()
                    r.text = "•  " + b
                    r.font.name = FONT
                    r.font.size = Pt(21)
                    r.font.color.rgb = DARK

    # 3) Slide 5 (old index 5): Challenges — exact original minimalist white-canvas style
    s_ch = prs.slides[5]
    clear_slide_shapes(s_ch)
    set_white_bg(s_ch)
    add_title(s_ch, "Challenges")
    add_bullets(
        s_ch, 0.65, 1.85, 12.00, 4.60,
        [
            ("S2–S1 Pose Gap", "Cloud S2 stops ~35–40 cm off; local VLA/WAM (S1) requires a tight ~15 cm basin."),
            ("Live Occlusions & FOV Bleed", "Single-frame RGB misses hidden geometry and degrades close-range VLM boxes."),
            ("Zero-Render Real-Time Safety", "No per-scene 3DGS or heavy world models; must plan collision-free online (~20 ms)."),
        ],
        pt=22.0, space_after=24, title_color=NAVY
    )

    # 4) Slide 6 (old index 6): Problem Formulation — exact original concise style + clean notation
    s_pf = prs.slides[6]
    clear_slide_shapes(s_pf)
    set_white_bg(s_pf)
    add_title(s_pf, "Problem Formulation")
    add_bullets(
        s_pf, 0.65, 1.75, 12.00, 4.90,
        [
            ("Input", "Coarse arrival p₀ ∈ SE(2), onboard RGB-D, S2 target label, odometry, and frozen policy π_S1."),
            ("Output", "Online 3D voxel state M_t = (V_target, V_obs, n̂) and next scan pose or verified base pose p* ∈ SE(2)."),
            ("Objective", "Maximize π_S1 execution readiness by driving S0 from p₀ → p* without retraining π_S1."),
            ("Constraints", "Zero 3DGS, zero online rendering, zero simulator privileges, collision-free, real-time (<25 ms)."),
        ],
        pt=21.0, space_after=20, title_color=NAVY
    )

    # 5) Slide 7 (old index 7): Key Idea — concise bullets + visual 3D construction & adjustment diagram (NO Cost-Aware!)
    s_ki = prs.slides[7]
    clear_slide_shapes(s_ki)
    set_white_bg(s_ki)
    add_title(s_ki, "Key Idea: Explicit 3D S1.5 Middleware")
    add_bullets(
        s_ki, 0.65, 1.18, 12.05, 1.55,
        [
            ("Online 2 cm 3D Map", "Fuse multi-view RGB-D + depth-filtered VLM boxes into V_target, chassis-height V_obs, and surface normal n̂."),
            ("Zero-Render Pose Adjustment", "Score candidate SE(2) poses on GPU in 20.5 ms (visibility, clearance, reach, normal) → real 20 Hz S0 drive."),
        ],
        pt=17.5, space_after=8, title_color=NAVY
    )
    add_picture_fit(s_ki, os.path.join(FIG_DIR, "method_3d_visual.png"), 0.45, 2.72, 12.43, 4.48)

    # 6) Slide 8 (old index 8): System Overview — full-canvas visual-first system_overview_v3.png
    s_ov = prs.slides[8]
    clear_slide_shapes(s_ov)
    set_white_bg(s_ov)
    add_title(s_ov, "System Overview")
    add_picture_fit(s_ov, os.path.join(FIG_DIR, "system_overview_v3.png"), 0.25, 1.32, 12.83, 5.80)

    # 7) Slide 9 (old index 9): Core Novelty — exact original minimalist style, NO Cost-Aware
    s_cn = prs.slides[9]
    clear_slide_shapes(s_cn)
    set_white_bg(s_cn)
    add_title(s_cn, "Core Novelty")
    add_bullets(
        s_cn, 0.65, 1.85, 12.00, 4.60,
        [
            ("S2–S1–S0 Spatial Bridge", "Proves coarse arrival still breaks SOTA VLA (π0.5) & WAM (GAM), and resolves it with zero retraining."),
            ("Lightweight Explicit 3D", "Online 2 cm voxels + zero-render GPU pose scoring (20.5 ms / 49 Hz) — no 3DGS or heavy world models."),
            ("Zero-Privilege Closed Loop", "Real 20 Hz S0 wheeled-base driving + Qwen2.5-VL-3B matches Oracle segmentation across unseen kitchens."),
        ],
        pt=21.5, space_after=24, title_color=NAVY
    )

    # =========================================================================
    # Add 4 New Data Slides at the end (no delete_slide -> zero duplicate XML!)
    # =========================================================================

    # Add Motivation S2/S1/S0 -> move to index 3 (exact same clean 2-plot layout as Active Scan & Explicit 3D!)
    s_m1 = prs.slides.add_slide(blank)
    set_white_bg(s_m1)
    add_title(s_m1, "Motivation Study: S2 / S1 / S0 Coarse Arrival")
    add_picture_fit(s_m1, os.path.join(FIG_DIR, "fig0a_s2_nav_error.png"), 0.55, 1.48, 5.65, 4.05)
    add_picture_fit(s_m1, os.path.join(FIG_DIR, "fig0b_s1_collapse.png"), 6.75, 1.48, 5.65, 4.05)
    for lx, cap in [
        (0.43, "(a) S2 / ObjectNav Arrival Error (5 Kitchens)"),
        (6.63, "(b) SOTA S1 Collapse Under Arrival Error"),
    ]:
        cb = s_m1.shapes.add_textbox(Inches(lx), Inches(5.68), Inches(5.90), Inches(0.42))
        ctf = cb.text_frame
        ctf.word_wrap = True
        cp = ctf.paragraphs[0]
        cp.alignment = PP_ALIGN.CENTER
        cr = cp.add_run()
        cr.text = cap
        cr.font.name = FONT
        cr.font.size = Pt(20)
        cr.font.bold = True
        cr.font.color.rgb = NAVY
    move_slide(prs, len(prs.slides) - 1, 3)

    # Now System Overview is at index 9; Core Novelty at 10; Demo Video at 11.
    # Add 3 Experiment Slides and place at indices 10, 11, 12 (right after System Overview)

    def add_two_plot_result_slide(title_text, img_a, cap_a, img_b, cap_b, takeaway):
        sl = prs.slides.add_slide(blank)
        set_white_bg(sl)
        add_title(sl, title_text)
        add_picture_fit(sl, os.path.join(FIG_DIR, img_a), 0.55, 1.32, 5.75, 4.10)
        add_picture_fit(sl, os.path.join(FIG_DIR, img_b), 6.75, 1.32, 5.75, 4.10)
        for lx, cap in [(0.45, cap_a), (6.65, cap_b)]:
            cb = sl.shapes.add_textbox(Inches(lx), Inches(5.52), Inches(5.95), Inches(0.42))
            ctf = cb.text_frame
            ctf.word_wrap = True
            cp = ctf.paragraphs[0]
            cp.alignment = PP_ALIGN.CENTER
            cr = cp.add_run()
            cr.text = cap
            cr.font.name = FONT
            cr.font.size = Pt(19.5)
            cr.font.bold = True
            cr.font.color.rgb = NAVY
        tb = sl.shapes.add_textbox(Inches(0.55), Inches(6.28), Inches(12.23), Inches(0.55))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = takeaway
        r.font.name = FONT
        r.font.size = Pt(18.5)
        r.font.bold = True
        r.font.color.rgb = DARK
        return sl

    # Exp 1: SOTA VLA (pi0.5) & WAM (GAM)
    add_two_plot_result_slide(
        "Results: SOTA VLA (π0.5) & WAM (GAM)",
        "res1a_vla_wam_sr.png", "(a) End-to-End SR (45 Unseen Episodes)",
        "res1b_pose_reduction.png", "(b) Base Position Error Reduction",
        "S1.5 lifts frozen π0.5 (37.8% → 97.8%) and GAM (22.2% → 93.3%) with Large-error SR 0% → 100%."
    )
    move_slide(prs, len(prs.slides) - 1, 10)

    # Exp 2: Unseen RoboCasa Kitchens
    add_two_plot_result_slide(
        "Results: Unseen RoboCasa Kitchens",
        "res2a_robocasa_pooled.png", "(a) Pooled SR Across 5 Kitchens (348 Rollouts)",
        "res2b_robocasa_tasks.png", "(b) Per-Task & Multi-View Gain",
        "Across 5 unseen kitchens (348 rollouts), S1.5 lifts pooled SR from 2.3% to 19.5% (Microwave: 3.3% → 20.0%)."
    )
    move_slide(prs, len(prs.slides) - 1, 11)

    # Add Our Own Rendered 3D Mechanism Demo Video Slide right before original Demo Video (at index 13)
    demo_mp4 = "/data/yjliu/robot/NWMM/results/motivation/videos/s15_explicit_3d_mechanism_demo.mp4"
    demo_poster = "/data/yjliu/robot/NWMM/results/motivation/videos/keyframes/stage3_pose_opt.png"
    if os.path.exists(demo_mp4) and os.path.exists(demo_poster):
        s_vid = prs.slides.add_slide(blank)
        set_white_bg(s_vid)
        add_title(s_vid, "Demo: Explicit 3D Map & Pose Adjustment")
        s_vid.shapes.add_movie(
            demo_mp4,
            Inches(0.75), Inches(1.22), Inches(11.83), Inches(6.00),
            poster_frame_image=demo_poster,
            mime_type="video/mp4",
        )
        move_slide(prs, len(prs.slides) - 1, 13)

    # Audit: ZERO cost-aware
    for i, sl in enumerate(prs.slides, 1):
        for sh in sl.shapes:
            if sh.has_text_frame:
                assert "cost-aware" not in sh.text_frame.text.lower(), f"Found cost-aware on slide {i}"

    for out_p in OUT_PPTS:
        prs.save(out_p)
        print(f"Saved concise {len(prs.slides)}-slide PPT -> {out_p}")

    for i, sl in enumerate(prs.slides, 1):
        t = [sh.text_frame.text.strip().replace("\n", " | ")[:85] for sh in sl.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
        print(f"  Slide {i:2d}: {t[0] if t else '(no text)'}")


if __name__ == "__main__":
    main()
