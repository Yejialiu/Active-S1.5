import os
import json
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image

SRC_PPT = "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_15_2.pre_exp_bak.pptx"
OUT_PPTS = [
    "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_15_2.pptx",
    "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_17.pptx",
]
FIG_DIR = "/data/yjliu/robot/NWMM/results/motivation/figures"

NAVY = RGBColor(0x1D, 0x4E, 0x89)
DARK = RGBColor(0x11, 0x18, 0x27)
SLATE = RGBColor(0x37, 0x41, 0x51)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
AMBER = RGBColor(0xB4, 0x53, 0x09)
CARD_BG = RGBColor(0xF8, 0xFA, 0xFC)
CARD_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
ACCENT_BG = RGBColor(0xEF, 0xF6, 0xFF)
ACCENT_BORDER = RGBColor(0x93, 0xC5, 0xFD)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Times New Roman"


def set_slide_white_bg(slide):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE


def add_title(slide, text, subtitle=None):
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(12.2), Inches(0.68))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(34)
    r.font.bold = False
    r.font.color.rgb = DARK

    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.55), Inches(0.86), Inches(12.2), Inches(0.36))
        stf = sb.text_frame
        stf.word_wrap = True
        stf.margin_left = stf.margin_right = stf.margin_top = stf.margin_bottom = 0
        sp = stf.paragraphs[0]
        sr = sp.add_run()
        sr.text = subtitle
        sr.font.name = FONT
        sr.font.size = Pt(15.5)
        sr.font.italic = True
        sr.font.color.rgb = NAVY


def add_card(slide, left, top, width, height, title, bullets, bg=CARD_BG, border=CARD_BORDER, title_color=NAVY, body_pt=14.5):
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    rect.adjustments[0] = 0.04
    rect.fill.solid()
    rect.fill.fore_color.rgb = bg
    rect.line.color.rgb = border
    rect.line.width = Pt(1.1)

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.12), Inches(width - 0.36), Inches(height - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(6)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT
    r0.font.size = Pt(17.5)
    r0.font.bold = True
    r0.font.color.rgb = title_color

    for lead, rest in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(3.5 if body_pt <= 13.0 else 5)
        p.line_spacing = 1.08 if body_pt <= 13.0 else 1.12
        r_b = p.add_run()
        r_b.text = "• "
        r_b.font.name = FONT
        r_b.font.size = Pt(body_pt)
        r_b.font.bold = True
        r_b.font.color.rgb = title_color

        if lead:
            r_l = p.add_run()
            r_l.text = lead + ": "
            r_l.font.name = FONT
            r_l.font.size = Pt(body_pt)
            r_l.font.bold = True
            r_l.font.color.rgb = DARK

        r_r = p.add_run()
        r_r.text = rest
        r_r.font.name = FONT
        r_r.font.size = Pt(body_pt)
        r_r.font.color.rgb = SLATE


def add_picture_fit(slide, img_path, left, top, max_w, max_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = max_w / max_h
    if aspect > box_aspect:
        w = max_w
        h = max_w / aspect
    else:
        h = max_h
        w = max_h * aspect
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(img_path, Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_styled_table(slide, left, top, width, height, headers, rows, font_pt=12.5):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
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
        is_highlight = (r_idx == len(rows))
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            if is_highlight:
                cell.fill.fore_color.rgb = ACCENT_BG
            else:
                cell.fill.fore_color.rgb = WHITE if r_idx % 2 == 1 else CARD_BG
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_pt)
            r.font.bold = is_highlight or (c_idx == 0)
            r.font.color.rgb = NAVY if (is_highlight and c_idx > 0) else DARK


def move_slide(prs, old_index, new_index):
    xml_slides = prs.slides._sldIdLst
    slides = list(xml_slides)
    el = slides[old_index]
    xml_slides.remove(el)
    xml_slides.insert(new_index, el)


def build_ppt(exp9b_summary=None):
    prs = Presentation(SRC_PPT)
    blank_layout = prs.slide_layouts[6]  # Blank
    insert_at = 9  # Right after Slide 9 (System Overview), before Core Novelty & Demo Video
    added_indices = []

    # =========================================================================
    # New Slide A: Explicit 3D Model: Construction & Pose Adjustment Mechanism
    # =========================================================================
    s = prs.slides.add_slide(blank_layout)
    set_slide_white_bg(s)
    add_title(
        s,
        "Explicit 3D Model: Construction & Pose Adjustment",
        "Zero-training 2 cm sparse voxel map + GPU-batched zero-render SE(2) pose optimization (20.5 ms / 49 Hz)"
    )
    add_card(
        s, 0.55, 1.38, 6.00, 4.60,
        "1. Online Explicit 3D Construction (No 3DGS / NeRF)",
        [
            ("Active Multi-View Capture", "During short approach/scan (2–4 views), fuse onboard RGB-D + SE(3) camera poses from robot odometry."),
            ("Zero-Privilege Semantic Lifting", "S2 VLM (Qwen2.5-VL-3B) outputs 2D target bbox; foreground depth filter (35th-pct ±0.28 m) rejects background walls."),
            ("Dual Sparse Voxel & 3D Deficit Map (2 cm)", "Partition into target voxels M_target (~970 vox) and chassis-height obstacle voxels M_obs (z ∈ [0.05, 0.70 m]); track per-voxel viewing angles as a task-driven 3D deficit map."),
            ("Online Geometry Extraction", "Compute target 3D centroid + 2D PCA surface normal n̂ directly from M_target; zero offline training or rendering."),
        ],
        bg=CARD_BG, border=CARD_BORDER, title_color=NAVY, body_pt=14.2
    )
    add_card(
        s, 6.78, 1.38, 6.00, 4.60,
        "2. How the 3D Model Adjusts Base Pose (S1.5 → S0)",
        [
            ("Candidate SE(2) Grid", "Generate feasible base poses p = (x, y, θ) around M_target; prune chassis collisions against M_obs + tangential detour backtracking if blocked."),
            ("Zero-Render 3D Execution Trigger (20.5 ms)", "Project M_target into each candidate's camera frustum in one GPU batch; compute 4-term score: Visibility + Collision Clearance + Monotonic Basin Prior + PCA Normal Alignment."),
            ("Best-Pose Retention & Early Stop", "Lock best verified pose p* across scan steps; stop scanning once target voxel visibility & uncertainty converge."),
            ("Real Physical S0 Execution (20 Hz)", "Drive wheeled base via closed-loop body-frame velocity (vx, vy, wz) to p* (residual ~8 cm / 0°), then hand off to frozen S1."),
        ],
        bg=CARD_BG, border=CARD_BORDER, title_color=TEAL, body_pt=14.2
    )
    add_card(
        s, 0.55, 6.16, 12.23, 1.05,
        "Key Distinction vs. 3DGS (Mobi-π) & Heavy World Models (V-JEPA2)",
        [
            ("40×–1000× Lighter & Instant", "Zero per-scene Gaussian optimization (vs. minutes in 3DGS) and zero pixel-level rollouts; 20.5 ms GPU planning runs live at 49 Hz on a single edge GPU."),
        ],
        bg=ACCENT_BG, border=ACCENT_BORDER, title_color=NAVY, body_pt=14.0
    )
    added_indices.append(len(prs.slides) - 1)

    # =========================================================================
    # New Slide B: S2 / S1 / S0 Hierarchical Architecture & Coarse-Arrival Study
    # =========================================================================
    s = prs.slides.add_slide(blank_layout)
    set_slide_white_bg(s)
    add_title(
        s,
        "Does Coarse Arrival Persist Under S2 / S1 / S0?",
        "Exp 6A & 6B: Even SOTA ObjectNav + SOTA 3B VLA (OpenPI π0.5) & 14 GB WAM (GAM) collapse at 35–42 cm error"
    )
    add_picture_fit(s, os.path.join(FIG_DIR, "fig6_sota_nav_plus_sota_vla_wam.png"), 0.48, 1.30, 12.37, 3.80)
    add_card(
        s, 0.55, 5.18, 12.23, 2.02,
        "Why S2 → S1 → S0 Still Requires Our S1.5 Spatial Grounding Layer",
        [
            ("S2 (Cloud GPT / VLM, 0.2–1 Hz)", "Semantic planning & ObjectNav stop at 0.6–1.0 m, leaving 34.1–39.9 cm / 22.6°–29.7° error across 5 unseen kitchens (Exp 6A)."),
            ("S1 (Local VLA / WAM, 5–20 Hz)", "Tight ~15–20 cm execution basin: beyond ~30 cm, both OpenPI π0.5 (3B) and GAM (14 GB) collapse to 0.0% SR (Exp 6B)."),
            ("S1.5 → S0 Bridge (Ours)", "S1.5 turns S2's target label + onboard RGB-D into a 2 cm 3D map and drives S0 (20 Hz base) straight into S1's basin (93.3%–97.8% SR)."),
        ],
        bg=CARD_BG, border=CARD_BORDER, title_color=NAVY, body_pt=12.6
    )
    added_indices.append(len(prs.slides) - 1)

    # =========================================================================
    # New Slide C: Validation on SOTA VLA (pi0.5) & WAM (GAM) (Exp 5 & 6B)
    # =========================================================================
    s = prs.slides.add_slide(blank_layout)
    set_slide_white_bg(s)
    add_title(
        s,
        "End-to-End Validation: SOTA VLA (π0.5) & WAM (GAM)",
        "Exact same 45 unseen LIBERO-Spatial episodes (5 tasks × 3 error regimes × 3 trials); zero policy fine-tuning"
    )
    add_picture_fit(s, os.path.join(FIG_DIR, "fig5_sota_wam_gam_e2e.png"), 0.50, 1.32, 12.33, 3.65)
    add_styled_table(
        s, 0.55, 5.12, 12.23, 2.05,
        ["Frozen S1 Policy", "Method", "Small (~15 cm)", "Medium (~30 cm)", "Large (~42 cm)", "Overall SR (N=45)", "Final Pose Err"],
        [
            ["GAM (14 GB WAM)", "S2 Direct", "53.3% (8/15)", "13.3% (2/15)", "0.0% (0/15)", "22.2% (10/45)", "29.7 cm / 25.9°"],
            ["GAM (14 GB WAM)", "S2 + S1.5 (Ours)", "93.3% (14/15)", "86.7% (13/15)", "100.0% (15/15)", "93.3% (42/45)", "3.3 cm / 2.7°"],
            ["OpenPI π0.5 (3B VLA)", "S2 Direct", "86.7% (13/15)", "26.7% (4/15)", "0.0% (0/15)", "37.8% (17/45)", "29.7 cm / 25.9°"],
            ["OpenPI π0.5 (3B VLA)", "S2 + S1.5 (Ours)", "100.0% (15/15)", "93.3% (14/15)", "100.0% (15/15)", "97.8% (44/45)", "3.3 cm / 2.7°"],
        ],
        font_pt=12.5
    )
    added_indices.append(len(prs.slides) - 1)

    # =========================================================================
    # New Slide D: Validation on Unseen RoboCasa Kitchens (Exp 4)
    # =========================================================================
    s = prs.slides.add_slide(blank_layout)
    set_slide_white_bg(s)
    add_title(
        s,
        "End-to-End Validation on Unseen RoboCasa Kitchens",
        "Exp 4: 348 real rollouts across 5 unseen kitchens (Layouts 1, 4, 7, 8, 9), frozen bc_xfmr & bc_xfmr_nav"
    )
    add_picture_fit(s, os.path.join(FIG_DIR, "fig4_e2e_s2_s15_s1_validation.png"), 0.50, 1.32, 12.33, 4.35)

    cards_d = [
        ("8.5× Pooled SR Gain", "S2 Direct 2.3% → BestView 9.2% → Single-View 14.9% → S1.5-Full 19.5% across 348 rollouts.", NAVY),
        ("CloseSingleDoor (bc_xfmr)", "0.0% → 28.6% SR; base positioning error slashed from 39.3 cm down to 2.3 cm.", TEAL),
        ("Multi-View Beats Single-View 6×", "On TurnOnMicrowave, S1.5-Full achieves 20.0% vs. Single-View 3.3% (Direct 0.0%).", AMBER),
    ]
    for idx, (ct, cb, col) in enumerate(cards_d):
        add_card(s, 0.55 + idx * 4.15, 5.82, 3.93, 1.35, ct, [("", cb)], bg=CARD_BG, border=CARD_BORDER, title_color=col, body_pt=13.0)
    added_indices.append(len(prs.slides) - 1)

    # =========================================================================
    # New Slide E: Real-Time, Zero-Teleport & Zero-Privilege System (Exp 7–9)
    # =========================================================================
    s = prs.slides.add_slide(blank_layout)
    set_slide_white_bg(s)
    add_title(
        s,
        "Real-Time, Zero-Teleport & Zero-Privilege System (Exp 7–9)",
        "Removing every simulator privilege: 39.7× GPU speedup + real 20 Hz S0 base driving + real Qwen2.5-VL-3B"
    )
    add_picture_fit(s, os.path.join(FIG_DIR, "fig7_system_upgrades_exp7_8_9.png"), 0.48, 1.32, 12.37, 3.88)

    if exp9b_summary:
        exp9_bullet = (
            "Zero-Privilege VLM + Real S0 (Exp 9 & 9b)",
            f"Real Qwen2.5-VL-3B matches Oracle-Seg on 28 paired episodes (28.6% vs. 28.6%; Med+Large 44.4%, med err 8.7 cm, plan 23.6 ms); Exp 9b FOV step-back cuts close-range 3D centroid err 65.5→{exp9b_summary['exp9b_small_c_err_cm']:.1f} cm & pose err 33.9→{exp9b_summary['exp9b_small_err_cm']:.1f} cm."
        )
    else:
        exp9_bullet = (
            "Zero-Privilege VLM + Real S0 (Exp 9)",
            "Replacing simulator geom_id with Qwen2.5-VL-3B matches Oracle-Seg on 28 paired episodes (28.6% vs. 28.6%; Medium+Large coarse arrivals 44.4%, median final error 8.7 cm, plan 23.6 ms)."
        )

    add_card(
        s, 0.55, 5.24, 12.23, 1.98,
        "Engineering & Deployment Milestones (P0 → P1 → Zero-Privilege E2E)",
        [
            ("P0 Real-Time GPU Scoring (Exp 7)", "Vectorized 3D projection + online 2D PCA normal + monotonic basin prior: 814.8 ms → 20.5 ms (39.7×, 49 Hz); bc_xfmr_nav error 35.9 cm → 5.7 cm."),
            ("P1 Tangential Detour & Real 20 Hz S0 Drive (Exp 8)", "LIBERO-90 collision-blocked 80% → 4% (loose SR 92% → 100%); RoboCasa real wheeled-base drive hits 31.0% SR (beats teleport 20.7%, S0 tracking residual 7.9 cm)."),
            exp9_bullet,
        ],
        bg=CARD_BG, border=CARD_BORDER, title_color=NAVY, body_pt=12.4
    )
    added_indices.append(len(prs.slides) - 1)

    # Reorder added slides to right after Slide 9 (index 8), before Core Novelty & Demo Video
    for offset, old_idx in enumerate(added_indices):
        move_slide(prs, old_idx, insert_at + offset)

    for out_p in OUT_PPTS:
        prs.save(out_p)
        print(f"Saved updated PPT with {len(prs.slides)} slides -> {out_p}")


if __name__ == "__main__":
    exp9b_path = "/data/yjliu/robot/NWMM/results/motivation/exp9b_summary.json"
    summary = json.load(open(exp9b_path)) if os.path.exists(exp9b_path) else None
    build_ppt(summary)
