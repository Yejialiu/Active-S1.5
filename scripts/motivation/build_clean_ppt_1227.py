"""
Rebuild `Yejia_Liu_Active_Sensing_Mobilization_System_12_27.pptx` following the
`academic-ppt-design` skill:
  - Pure white background, single-line non-overlapping titles
  - Drastically reduced on-slide text, zero algebraic formulas
  - Borderless MoViD-style overview diagram & clean experiment charts
  - Crystal-clear third-person HD comparison demo video
  - Updated, natural conversational Chinese+English speaker scripts written
    directly into EVERY slide's PowerPoint Speaker Notes pane + Markdown file.
"""
import os
import shutil
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

import build_routeA_figures_and_ppt as RA

FIG_DIR = "/data/yjliu/robot/NWMM/docs/figures/active_sensing_ppt"
SRC_PPT = "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_22.pptx"
DST_PPT = "/data/yjliu/robot/NWMM/ppt/Yejia_Liu_Active_Sensing_Mobilization_System_12_27.pptx"
SCRIPT_MD = "/data/yjliu/robot/NWMM/docs/ppt_speaking_script_1227.md"

FIG_ARCH = os.path.join(FIG_DIR, "system_overview_v5_clean.png")
FIG_PI05_E2E = os.path.join(FIG_DIR, "fig_pi05_e2e_clean.png")
FIG_PI05_SHIFT = os.path.join(FIG_DIR, "fig_pi05_shift_clean.png")
FIG_PI05_ZT = os.path.join(FIG_DIR, "fig_pi05_zt_d3_clean.png")
FIG_KEY = os.path.join(FIG_DIR, "key_idea_3d_pipeline.png")

DEMO_MP4 = "/data/yjliu/robot/NWMM/results/motivation/videos/pi05_zero_train_demo.mp4"
DEMO_POSTER = "/data/yjliu/robot/NWMM/results/motivation/videos/keyframes_pi05_demo/stage2b_pi05_pass.png"

FONT = "Georgia"
NAVY = RGBColor(0x1D, 0x4E, 0x89)
DARK = RGBColor(0x0F, 0x17, 0x2A)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
MINT_BG = RGBColor(0xEF, 0xF8, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def add_single_line_title(sl, text, pt=31):
    tb = sl.shapes.add_textbox(Inches(0.60), Inches(0.28), Inches(12.15), Inches(0.68))
    tf = tb.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(pt)
    r.font.color.rgb = DARK


def add_takeaway(sl, text, y=6.32, pt=15.0, color=DARK):
    tb = sl.shapes.add_textbox(Inches(0.50), Inches(y), Inches(12.33), Inches(0.62))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(pt)
    r.font.bold = True
    r.font.color.rgb = color


from copy import deepcopy


def set_notes(sl, text, template_notes_sps=None):
    ns = sl.notes_slide
    tf = ns.notes_text_frame
    if tf is None and template_notes_sps:
        existing_ids = {
            el.attrib.get("id")
            for el in ns.shapes._spTree.iter()
            if el.tag.endswith("}cNvPr")
        }
        for sp_el in template_notes_sps:
            c_el = deepcopy(sp_el)
            # Ensure no duplicate shape id
            for node in c_el.iter():
                if node.tag.endswith("}cNvPr") and node.attrib.get("id") in existing_ids:
                    new_id = str(max((int(x) for x in existing_ids if x.isdigit()), default=1) + 1)
                    node.attrib["id"] = new_id
                    existing_ids.add(new_id)
            ns.shapes._spTree.append(c_el)
        tf = ns.notes_text_frame
    if tf is not None:
        tf.clear()
        tf.text = text.strip()


SPEAKER_NOTES = [
    # Slide 1
    (
        "Slide 1: Title",
        "各位老师好，今天汇报我们在移动机器人 Active-Sensing Mobilization 上的最新进展。\n\n"
        "结合上周两位老师的建议，这周我主要推进了四件事：第一，把定位收束到 100% 端侧 Local 的轻量 3D 空间智能层；"
        "第二，正面补充了和无 S1 的 RUA（Skydive / ORA / StreamRUA）、英伟达端侧全栈 SuperSONIC 以及 π1 的系统定位对比；"
        "第三，把 S1.5 的核心设计收束成统一的三模块零训练空间耦合——直接利用主动物理视角变化提取冻结 S1 隐含的空间知识（在 RoboCasa 和 π0.5 上零训练达到 0.812 和 0.912 AUROC）；"
        "第四，用我们自己的零特权系统重录了对应新版三模块设计的第三人称对比 Demo。"
    ),
    # Slide 2
    (
        "Slide 2: Background",
        "先看 Background。上次讨论李老师提了一个特别关键的问题：如果现在有新范式干脆不用 S1，那 S2 和 S1 之间的 Gap 还在不在？\n\n"
        "我们分析并实测之后发现，这个鸿沟本质上是 2D 视觉语义空间到机器人 3D 物理操作空间之间的 Embodiment Gap。"
        "高层 S2（比如 VLM 或视频基模）很擅长泛化语义，但在未见场景里停得不够准，普遍偏 35 到 40 cm，近距离还会被遮挡或者把背景墙框进来。\n\n"
        "这直接导致冻结的 S1 策略（比如 π0.5、GAM）离开大约 15 cm 的操作盆地成功率直接掉到 0%；"
        "而不用 S1 的云端 RUA 范式也面临云端依赖、单步推理慢以及缺少显式 3D 底盘优化的问题。\n\n"
        "所以我们的定位非常明确：不做云端重算，专注端侧 Local 优化——做一个不到 2 GB 显存、~20 ms 零渲染、零重训的显式 3D 空间智能层 S1.5，纯端侧跑通。"
    ),
    # Slide 3
    (
        "Slide 3: Related Work",
        "相关工作主要分三类。\n\n"
        "第一类是 N2M，它在导航和操作之间学一个静态的位姿先验，但它是从历史 rollout 学的，部署时不会看当前场景的实时遮挡。\n"
        "第二类是 Mobi-π，每换一个新场景要先花几分钟建 3DGS，再逐个渲染候选视角给策略打分，在线太慢，而且是单次开环执行，中途偏了救不回来。\n"
        "第三类启发我们的是 MobiCom 的主动调角感知（αLiDAR、SmartLiDAR、PanoRadar），通过物理移动传感器视角去补全被遮挡的 3D 几何。我们把这个思路带到了移动操作里。"
    ),
    # Slide 4
    (
        "Slide 4: Positioning vs. Embodied AI Paradigms",
        "这一页把我们放在当前五类主流具身范式里做正面对比。\n\n"
        "第一行是不用 S1 的 RUA 范式（如 Skydive / GPT-Ada 以及开源代表 ORA / StreamRUA）：它在固定底座桌面任务上靠多轮视觉推理与写代码/流式纠偏很强，但在移动操作上有三个真实短板：① 强依赖云端大模型（断网 0%），且端到端耗时慢——开源实测单步决策约 0.7–1.3 s、单条任务普遍 25 s 到数分钟；② 缺少显式度量 3D 底盘可行域优化；③ 遇到精细接触难任务时（比如 StreamRUA 在 LIBERO-PRO 上）自己也不得不回退调用 π0.5（S1）。\n"
        "第二行是英伟达的 SuperSONIC：不是不要 S1，而是把导航、地形和操作全栈统一重训进单个大 S1（Qwen3.5-9B 或 GR00T 2，配 TAPNext++ 2D 点追踪）+ 50 Hz 全身 RL 控制器 S0（Motion/Intention Token）。它纯端侧跑在 Jetson Thor 上很强，但代价是 256 张 GPU、1 万多小时 Sim+Real 数据从头统一训练，无法零成本复用现成冻结策略。\n"
        "第三行是动作原生 VLA/WAM（π1、π0.5、GAM）：接触控制很强，但非常吃底盘相对位置，42 cm 粗到达下直接 0%，它们正是 S1.5 最直接赋能的下游。\n"
        "第四行 Mobi-π/N2M 要么离线 3DGS 太慢，要么盲于实时遮挡。\n\n"
        "最后一行是我们的 S1.5 Shared Spatial Intelligence：面向模块化、零重训复用冻结 S1 的场景，100% 端侧（<2 GB 显存）、在线 2 cm 稀疏体素，用 ~20 ms 零训练底盘对齐把 π0.5 直接拉到 97.8%。"
    ),
    # Slide 5
    (
        "Slide 5: Motivation Study — Coarse Arrival",
        "下面用三组 Motivation 实验把问题钉死。第一组看粗到达（Coarse Arrival）到底有多严重。\n\n"
        "左边图 (a) 是在 5 个未见 RoboCasa 厨房测的两种导航模型：前面三根是标准语义导航 ObjectNav（2D 占据图 + A* 规划，走到离目标小于停止阈值 d 且可见就停），"
        "哪怕把阈值收紧到贴着柜子的 0.6 m，底盘离最佳操作点依然有 34 到 40 cm 误差，远超虚线标出的 ~15 cm 操作盆地；最后一根是 1500 条演示训出来的端到端导航策略 BC-Nav，跨新厨房误差高达 125 cm。\n\n"
        "右边图 (b) 看这个误差对最强冻结 S1 的打击：在 LIBERO-Spatial 未见任务上，3B 的 VLA（OpenPI π0.5）和 14 GB 的 WAM（GAM）在 17 cm 时还能做，但一到 42 cm 粗到达偏移，两个模型全部掉到 0%。"
    ),
    # Slide 6
    (
        "Slide 6: Motivation Study — Active Scan",
        "第二组 Motivation 看两件事：不同策略的盆地有多窄，以及遇到遮挡时主动多视角扫描有没有用。\n\n"
        "左边这张曲线图跨了四类策略——VLA（π0.5）、WAM（GAM）、BC-Nav 和 BC-Transformer。可以看到所有策略离开目标位姿 20 到 30 cm 后成功率都断崖式下跌，说明这并不是某一个模型的毛病，而是固定底座训练带来的共性问题。\n\n"
        "右边这张图看有遮挡时的主动感知：相比直着往前走（Straight approach）或者死板绕圈（Fixed orbit），我们的 Active scan 走 3 步就把被遮挡目标的 3D 可见覆盖率从 34.7% 拉到 52.2%，而且 4/5 新厨房里“视野最开阔的观察点”反而是操作失败的点，所以感知和执行必须分开优化。"
    ),
    # Slide 7
    (
        "Slide 7: Motivation Study — Explicit 3D",
        "第三组 Motivation 回答：既然要给底盘选一个最适合 S1 执行的位姿，应该用 2D RGB 特征、重型视频世界模型，还是轻量的 Explicit 3D？\n\n"
        "左边图 (a) 测的是跨新厨房预测操作成功率的 AUC。在见过的厨房里三种表征都很高，但一换到新厨房（橙色柱子），2D RGB 特征直接崩到 0.28，16 GB 的 V-JEPA2 也掉到 0.58（而且算一个候选点就要 111 ms），只有我们的轻量 Explicit 3D 保持在 0.81，几乎零衰减。\n\n"
        "右边图 (b) 是实际拿 Top-1 选出来的位姿去跑新厨房任务：随机位姿 17.9%，选视野最好的 Best view 只有 20%，V-JEPA2 是 60%，而我们的 Explicit 3D 直接做到 80%。"
    ),
    # Slide 8
    (
        "Slide 8: Two Core Challenges",
        "按杨老师的建议，我们把挑战收敛成最核心的两个：\n\n"
        "第一个是如何零重训地把冻结 S1 隐含的空间知识挖掘出来、实现自然双向耦合。后面消融会证明，只按纯 3D 几何摆位成功率是 0%；同时单视角下冻结 S1 又容易 OOD 过度自信。"
        "因此核心难点在于：不重训 S1、也不依赖外挂大模型，在共享 3D 空间里通过主动物理视角变化，把 S2 语义、S1 动作意图与 3D 几何统一起来，自然判断就绪度并指引底盘移动。\n\n"
        "第二个是端侧实时轻量与自主鲁棒。不依赖云端视频流、不做慢速 3DGS 和在线渲染，在不到 2 GB 显存内把底盘优化压到 ~20 ms，同时在 S2 掉线甚至无 S2 时都能纯端侧安全运行。"
    ),
    # Slide 9
    (
        "Slide 9: Problem Formulation",
        "把问题定义说清楚，不绑死任何特定下游策略。\n\n"
        "输入就是 S2 停下来的粗到达位姿、机器人机载 RGB-D、目标语义标签、里程计，以及任意一个冻结不重训的 S1 策略。\n"
        "输出是在线维护的 Policy-Grounded 2 cm 3D 体素图，以及经过跨视角一致性和碰撞验证的目标底盘位姿。\n"
        "目标很简单：不重训下游 S1，只靠主动视角变化与 20 Hz 移动底盘把冻结策略送进它的高效执行盆地。\n"
        "全程守住四条硬约束：零 3DGS、零在线图像渲染、零仿真器特权、实时 25 ms 以内且 100% 无碰撞。"
    ),
    # Slide 10
    (
        "Slide 10: Key Idea",
        "这一页讲清楚我们的核心思路：怎么在共享 3D 空间里把 S2 语义和冻结 S1 的动作意图结合起来。\n\n"
        "第一步是在线建 Policy-Grounded 2 cm 3D 地图：拿到 VLM 给的 2D 框后，先按前景深度过滤剔掉背景墙，把多视角 RGB-D 点云融进 2 cm 稀疏体素；同时把冻结 S1 的多视角预测动作射线也投进同一张 3D 地图，交汇锁定真正的 3D 操作区（Affordance）和表面法向。\n\n"
        "第二步是跨视角一致性检验与零训练底盘优化：通过主动物理视角变化检验 S1 预测轨迹在世界 3D 坐标下是否收敛到目标区域，然后在共享 3D 地图上剔除碰撞后做 ~20 ms 零渲染 GPU 位姿优化与在线策略响应微调，驱动 20 Hz 真实底盘开进盆地，再交给冻结 S1 执行。"
    ),
    # Slide 11
    (
        "Slide 11: System Overview",
        "这张系统架构图把整个 S1.5 收束成共享 3D 空间智能的三个连续设计模块（全部基于同一张持久 3D 地图，无需重训 S1）：\n\n"
        "模块 1（Policy-Grounded 3D Spatial Memory）：回答“操作什么、在哪操作”。把 S2 语义点云、RGB-D 障碍物与冻结 S1 的预测动作射线投进同一张 2 cm 持久 3D 地图，在线提取 3D 操作区域（Affordance Slot）与表面法向，并同步审计 S2 近距误检。\n"
        "模块 2（Cross-View Policy Consistency）：回答“冻结 S1 准备好了吗”。利用机器人主动扫描时的多视角物理移动，把不同视角下 S1 预测轨迹投到世界 3D 坐标系——若收敛到目标区域说明进入盆地（✓），若发散或偏离目标说明处于分布偏移（×），无需额外训练分类器。\n"
        "模块 3（Policy-Responsive Base Mobilization）：回答“底盘该怎么动”。在共享 3D 地图上剔除碰撞后做零渲染 GPU 位姿优化，结合在线策略响应微调将底盘精准送入盆地，执行期辅以距离门控 3D 引导，并通过底部统一物理反馈回路应对里程计打滑。"
    ),
    # Slide 12 (Upgraded to 3-Design Zero-Training Spatial Coupling on π0.5)
    (
        "Slide 12: Three-Module Zero-Training Spatial Coupling",
        "这一页把刚刚 Overview 里的三个核心设计摊开讲清楚——全部在 3B 冻结 VLA（OpenPI π0.5）上实现零重训耦合：\n\n"
        "第一，Design 1：Policy-Grounded 3D Spatial Memory（S2 ↔ Map ↔ S1）。把 S2 语义框、RGB-D 障碍物与冻结 π0.5 的多步预测动作轨迹投进同一 2 cm 持久 3D 空间，锁定真正要操作的 3D Affordance 区域与表面法向。\n"
        "第二，Design 2：Cross-View & Flow-Matching Policy Consistency（S1 ↔ Map）。直接读取冻结 π0.5 原生的 Flow-Matching Chunk 方差（AUROC 0.861）与预测轨迹到 3D 目标槽位的 3D Target Coverage（AUROC 0.912），零训练精准判别当前是否进入操作盆地。\n"
        "第三，Design 3：Policy-Responsive Base Mobilization（Map ↔ S0 ↔ S1）。在共享 3D 地图上剔除碰撞后，用 π0.5 自己的零训练策略响应打分在线优选底盘位姿，0 训练探针、0 真值位姿就把总成功率从 43.3% 拉到 96.7%（大偏差档 10% → 100%），直接追平有先验的完整 S1.5（97.8%）。"
    ),
    # Slide 13 (Results 1: π0.5 End-to-End Performance — Exp 6B)
    (
        "Slide 13: Results — 3B VLA (π0.5) End-to-End",
        "下面所有实验结果全部聚焦在 3B SOTA VLA（OpenPI π0.5）上。第一组在 LIBERO-Spatial 的 5 个严格未见任务、45 条粗到达 episode 上测试完整 S1.5 对冻结 π0.5 的赋能效果。\n\n"
        "看左边图 (a)：直接从 S2 粗到达执行，π0.5 总成功率只有 37.8%（17/45），在中偏差档掉到 26.7%，大偏差档（~42 cm）直接 0%。加上我们的 S1.5 后，不改一行权重，总成功率拉到 97.8%（44/45），大偏差档直接从 0% 飙到 100%。\n\n"
        "右边图 (b) 可以看到原因：不管初始粗到达偏了 16.8 cm、29.8 cm 还是 42.4 cm，S1.5 都稳定把底盘误差压进 5 cm 以内（大偏差档 42.4 cm 压到 2.1 cm）。"
    ),
    # Slide 14 (Results 2: π0.5 Zero-Training Shift Detection — Exp 19A)
    (
        "Slide 14: Results — Zero-Training Shift Detection on π0.5",
        "第二组实验直接回答：能不能完全去掉外挂分类器，零训练判别冻结 π0.5 是否偏离了操作盆地？我们在 5 个未见任务（30 条真实闭环 rollout）上做了零训练实证。\n\n"
        "看左边图 (a)：只看单帧 Map–Policy 余弦只有 0.468（接近随机）；而直接读冻结 π0.5 原生的 Flow-Matching Action-Chunk 方差，预测真实任务成功的 AUROC 就高达 0.861（盆地内 0.850）；把 π0.5 的多步预测轨迹投进共享 3D 地图算 3D Target Coverage，预测真实任务成功的 AUROC 更是达到 0.912（盆地内 0.925）！\n\n"
        "看右边图 (b) 可以直观看到物理机理：在 0–8 cm 盆地内（100% 成功），π0.5 的 Flow 方差很低且稳定；一旦偏移到 30–40 cm（0% 成功），Flow 方差立刻暴涨到 43.5×10⁻⁵，零训练即可精准触发底盘重对齐。"
    ),
    # Slide 15 (Results 3: π0.5 100% Zero-Training Design 3 E2E — Exp 21 v3)
    (
        "Slide 15: Results — 100% Zero-Training Design 3 on π0.5",
        "第三组实验把刚刚的发现直接跑成 100% 零训练的端到端闭环：彻底去掉任何训练探针、Pose Teacher 和真值位姿，仅靠共享 3D 桌面/物体几何加上冻结 π0.5 自己的 Flow 方差与 3D Target Coverage 在线优选底盘位姿。\n\n"
        "看左边图 (a)：在 5 个未见任务、30 条真实闭环 episode 上，完全零训练的 Design 3 把 π0.5 的总成功率从 43.3%（13/30）一路拉到 96.7%（29/30），小偏差档和大偏差档双双做到 100.0%（大偏差档 10% → 100%），直接追平完整有先验 S1.5（97.8%）！\n\n"
        "右边图 (b) 显示平均底盘误差从 28.9 cm 精准压到 6.4 cm（大偏差档 41.1 cm 压到 7.1 cm），彻底验证了仅靠冻结 VLA 自身的隐含空间知识就能在零训练下完成高精度移动操作对齐。"
    ),
    # Slide 16 (Core Contributions)
    (
        "Slide 16: Core Contributions",
        "最后总结三点核心贡献：\n\n"
        "第一，实证了移动操作中 S2 到 3B VLA（π0.5）的物理具身鸿沟：42 cm 粗到达直接让冻结 π0.5 掉到 0%，而零重训 S1.5 将其总成功率从 37.8% 拉到 97.8%（大误差档 0% → 100%）。\n"
        "第二，提出了基于共享 3D 空间智能的三模块零训练耦合：利用冻结 π0.5 原生 Flow-Matching Chunk 方差（0.861 AUROC）与 3D 轨迹覆盖度（0.912 AUROC），在 0 训练探针、0 真值位姿下把端到端成功率从 43.3% 拉到 96.7%（大偏差档 10% → 100%，底盘误差压至 6.4 cm）。\n"
        "第三，实现了 100% 端侧轻量架构（<2 GB 显存、~20 ms 零渲染优化），无需云端重算或策略重训即可无缝赋能冻结 VLA。"
    ),
    # Slide 17 (Demo)
    (
        "Slide 17: Demo",
        "最后放一段在 LIBERO-Spatial 未见任务上录制的 3B VLA（OpenPI π0.5）两阶段高清对比 Demo，全程 100% 零训练、零真值位姿：\n\n"
        "第一段红色是 Standard S2 + 冻结 π0.5 直接执行：底盘偏离 39 cm，中图可以看到 π0.5 预测的多步 3D 动作轨迹（红色）明显发散偏离黑碗，最终机械臂抓空失败。\n"
        "第二段青绿色回到同一起点开启我们的 S1.5 Shared Spatial Intelligence（0-Train）：首先 Design 1+2 读取冻结 π0.5 自身的高 Flow-Matching 方差自动检测到处于 OOD 偏移，并在共享 3D 桌面地图上零训练锁定安全目标位姿 p*；接着 Design 3 把底盘误差从 39 cm 压进 14 cm 盆地内，π0.5 的 Flow 方差显著下降、预测轨迹精准收敛到黑碗，最终冻结 π0.5 稳稳抓起黑碗放进盘子（PASS · Bowl Placed）。谢谢各位老师！"
    ),
]


def build_clean_ppt():
    shutil.copy2(SRC_PPT, DST_PPT)
    prs = Presentation(DST_PPT)
    blank = prs.slide_layouts[6]

    # 1) Slide 2 (idx 1): Concise Background
    s_bg = prs.slides[1]
    RA.clear_slide(s_bg)
    RA.set_white_bg(s_bg)
    add_single_line_title(s_bg, "Background: Semantic-to-Physical Gap")
    RA.add_bullets(
        s_bg, 0.65, 1.65, 12.00, 4.90,
        [
            ("2D Semantics ≠ 3D Execution", "High-level S2 models stop ~35–40 cm off with live occlusions in unseen scenes."),
            ("Execution & Cloud Limits", "Frozen VLA/WAM drop to 0% off-basin; cloud RUA lacks on-device 3D base opt."),
            ("Our Focus — Edge 3D Spatial Layer", "Lightweight (<2 GB, ~20 ms), zero-retrain 3D intelligence running 100% on-device."),
        ],
        pt=22.0, space_after=28
    )

    # 2) Slide 7 (idx 6 -> becomes Slide 8 after inserting Positioning at idx 3): Two Core Challenges
    s_ch = prs.slides[6]
    RA.clear_slide(s_ch)
    RA.set_white_bg(s_ch)
    add_single_line_title(s_ch, "Two Core Challenges")
    RA.add_bullets(
        s_ch, 0.65, 1.75, 12.00, 4.70,
        [
            ("1. Zero-Retrain Spatial Coupling", "Pure 3D geometry fails (0% SR) and single-view S1 is overconfident; must reveal S1's implicit 3D knowledge via physical viewpoint changes."),
            ("2. Real-Time On-Device Mobilization", "No cloud streaming or slow 3DGS — optimize base pose in ~20 ms (<2 GB VRAM) and survive S2 dropouts or Zero-S2 mode."),
        ],
        pt=21.5, space_after=34
    )

    # 3) Slide 8 (idx 7 -> becomes Slide 9): Problem Formulation (ZERO ALGEBRA!)
    s_pf = prs.slides[7]
    RA.clear_slide(s_pf)
    RA.set_white_bg(s_pf)
    add_single_line_title(s_pf, "Problem Formulation")
    RA.add_bullets(
        s_pf, 0.65, 1.60, 12.00, 5.00,
        [
            ("Input", "Coarse arrival pose, onboard RGB-D, target label, odometry, and frozen S1 policy."),
            ("Output", "Online 2 cm 3D voxel map and verified collision-free target base pose."),
            ("Objective", "Drive the mobile base into S1's execution basin with zero policy retraining."),
            ("Constraints", "Zero 3DGS, zero online rendering, zero simulator privilege, real-time (<25 ms)."),
        ],
        pt=21.5, space_after=24
    )

    # 4) Slide 9 (idx 8 -> becomes Slide 10): Key Idea (keep existing borderless diagram, update text only!)
    s_ki = prs.slides[8]
    for sp in list(s_ki.shapes):
        if sp.has_text_frame:
            el = sp._element
            el.getparent().remove(el)
    RA.set_white_bg(s_ki)
    add_single_line_title(s_ki, "Key Idea: Policy-Grounded 3D Spatial Intelligence")
    RA.add_bullets(
        s_ki, 0.65, 1.15, 12.00, 1.55,
        [
            ("Policy-Grounded 3D Map", "Fuse S2 boxes, RGB-D voxels, and frozen S1 action rays into a 2 cm 3D affordance map."),
            ("Zero-Train Active Mobilization", "Verify cross-view S1 consistency and optimize collision-free base pose on GPU in ~20 ms."),
        ],
        pt=17.5, space_after=10
    )

    # 5) Slide 10 (idx 9 -> becomes Slide 11): Borderless MoViD-Style System Overview
    s_ov = prs.slides[9]
    RA.clear_slide(s_ov)
    RA.set_white_bg(s_ov)
    add_single_line_title(s_ov, "System Overview: S1.5 Shared Spatial Intelligence")
    RA.add_picture_fit(s_ov, FIG_ARCH, 0.24, 1.22, 12.85, 5.82)

    # 6) Replace old Results 1 & 2 (idx 10 & 11) with clean 100% OpenPI π0.5 Results!
    s_r1 = prs.slides[10]
    RA.clear_slide(s_r1)
    RA.set_white_bg(s_r1)
    add_single_line_title(s_r1, "Results: 3B VLA (π0.5) End-to-End Performance")
    RA.add_picture_fit(s_r1, FIG_PI05_E2E, 0.35, 1.22, 12.63, 4.82)
    add_takeaway(
        s_r1,
        "With zero weight updates, S1.5 lifts frozen π0.5 from 37.8% to 97.8% (large-shift SR: 0% → 100%; err: 42.4 → 2.1 cm).",
        y=6.28, pt=14.4, color=DARK
    )

    s_r2 = prs.slides[11]
    RA.clear_slide(s_r2)
    RA.set_white_bg(s_r2)
    add_single_line_title(s_r2, "Results: Zero-Training Shift Detection on π0.5")
    RA.add_picture_fit(s_r2, FIG_PI05_SHIFT, 0.35, 1.22, 12.63, 4.82)
    add_takeaway(
        s_r2,
        "On frozen π0.5 (30 real rollouts), Flow Chunk Var (0.861) & 3D Target Coverage (0.912) predict real task success with zero training.",
        y=6.28, pt=14.0, color=NAVY
    )

    # 7) Delete BOTH old demo slides (idx 14 & idx 13) so ZERO stale <p:timing> or old media1.mp4 remains!
    if len(prs.slides) >= 15:
        RA.delete_slide(prs, 14)
    if len(prs.slides) >= 14:
        RA.delete_slide(prs, 13)

    # Add a brand-new, 100% clean blank slide for our upgraded 2-Stage π0.5 Demo video (becomes Slide 17)
    s_demo = prs.slides.add_slide(blank)
    RA.set_white_bg(s_demo)
    add_single_line_title(s_demo, "Demo: Standard S2+π0.5 vs. S1.5+π0.5 (0-Train)", pt=28)
    s_demo.shapes.add_movie(
        DEMO_MP4,
        Inches(0.66), Inches(1.12), Inches(12.00), Inches(6.08),
        poster_frame_image=DEMO_POSTER,
        mime_type="video/mp4",
    )

    # 8) Add Concise 5-Paradigm Positioning Slide (moved to Slide 4, idx 3)
    s_cmp = prs.slides.add_slide(blank)
    RA.set_white_bg(s_cmp)
    add_single_line_title(s_cmp, "Positioning vs. Embodied AI Paradigms")

    rows, cols = 6, 6
    tbl_shape = s_cmp.shapes.add_table(rows, cols, Inches(0.45), Inches(1.25), Inches(12.43), Inches(4.75))
    tbl = tbl_shape.table
    col_widths = [2.45, 1.85, 1.85, 1.80, 2.20, 2.28]
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    headers = ["Paradigm", "S1 Policy", "Edge / Offline", "Explicit 3D", "Spatial / Contact", "Key Tradeoff"]
    data = [
        ["S1-Free RUA\n(Skydive / ORA / StreamRUA)", "No S1\n(Code / OSC)", "Cloud LLM\n(0% offline)", "None / Ad-hoc\n(Fixed-base)", "Multi-turn slow;\nno 3D base opt", "0.7–1.3s/step, 25s–7m/ep;\nhard contact needs S1"],
        ["Unified Full-Stack\n(SuperSONIC)", "Unified S1\n(Qwen3.5-9B / GR00T)", "100% Edge\n(Jetson Thor)", "None\n(TAPNext++ 2D)", "Unified S1+S0 RL\n(Motion/Intent Tok)", "256 GPUs, 10k+ h\ndata; full retrain"],
        ["Action VLA/WAM\n(π1 / π0.5 / GAM)", "Heavy S1\n(3B–14GB)", "Local S1", "None /\nLatent WM", "Needs ~15 cm\nbase basin", "0% SR at 42 cm\narrival shift"],
        ["3DGS / Prior\n(Mobi-π / N2M)", "Frozen S1", "Local, Slow", "Offline 3DGS\nor None", "Open-loop render\nor static prior", "Too slow; blind\nto live occlusion"],
        ["Ours: Coupled S1.5\n(Edge / Zero-S2)", "Frozen S1\n(0 retrain)", "100% Edge +\nZero-S2", "Online 2 cm\nVoxels", "20 ms base +\n0.37 ms arm", "20.5 ms, <2 GB,\nπ0.5 → 97.8%"],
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
        r.font.size = Pt(14.0)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for ri, row in enumerate(data, start=1):
        is_ours = (ri == 5)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = MINT_BG if is_ours else (WHITE if ri % 2 == 1 else LIGHT_BG)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(12.2)
            r.font.bold = is_ours or (ci == 0)
            r.font.color.rgb = TEAL if is_ours else DARK

    add_takeaway(
        s_cmp,
        "Removing S1 does not remove the physical base-reach & contact gap; S1.5 bridges both on-device.",
        y=6.25, pt=15.0, color=NAVY
    )
    RA.move_slide(prs, len(prs.slides) - 1, 3)

    # 9) Add Result Slide 3: 100% Zero-Training Design 3 E2E on π0.5 (moved to idx 13 -> becomes Slide 15 after inserting Slide 12)
    s_r3 = prs.slides.add_slide(blank)
    RA.set_white_bg(s_r3)
    add_single_line_title(s_r3, "Results: 100% Zero-Training Design 3 on π0.5")
    RA.add_picture_fit(s_r3, FIG_PI05_ZT, 0.35, 1.22, 12.63, 4.82)
    add_takeaway(
        s_r3,
        "With 0 trained probe & 0 oracle pose, Zero-Train D3 lifts π0.5 to 96.7% (29/30; Large: 10% → 100%; err: 28.9 → 6.4 cm).",
        y=6.28, pt=13.8, color=DARK
    )
    RA.move_slide(prs, len(prs.slides) - 1, 13)

    # 10) Add Dedicated Concise Slide: Three-Module Zero-Training Spatial Coupling (Slide 12, idx 11!)
    s_cpl = prs.slides.add_slide(blank)
    RA.set_white_bg(s_cpl)
    add_single_line_title(s_cpl, "Three-Module Zero-Training Spatial Coupling")

    t_shape = s_cpl.shapes.add_table(4, 4, Inches(0.45), Inches(1.30), Inches(12.43), Inches(4.65))
    t_c = t_shape.table
    for ci, cw in enumerate([2.85, 3.55, 3.35, 2.68]):
        t_c.columns[ci].width = Inches(cw)

    c_headers = ["Design Module", "Zero-Training Mechanism", "Question Answered", "Verified Gain (π0.5)"]
    c_rows = [
        [
            "1. Policy-Grounded\n3D Spatial Memory\n(S2 ↔ Map ↔ S1)",
            "Fuse S2 boxes, RGB-D voxels &\nπ0.5 action chunks → 3D slot;\n3D Sanity Audit for S2",
            "What & where to\nmanipulate?",
            "3D Target Coverage\n0.912 Success AUC",
        ],
        [
            "2. Cross-View & Flow\nPolicy Consistency\n(S1 ↔ Map)",
            "Flow-Matching chunk variance\n+ world-frame 3D trajectory\nconvergence (0 training)",
            "Is frozen π0.5 ready\nto execute?",
            "Flow Var: 0.861 AUC\n3D Cov: 0.925 Basin",
        ],
        [
            "3. Policy-Responsive\nBase Mobilization\n(Map ↔ S0 ↔ S1)",
            "Collision-free 3D standoff +\nπ0.5 zero-train policy-response\nbase selection",
            "How should the\nbase move?",
            "0-Train: 43%→96.7%\n(Large: 10%→100%)\nErr: 28.9→6.4 cm",
        ],
    ]
    for ci, h in enumerate(c_headers):
        cell = t_c.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = FONT
        r.font.size = Pt(14.5)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for ri, row in enumerate(c_rows, start=1):
        bg_c = WHITE if ri % 2 == 1 else LIGHT_BG
        for ci, val in enumerate(row):
            cell = t_c.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = MINT_BG if ci == 3 else bg_c
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci < 2 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(13.2)
            r.font.bold = (ci in (0, 3))
            r.font.color.rgb = TEAL if ci == 3 else (NAVY if ci == 0 else DARK)

    add_takeaway(
        s_cpl,
        "Insight: Frozen 3B VLA (π0.5) encodes implicit 3D spatial knowledge revealed via flow variance & 3D grounding.",
        y=6.25, pt=14.6, color=NAVY
    )
    RA.move_slide(prs, len(prs.slides) - 1, 11)

    # 11) Concise Core Contributions (now Slide 16, idx 15!)
    s_nov = prs.slides[15]
    RA.clear_slide(s_nov)
    RA.set_white_bg(s_nov)
    add_single_line_title(s_nov, "Core Contributions")
    RA.add_bullets(
        s_nov, 0.65, 1.65, 12.00, 4.90,
        [
            ("1. Physical Embodiment Gap", "42 cm coarse arrival drops frozen π0.5 to 0% SR; zero-retrain S1.5 lifts π0.5 from 37.8% to 97.8%."),
            ("2. Zero-Train VLA Coupling", "π0.5 Flow Var (0.861) & 3D Cov (0.912) drive 100% zero-train E2E mobilization to 96.7% SR (err: 28.9 → 6.4 cm)."),
            ("3. Lightweight On-Device Layer", "Explicit 2 cm 3D spatial intelligence (<2 GB VRAM, ~20 ms GPU opt) — zero 3DGS, zero policy retraining."),
        ],
        pt=20.5, space_after=28
    )

    # 12) Write ALL 17 updated natural speaker scripts into PPT Notes pane + Markdown!
    assert len(prs.slides) == len(SPEAKER_NOTES), f"Expected {len(SPEAKER_NOTES)} slides, got {len(prs.slides)}"
    md_lines = [
        "# Presentation Speaking Script — `12_27` Polished Edition (Slides 1–17)\n",
        "**风格**：自然口语化中英夹杂（主要是中文，专有名词用英文），已同步写入 PPT 每一页的 Speaker Notes 备注栏。\n\n---\n"
    ]
    # Grab official notes placeholders (sldImg + body) from Slide 1 as clean template for newly added slides
    tpl_notes_sps = [
        sp._element for sp in prs.slides[0].notes_slide.shapes
        if sp._element.tag.endswith("}sp")
    ]
    for i, (sl, (heading, note_txt)) in enumerate(zip(prs.slides, SPEAKER_NOTES), start=1):
        set_notes(sl, note_txt, template_notes_sps=tpl_notes_sps)
        md_lines.append(f"## {heading}\n{note_txt}\n\n---\n")

    with open(SCRIPT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    prs.save(DST_PPT)
    print(f"Saved polished 12_27 PPT -> {DST_PPT} ({len(prs.slides)} slides, {os.path.getsize(DST_PPT)//1024} KB)")
    print(f"Saved updated speaking script -> {SCRIPT_MD}")


if __name__ == "__main__":
    build_clean_ppt()
