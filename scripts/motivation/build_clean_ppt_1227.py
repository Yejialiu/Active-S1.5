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
FIG_COUP = os.path.join(FIG_DIR, "fig_1227_coupling_clean.png")
FIG_EXP17 = os.path.join(FIG_DIR, "fig_1227_exp17_shift_clean.png")
FIG_RUA = os.path.join(FIG_DIR, "fig_1227_rua_resilience_clean.png")
FIG_KEY = os.path.join(FIG_DIR, "key_idea_3d_pipeline.png")

DEMO_MP4 = "/data/yjliu/robot/NWMM/results/motivation/videos/s2s1_rua_s15_coupled_demo_v2.mp4"
DEMO_POSTER = "/data/yjliu/robot/NWMM/results/motivation/videos/keyframes_clean_1227/stage3b_coupled_pass.png"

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
        "结合上周两位老师的建议，这周我主要推进了四件事：第一，把定位收束到 100% 端侧 Local 的轻量 3D 耦合运行时；"
        "第二，正面补充了和无 S1 的 RUA（Skydive / GPT-Ada）、英伟达端侧全栈 SuperSONIC 以及 π1 的对比与实测；"
        "第三，把 S1.5 和上下层 S2、S1 的双向紧耦合做实，跑通了无 S2 自适应和 20 ms 车轮打滑恢复；"
        "第四，用我们自己的零特权系统重录了更直观的第三人称三阶段对比 Demo。"
    ),
    # Slide 2
    (
        "Slide 2: Background",
        "先看 Background。上次讨论李老师提了一个特别关键的问题：如果现在有新范式干脆不用 S1，那 S2 和 S1 之间的 Gap 还在不在？\n\n"
        "我们实测之后发现，这个鸿沟本质上不是两个模型拼接的接口问题，而是 2D 视觉语义空间到机器人 3D 物理操作空间之间的 Embodiment Gap。"
        "高层 S2（比如 VLM 或视频基模）很擅长泛化语义，但在未见场景里停得不够准，普遍偏 35 到 40 cm，近距离还会被遮挡或者把背景墙框进来。\n\n"
        "这个问题会同时击穿两类系统：对冻结的 S1 策略（比如 π0.5、GAM），离开大约 15 cm 的操作盆地成功率直接掉到 0%；"
        "而对不要 S1、直接用 VLM 输出 3D 航点调底层 IK/OSC 的 RUA 系统，底盘没到位加上缺乏高频接触柔顺性，实测也只有 0% 到 7.1%。\n\n"
        "所以我们的定位非常明确：不做云端重算，专注端侧 Local 优化——做一个不到 2 GB 显存、20.5 ms 零渲染、零重训的显式 3D 中间层 S1.5，纯端侧跑通。"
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
        "第一行是不用 S1 的 RUA 范式（如 Skydive / GPT-Ada 以及开源代表 ORA / StreamRUA）：它在固定底座桌面任务上靠多轮视觉推理与写代码/流式纠偏很强，但在移动操作上有三个真实短板：① 强依赖云端大模型（断网 0%），且端到端耗时慢——开源实测单步决策约 0.7–1.3 s、单条任务普遍 25 s 到数分钟；② 缺少显式度量 3D 底盘可行域优化；③ 遇到精细接触难任务时（比如 StreamRUA 在 LIBERO-PRO 上）自己也不得不回退调用 π0.5（S1），我们受控消融里纯 3D 航点 OSC 哪怕给 5 Hz 完美 3D 感知也只有 0%–7.1%。\n"
        "第二行是英伟达的 SuperSONIC：不是不要 S1，而是把导航、地形和操作全栈统一重训进单个大 S1（Qwen3.5-9B 或 GR00T 2，配 TAPNext++ 2D 点追踪）+ 50 Hz 全身 RL 控制器 S0（Motion/Intention Token）。它纯端侧跑在 Jetson Thor 上很强，但代价是 256 张 GPU、1 万多小时 Sim+Real 数据从头统一训练，无法零成本复用现成冻结策略。\n"
        "第三行是动作原生 VLA/WAM（π1、π0.5、GAM）：接触动力学很强，但非常吃底盘相对位置，42 cm 粗到达下直接 0%，它们正是 S1.5 最直接赋能的下游。\n"
        "第四行 Mobi-π/N2M 要么离线 3DGS 太慢，要么盲于实时遮挡。\n\n"
        "最后一行是我们的 Coupled S1.5：面向模块化、零重训复用冻结 S1 的场景，100% 端侧（<2 GB 显存）、在线 2 cm 稀疏体素，用 20.5 ms 底盘对齐加 0.37 ms 末端微调，把 π0.5 直接拉到 97.8%。"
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
        "第一个是上下层的双向紧耦合（Tight Bidirectional Coupling）。3D 模块绝对不能像外挂一样游离在 S2 和 S1 之外——后面消融会证明，只按纯 3D 几何去摆位成功率是 0%。"
        "它必须向上去审计和纠偏 S2 的近距 2D 框失真，向中结合 S1 自己的相机视角和运动学盆地把底盘摆准，向下在 20 Hz 执行时实时微调机械臂并盯住底盘打滑。\n\n"
        "第二个是端侧实时轻量与鲁棒执行。不依赖云端视频流、不做慢速 3DGS 和在线渲染，在不到 2 GB 显存内把底盘优化压到 ~20 ms、动作微调压到 0.37 ms，同时在 S2 掉线甚至完全没有 S2 时都能安全跑下去。"
    ),
    # Slide 9
    (
        "Slide 9: Problem Formulation",
        "把问题定义说清楚，不绑死任何特定下游策略。\n\n"
        "输入就是 S2 停下来的粗到达位姿、机器人机载 RGB-D、目标语义标签、里程计，以及任意一个冻结不重训的 S1 策略。\n"
        "输出是在线维护的 2 cm 稀疏 3D 体素图，以及经过碰撞与就绪度验证的目标底盘位姿。\n"
        "目标很简单：不重训下游 S1，只靠驱动 20 Hz 移动底盘加上在线 3D 引导，把冻结策略送进它的高效执行盆地。\n"
        "全程守住四条硬约束：零 3DGS、零在线图像渲染、零仿真器特权、实时 25 ms 以内且 100% 无碰撞。"
    ),
    # Slide 10
    (
        "Slide 10: Key Idea",
        "这一页直观讲清楚 3D 模型怎么建、又怎么用来调位置。\n\n"
        "上面第一步是在线建 2 cm 稀疏 3D 图：拿到 VLM 给的 2D 框之后，先按前景深度过滤把框里漏进来的背景墙剔掉，再结合机载深度和里程计把多视角点云融进 2 cm 体素网格——分别记下目标体素、底盘高度障碍物，并用 PCA 在线算出目标表面法向。\n\n"
        "下面第二步是零渲染 GPU 位姿优化：围绕目标撒候选底盘点，先剔掉会碰撞的位置，再把 3D 体素直接批量投影到候选相机视锥里，20.5 ms（49 Hz）同时打分可见性、底盘安全余量、臂展可达性和法向对齐，挑出最优位姿交给 20 Hz 轮式底盘开过去，再启动冻结 S1。"
    ),
    # Slide 11
    (
        "Slide 11: System Overview",
        "这张系统架构图按左中右拆成 Input、Design（S1.5 共享持久 3D 地图底座）和 Output（S1 → S0）三列，把和上下层的耦合直接融入三个核心模块内部设计中：\n\n"
        "模块 1（上方米色）把 S2 的 2D Box 经前景深度过滤锚定为 2 cm 持久 3D Object Slot，并内置 3D Sanity Audit 反向压低 60% 近距误差。\n"
        "模块 2（左下青色）在 GPU 上 20.5 ms 零渲染优化底盘位姿，内部直接融合 S1 真实相机外参、轻量 4D 探针（0.81 AUROC）以及 20.8 ms 持久 3D 地图打滑重规划。\n"
        "模块 3（右下浅黄）负责盆地就绪门控：未就绪则触发 20 Hz 侧移主动扫描补全 3D；就绪后以 0.37 ms/step 注入距离门控 3D 接近残差与避障盾，驱动冻结 S1 并交由 20 Hz S0 底层执行。"
    ),
    # Slide 12 (Four-Layer Zero-Retrain Coupling)
    (
        "Slide 12: Four-Layer Zero-Retrain Runtime Coupling",
        "这一页把共享持久 3D 地图作为统一空间底座的四层零重训耦合展开说明——全程不改 S1 和 S2 一行权重：\n\n"
        "① Perception（S1.5 ↔ S2）：把一次性 2D Box 锚定为持久 3D Object Slot，通过 3D Sanity Gate 反向审计 S2，把近距 3D 误差降低 60%（并支持 0-VLM Zero-S2）。\n"
        "② Planning（S1 → S1.5）：把 S1 真实相机视锥与轻量 4 维几何就绪度探针（跨未见厨房 AUROC 0.81）注入 20.5 ms GPU 位姿优化，把未见厨房成功率从 0% 拉到 25.0%。\n"
        "③ Control（S1.5 → S1）：执行期持续以 0.37 ms/step 注入距离门控 3D 接近残差与避障盾（进入 9 cm 接触区自动归零交还 S1 柔顺控制），成功率提到 32.1%（L8 从 0% 飙到 75%）。\n"
        "④ Drift / Map（S0 → S1.5）：实时监测 S0 车轮里程计打滑，遇到 61 cm 物理打滑时直接复用持久 3D 地图在 20.8 ms 内零 VLM 重规划拉回盆地，成功率 100% 恢复到 28.6%。"
    ),
    # Slide 12
    (
        "Slide 13: Results — SOTA VLA & WAM",
        "下面看实验结果。第一组在 LIBERO-Spatial 的 5 个未见任务（45 条粗到达 episode）上测两个最强的冻结基座模型：3B VLA（π0.5）和 14 GB WAM（GAM）。\n\n"
        "看左边图 (a)：直接从 S2 粗到达执行，π0.5 总成功率只有 37.8%，GAM 只有 22.2%，在大误差档两个模型都是 0%。加上我们的 S1.5 之后，不改一行权重，π0.5 拉到 97.8%，GAM 拉到 93.3%，大误差档双双从 0% 提到 100%。\n\n"
        "右边图 (b) 可以看到原因：不管初始粗到达偏了 16.8 cm、29.8 cm 还是 42.4 cm，S1.5 都稳定把底盘误差压进 5 cm 以内（大误差档 42.4 cm 压到 2.1 cm）。"
    ),
    # Slide 13
    (
        "Slide 14: Results — Unseen RoboCasa Kitchens",
        "第二组实验放到遮挡更重、布局差异更大的 5 个未见 RoboCasa 厨房，一共跑了 348 条真实 rollout，测冻结的标准 BC-Transformer（ResNet-18 + 18.9M GPT 策略）和 1500-demo 导航增强的 BC-Nav。\n\n"
        "左边图 (a) 是跨厨房总成功率：S2 直接执行只有 2.3%，按视野最好选位姿（Best-View 3D）是 9.2%，单视角 S1.5 提到 14.9%，加上多视角主动扫描的完整 S1.5 拉到 19.5%。\n\n"
        "右边图 (b) 拆到具体任务可以看到，多视角扫描在遮挡最严重的微波炉任务（TurnOnMicrowave）上收益最明显，从单视角的 3.3% 直接跳到 20.0%。"
    ),
    # Slide 15
    (
        "Slide 15: Results — Bidirectional Coupling Proof",
        "这一页用严格的消融证明 S1.5 真的不是独立外挂，而是和 S2、S1 深度双向耦合的。\n\n"
        "看左边图 (a) 5 个未见厨房的配对测试：标准 S2→S1 是 0%；如果把 S1 探针拿掉、只按纯 3D 几何法向停在正前方（Decoupled 3D Only），成功率依然是 0%；反过来如果不动底盘、只拿 3D 图去引导机械臂（3D→S1 No Move），也还是 0%。\n"
        "只有先做宏观底盘耦合（S1.5 Base Only）才跳到 25.0%，再加上每步 0.37 ms 的微观 3D→S1 动作引导（Full Coupled），总成功率进一步提到 32.1%，其中原本纯调姿 0% 的未见厨房 L8 直接飙到 75%。\n\n"
        "看右边图 (b) 上行 S1.5→S2 反馈：在近距 FOV 饱和场景下，双向 3D 审计把本地 Qwen2.5-VL-3B 的 3D 质心误差从 59.9 cm 压到 23.9 cm（降了 60%），底盘误差从 33.3 cm 压进 13.5 cm 盆地以内。"
    ),
    # Slide 16 (NEW: Zero-Training Intrinsic Shift Ablation — Exp 17)
    (
        "Slide 16: Why 4D 3D Probe? Zero-Training Shift Study",
        "老师可能会问：既然要判断冻结 S1 有没有偏离分布（Shift），能不能完全不训 4 维探针，直接读冻结 S1 自己的原生不确定性？我们专门在 5 个未见厨房上做了零训练实证。\n\n"
        "结果非常诚实：左边前两根柱子，直接读冻结 S1 自己的 GMM 动作方差（AUROC 0.53）和模态熵（0.38）几乎是随机的。原因是纯模仿学习策略存在严重的 OOD Overconfidence——即使偏了 45 cm，它依然输出方差极小（1e-5 级）的“自信错误动作”。\n"
        "第三根柱子是我们提出的零训练 Map–Policy 对齐（看冻结 S1 预测末端方向与共享 3D 地图目标槽位方向的余弦一致性，耗时约 16.5 ms），它是唯一呈正向区分力的零训练信号（AUROC 0.61，在 L7 达到 0.85 vs 0.34），很有潜力作为后续零样本扩展方向。\n"
        "而当前系统采用的轻量 4 维 Explicit 3D 几何探针，在未见厨房上已经稳定达到 0.81 AUROC，这正是我们在 Planning 层采用它的实证依据。"
    ),
    # Slide 17
    (
        "Slide 17: Results — RUA vs. Edge S1.5, Zero-S2 & Recovery",
        "这一页看两个核心问题：去掉 S1 用纯 3D 航点 OSC 的物理局限，以及我们端侧方案在断网、无 S2 和实时打滑下的鲁棒性。\n\n"
        "看左边图 (a)：针对 RUA 范式，需要客观说明——真实强 RUA（如 Skydive / ORA / StreamRUA）靠多轮推理与写代码在固定底座桌面任务上很强，但瓶颈在于云端依赖、单步 0.7–1.3 s 延迟与单条 25 s–7 min 高耗时，且难接触任务仍需回退 S1。这里我们用受控的 S1-Free 3D OSC 消融验证纯物理接触瓶颈：直接从粗到达执行是 0%，哪怕给它 5 Hz 零误差完美 3D 感知（Ideal 5Hz RUA Bound），甚至把底盘直接放在 0 cm 真值中心，铰接关门也只有 0%–7.1%，说明精细接触离不开本地高频 S1。\n"
        "第四根柱子是完全不要 VLM 的 Zero-S2 模式，靠冻结 S1 自身梯度显著性加 3D 几何在 L8 上做到 40% 成功率；第五根是我们 100% 端侧零特权方案（本地 Qwen2.5-VL-3B + S1.5 + S1），做到 28.6%，追平仿真器真值分割。\n\n"
        "看右边图 (b)：纯云端断网直接 0%；而我们哪怕 S2 到达后彻底掉线（0 次后续查询），靠持久 3D 地图仍维持 21.4%。最右边我们在关门中途注入 61 cm 物理车轮打滑：无 S1.5 时直接 0%，而 S1.5 检测到出盆地后安全收臂、20.8 ms 纯 GPU 零 VLM 重规划拉回，成功率 100% 恢复到 28.6%。"
    ),
    # Slide 18
    (
        "Slide 18: Core Contributions",
        "最后总结三点核心贡献：\n\n"
        "第一，跨范式实证了移动操作的物理具身鸿沟：粗到达不仅会击穿最强冻结 VLA/WAM（掉到 0%），同样会击穿无 S1 的 5 Hz RUA（0%–7.1%），而零重训 S1.5 把 π0.5 和 GAM 拉到 97.8% 和 93.3%。\n"
        "第二，构建了以共享持久 3D 地图为底座的四层双向紧耦合：向上审计 S2 降 60% 误差，宏观 20.5 ms 对齐底盘（实证 4D 3D 探针 0.81 AUROC 优于过自信的 S1 GMM 方差 0.53），微观 0.37 ms 引导机械臂，遇 61 cm 打滑 20.8 ms 零 VLM 恢复。\n"
        "第三，实现了 100% 端侧零特权闭环（<2 GB 显存），断网仍保持 21.4% 存活率，并支持 0 VLM 的 Zero-S2 自适应。"
    ),
    # Slide 19
    (
        "Slide 19: Demo",
        "最后放一段用我们自己零特权系统在未见厨房 L7（初始离盆地 48.3 cm）录制的第三人称三阶段对比 Demo，全程零瞬移，重点展示了 3D 地图怎么在线一步步建起来，以及和基线的直观对比。\n\n"
        "第一段红色标签是标准 S2+S1：没有 3D 空间记忆，机器人停在 48 cm 外，机械臂直接挥空，柜门纹丝不动。\n"
        "第二段紫色标签回到完全相同的起点跑无 S1 的 RUA：只靠单视角 3D 航点不调底盘，机械臂卡在臂展和合页角度极限上依然关不上。\n"
        "第三段青绿色标签再次回到同一起点开启我们的端侧 Coupled S1.5：首先可以看到第一视角的橙色相机光线把前景深度滤出的目标点云投成 2 cm 稀疏体素；接着底盘 20 Hz 真实侧移做主动视差扫描，第二视角橙色光线叠加融合补全被遮挡的柜门体素，在线算出黄色 3D 质心和青绿色 PCA 表面法向；然后 GPU 零渲染剔除碰撞红叉并锁定绿星目标位姿，20 Hz 底盘把误差从 48 cm 压到 10.7 cm，最后绿色 0.37 ms 3D 引导箭头牵引冻结 S1 一把把柜门关严。谢谢各位老师！"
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
            ("Breaks Both S1 & S1-Free RUA", "Frozen VLA/WAM collapse off-basin (0% SR); S1-free RUA stalls at 0–7.1% SR."),
            ("Our Focus — Edge 3D Runtime", "Lightweight (<2 GB, 20.5 ms), zero-retrain 3D layer running 100% on-device."),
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
            ("1. Tight Bidirectional Coupling", "Pure 3D geometry fails (0% SR); S1.5 must audit S2 upward, align S0 to S1's basin, and guide S1 downward."),
            ("2. Real-Time On-Device Execution", "No cloud streaming or slow 3DGS — run in ~20 ms (<2 GB VRAM) and survive S2 dropouts or Zero-S2 mode."),
        ],
        pt=22.0, space_after=34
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
    add_single_line_title(s_ki, "Key Idea: Explicit 3D S1.5 Middleware")
    RA.add_bullets(
        s_ki, 0.65, 1.15, 12.00, 1.55,
        [
            ("Online 2 cm 3D Map", "Fuse multi-view RGB-D and depth-filtered boxes into target voxels, obstacles, and surface normal."),
            ("Zero-Render Pose Opt", "Score candidate poses on GPU in 20.5 ms (49 Hz) and drive the real 20 Hz wheeled base."),
        ],
        pt=17.5, space_after=10
    )

    # 5) Slide 10 (idx 9 -> becomes Slide 11): Borderless MoViD-Style System Overview
    s_ov = prs.slides[9]
    RA.clear_slide(s_ov)
    RA.set_white_bg(s_ov)
    add_single_line_title(s_ov, "System Overview: Shared 3D Map S1.5")
    RA.add_picture_fit(s_ov, FIG_ARCH, 0.28, 1.25, 12.77, 5.75)

    # 6) Tighten ONLY the single lowest bottom takeaway on Results 1 & 2 (keep (a)/(b) sub-captions!)
    for idx_r, txt_r in [
        (10, "S1.5 lifts frozen π0.5 (37.8% → 97.8%) and GAM (22.2% → 93.3%); large-error SR 0% → 100%."),
        (11, "Across 5 unseen kitchens (348 rollouts), S1.5 lifts pooled SR from 2.3% to 19.5%."),
    ]:
        sl_r = prs.slides[idx_r]
        tbs = [sh for sh in sl_r.shapes if sh.has_text_frame and sh.top > Inches(5.8)]
        if tbs:
            tb = max(tbs, key=lambda s: s.top)
            tb.text_frame.clear()
            p = tb.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = txt_r
            r.font.name = FONT
            r.font.size = Pt(15.5)
            r.font.bold = True
            r.font.color.rgb = DARK

    # 7) Delete BOTH old demo slides (idx 14 & idx 13) so ZERO stale <p:timing> or old media1.mp4 remains!
    if len(prs.slides) >= 15:
        RA.delete_slide(prs, 14)
    if len(prs.slides) >= 14:
        RA.delete_slide(prs, 13)

    # Add a brand-new, 100% clean blank slide for our upgraded Demo video (becomes Slide 17)
    s_demo = prs.slides.add_slide(blank)
    RA.set_white_bg(s_demo)
    add_single_line_title(s_demo, "Demo: S2+S1 vs. RUA vs. Coupled S1.5")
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

    # 9) Add Result Slide 3: Bidirectional Coupling Proof (moved to Slide 14, idx 13)
    s_r3 = prs.slides.add_slide(blank)
    RA.set_white_bg(s_r3)
    add_single_line_title(s_r3, "Results: Bidirectional Coupling Proof")
    RA.add_picture_fit(s_r3, FIG_COUP, 0.35, 1.22, 12.63, 4.82)
    add_takeaway(
        s_r3,
        "Base alignment (25.0%) + 0.37 ms 3D guidance reaches 32.1% (L8: 0% → 75%); 3D audit cuts S2 error by 60%.",
        y=6.28, pt=14.8, color=DARK
    )

    # 10) Add Result Slide 4: Why 4D 3D Probe? Zero-Training Shift Study (Exp 17)
    s_e17 = prs.slides.add_slide(blank)
    RA.set_white_bg(s_e17)
    add_single_line_title(s_e17, "Why 4D 3D Probe? Zero-Training Shift Study")
    RA.add_picture_fit(s_e17, FIG_EXP17, 0.42, 1.32, 6.75, 4.55)
    RA.add_bullets(
        s_e17, 7.35, 1.55, 5.55, 4.30,
        [
            ("BC Overconfidence", "Frozen S1 GMM variance (0.53) & entropy (0.38) stay flat even 45 cm off-basin."),
            ("Map–Policy Align (Future)", "Zero-training 3D–action cosine (0.61, ~16.5 ms) shows initial signal without training."),
            ("Validated 4D 3D Probe", "Lightweight 4-feature geometry probe hits 0.81 cross-kitchen AUROC (0 S1 retrain)."),
        ],
        pt=17.5, space_after=24
    )
    add_takeaway(
        s_e17,
        "Naive S1 GMM uncertainty fails under shift; our 4D 3D probe (0.81) is empirically justified, with Map–Policy alignment as future work.",
        y=6.28, pt=14.2, color=NAVY
    )

    # 11) Add Result Slide 5: RUA vs. Edge S1.5, Zero-S2 & Recovery
    s_r4 = prs.slides.add_slide(blank)
    RA.set_white_bg(s_r4)
    add_single_line_title(s_r4, "Results: RUA vs. Edge S1.5, Zero-S2 & Recovery")
    RA.add_picture_fit(s_r4, FIG_RUA, 0.35, 1.22, 12.63, 4.82)
    add_takeaway(
        s_r4,
        "S1-free RUA stalls at 0–7.1%; local Edge S1.5 hits 28.6% and recovers 61 cm wheel slip in 20.8 ms.",
        y=6.28, pt=14.8, color=DARK
    )

    RA.move_slide(prs, len(prs.slides) - 3, 13)
    RA.move_slide(prs, len(prs.slides) - 2, 14)
    RA.move_slide(prs, len(prs.slides) - 1, 15)

    # 10.5) Add Dedicated Concise Slide: Four-Layer Zero-Retrain Runtime Coupling (inserted right after Overview -> Slide 12, idx 11!)
    s_cpl = prs.slides.add_slide(blank)
    RA.set_white_bg(s_cpl)
    add_single_line_title(s_cpl, "Four-Layer Zero-Retrain Runtime Coupling")

    t_shape = s_cpl.shapes.add_table(5, 4, Inches(0.45), Inches(1.22), Inches(12.43), Inches(4.85))
    t_c = t_shape.table
    for ci, cw in enumerate([2.45, 3.65, 3.65, 2.68]):
        t_c.columns[ci].width = Inches(cw)

    c_headers = ["Coupling Layer", "Runtime Mechanism (0 Retrain)", "Why Needed", "Measured Gain"]
    c_rows = [
        [
            "① Perception\n(S1.5 ↔ S2)",
            "S2 2D Box → 3D Object Slot;\nS1.5 → S2 reverse 3D Audit",
            "Fixes close-FOV 2D box bleed;\npersists across view/occlusion",
            "Close-FOV 3D Err\n-60% (60 → 24 cm)",
        ],
        [
            "② Planning\n(S1 → S1.5)",
            "Inject S1 Cam frustum & 4D\ngeometry probe → optimal p*",
            "Pure 3D ignores S1 basin (0%);\nGMM var fails (0.53 AUROC)",
            "0% → 25.0% SR\n20.5 ms (0.81 AUC)",
        ],
        [
            "③ Control\n(S1.5 → S1)",
            "0.37 ms/step distance-gated\n3D approach residual + shield",
            "Guides arm outside <9 cm;\nreturns full compliance inside",
            "25.0% → 32.1% SR\n(L8: 0% → 75%)",
        ],
        [
            "④ Drift / Map\n(S0 → S1.5)",
            "S0 odometry slip monitor →\nreplan on persistent 3D map",
            "Zero-VLM online recovery from\nmid-execution wheel slip",
            "61 cm Slip: 0%→28.6%\nin 20.8 ms (0 VLM)",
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
        r.font.size = Pt(14.0)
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
            p.alignment = PP_ALIGN.LEFT if ci < 3 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(12.8)
            r.font.bold = (ci in (0, 3))
            r.font.color.rgb = TEAL if ci == 3 else (NAVY if ci == 0 else DARK)

    add_takeaway(
        s_cpl,
        "Zero weight updates: persistent 3D memory couples perception, planning, 20 Hz control, and slip recovery.",
        y=6.28, pt=15.0, color=NAVY
    )
    RA.move_slide(prs, len(prs.slides) - 1, 11)

    # 12) Concise Core Contributions (now Slide 18, idx 17 after inserting Slide 12 & Slide 16)
    s_nov = prs.slides[17]
    RA.clear_slide(s_nov)
    RA.set_white_bg(s_nov)
    add_single_line_title(s_nov, "Core Contributions")
    RA.add_bullets(
        s_nov, 0.65, 1.65, 12.00, 4.90,
        [
            ("1. Cross-Paradigm Gap Proof", "Coarse arrival breaks both S1 policies (0%) and S1-free RUA (0–7.1%); S1.5 lifts π0.5 to 97.8%."),
            ("2. Shared 3D Map Coupling", "① S2 audit (-60% err), ② 20.5 ms S1 base opt (0.81 AUC), ③ 0.37 ms arm guide, ④ 20.8 ms slip recovery."),
            ("3. 100% On-Device Autonomy", "Runs locally with Qwen2.5-VL-3B (<2 GB), survives S2 blackout (21.4%), and supports Zero-S2 mode."),
        ],
        pt=21.0, space_after=28
    )

    # 13) Write ALL 19 updated natural speaker scripts into PPT Notes pane + Markdown!
    assert len(prs.slides) == len(SPEAKER_NOTES), f"Expected {len(SPEAKER_NOTES)} slides, got {len(prs.slides)}"
    md_lines = [
        "# Presentation Speaking Script — `12_27` Polished Edition (Slides 1–19)\n",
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
