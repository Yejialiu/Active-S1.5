# Presentation Speaking Script (Slides 1–15)
**Style**: 像人话、自然口语化中英夹杂，严格参考 `12_15_2.bak.pptx` 的讲述节奏。

---

## Slide 1: Title
今天我想汇报的核心问题是：在现在主流的 S2–S1–S0 分层架构下，当我们把一个 frozen manipulation policy 部署到移动机器人上时，怎么在线建一个轻量的 explicit 3D 模型，并用它来把机器人的底盘位置调准，再安全、稳定地交接给下游策略去执行操作。

---

## Slide 2: Background
先看 Background。现在很多很强的操作策略都是在 fixed-base 桌面场景下训的，默认相机视角固定、机械臂的 reachable workspace 也基本不变。

现在移动机器人普遍采用 S2 / S1 / S0 的三层分工：云端 S2（GPT/VLM）负责高层规划和导航，本地 S1（VLA、WAM 或 BC）负责精细操作，底层 S0 控制底盘和机械臂。但一旦放到 mobile platform 上，底座一动，不只是位置变了，相机的 viewpoint、前景遮挡、物体相对机械臂的姿态都会一起偏移。哪怕 S2 导航已经把机器人带到桌子附近了（实测还是有 34–40 cm 的误差），具体停在哪个 execution pose 对下游 S1 能不能做成功影响非常大。

所以我们的目标很直接：不重新训练下游这个 frozen S1 policy，靠一个轻量的 explicit 3D 建图和位姿调整机制，把 S2 和冻结的 S1 稳定接起来。

---

## Slide 3: Related Work
目前最直接相关的工作主要有两类，另外我们还受到了一类 mobile sensing 工作的启发：

第一类是 N2M，它在导航和操作之间加了一个 transition 阶段，从历史成功 rollout 里学哪些初始 pose 更容易成功。但它的局限在于本质上是一个静态的 pose prior，不看当前场景的实时遮挡，也不会管移动之后视角怎么变。

第二类是 Mobi-π，它正式提出了 policy mobilization 的概念——先在新场景采图建 3DGS，再把候选位姿逐个 render 出来给 policy 打分。这个方法能考虑 viewpoint shift，但代价太高：每个新场景都要提前建 3DGS、在线逐个渲染，而且是单次 open-loop 选姿，也就是一次性算完直接开过去执行，中途不再根据新看到的画面和遮挡做修正。

第三类是最近 MobiCom 上一系列做 active-angle sensing 的工作，比如 αLiDAR、SmartLiDAR 和 PanoRadar。它们的思路不是被动接受残缺数据，而是主动调传感器的扫描角度去补全被遮挡的 3D 几何。这给了我们一个很直接的启发：能不能把这种“主动调视角补全 3D 信息”的思路，用到移动操作机器人的位姿调整里？

---

## Slide 4: Motivation Study: S2 / S1 / S0 Coarse Arrival
在讲方法之前，我们先用一组实验回答大家最关心的问题：现在有了云端 S2 导航，本地 S1 也用上了最强的 VLA 和 WAM，底盘“停不准（coarse arrival）”的问题还严重吗？

大家看左边图 (a)，我们在 5 个没见过的 RoboCasa 厨房里测了两类导航方式：
第一类是标准的 ObjectNav（比如 Habitat、VLM-Nav、VLFM 这类 S2 导航器，用 2D 占据图加 A* 规划，走到离目标物体小于停止阈值 d 且看到目标就停车）。我们把停止半径 d 分别设成 1.0 m、0.8 m 和已经紧贴家具边界的 0.6 m，结果不管怎么收紧，底盘离最佳操作点都还有 34 到 40 cm 的位置误差、23° 到 30° 的朝向误差，远远超出下面蓝色虚线的 ~15 cm 操作盆地。因为这里的 d 是到目标物体本身的距离，受底盘半径限制不可能设到 0.1 m 以下，而围绕目标 0.6 m 的一整条半圆弧上每个点都满足停止条件，纯导航根本不知道门面朝哪、也不知道 S1 习惯停在哪。
第二类是 BC-Nav，这是 RoboCasa 官方用 1500 条带导航的数据训出来的端到端策略（ResNet-18 视觉编码器 + 18.9M 参数的 GPT-Transformer + GMM 动作头，想用一个网络把导航和操作一起学了）。但放到未见厨房从远处出发，它离目标最近也还差 125 cm。

再看右边图 (b)，我们直接把这种到达误差加到 5 个没见过的 LIBERO-Spatial 任务上（一共 45 条 episode，分 Small ~17 cm、Medium ~30 cm、Large ~42 cm 三档），测了两类目前最强的冻结 S1 模型：一个是 3B 参数的 VLA 模型 OpenPI π0.5（PaliGemma-3B 骨干加 Flow-Matching 动作头），另一个是 14 GB 的世界动作模型 GAM（视频生成世界模型加动作解码器）。可以看到，一到 Medium 误差，π0.5 就掉到 26.7%，GAM 掉到 13.3%；到了 42 cm 的 Large 误差——刚好对应真实 ObjectNav 的误差范围——两个 SOTA 模型直接双双掉到 0%。

所以哪怕在最新的 S2/S1/S0 架构下，coarse arrival 依然是致命问题，必须在 S2 和 S1 之间加一层专门做 3D 空间定位和位姿精调的 S1.5。

---

## Slide 5: Motivation Study: Active Scan
第二个 Motivation 实验看两件事：不同策略对距离到底有多敏感，以及有遮挡时主动多视角扫描到底管不管用。

大家看左边图 (a)，我们横跨了四类策略——VLA 的 π0.5、WAM 的 GAM、导航增强的 BC-Nav，还有标准的 BC-Transformer（ResNet-18 + GPT-Transformer，RoboCasa 一共跑了 1,049 条 rollout），把底盘从最佳位姿一步步往外拉远。可以看到不管哪类策略，只要离开紧致操作盆地都会断崖式下跌，π0.5 在 20 cm 就掉到 0%，GAM 到 50+ cm 也掉到 0%。同时我们也发现 Sensing ≠ Execution，视野最开阔的 best-view pose 在 4/5 个新厨房里反而是操作失败的。

右边图 (b) 是在 4 个任务、5 个未见厨房的遮挡场景里，看 0 到 3 步扫描能把目标物体的 3D 表面看全多少。我们的 Active scan 三步就把目标 3D 覆盖率从 34.7% 拉到了 52.2%，明显比固定绕行 Fixed orbit（43.2% 就饱和了）和直接往前走 Straight approach（45.4%）补全得更充分。

---

## Slide 6: Motivation Study: Explicit 3D
第三个 Motivation 实验回答：既然要靠某种表征去挑一个适合 S1 执行的底盘位姿，应该用 2D RGB 特征、重型视频世界模型，还是轻量的 Explicit 3D？

左边图 (a) 是在 RoboCasa 上测跨厨房泛化（蓝色是同一个厨房，橙色是没见过的新厨房），看预测操作就绪度的 AUC。策略自带的 2D RGB 特征一换新厨房直接崩盘，从 0.84 掉到 0.28；哪怕挂上 Meta 16 GB 的 V-JEPA2 视频世界模型（ViT-Giant 视频编码器加潜空间预测器），AUC 也从 0.84 掉到 0.58，而且算一个位姿就要 111 ms。唯独我们把 3D 几何和 RGB 外观解耦后的 Explicit 3D spatial 表征，在新厨房几乎零衰减，AUC 保持在 0.81。

右边图 (b) 直接拿这些表征在新厨房选 Top-1 位姿交给冻结策略执行：Action variance 是 0%，Best view 20%，RGB 特征 40%，16 GB V-JEPA2 60%，而我们轻量的 Explicit 3D 做到 80%，而且完全不需要 3DGS 和在线渲染。

---

## Slide 7: Challenges
总结下来，我们要解决三个核心挑战：

第一个是 S2–S1 Pose Gap：云端 S2 导航停在 35–40 cm 外，本地 S1 需要 ~15 cm 的紧致盆地，而且最适合看清遮挡的观察角往往不是最终的操作位姿。

第二个是 Live Occlusions & FOV Bleed：单帧 RGB 既看不全遮挡后面的真实几何，而且离得近时，VLM 给出来的 2D 目标框很容易框到后面的墙和旁边柜子，把 3D 定位带偏。

第三个是 Zero-Render Real-Time Safety：在真正的新场景里，不能像 Mobi-π 那样每换一个厨房就花几分钟训 3DGS、逐个渲染，也不能额外背一个 16 GB 的外部世界模型，必须在 20 ms 左右完成在线、无碰撞的底盘位姿规划。

---

## Slide 8: Problem Formulation
基于这三个挑战，我们把问题定义得很干净，而且不绑定具体的下游策略：

输入就是 S2 粗到达的位姿 p0、机载 RGB-D、S2 给的目标语义标签、机器人里程计位姿，以及任意一个冻结的 S1 策略 pi_S1；

输出是一个在线闭环决策：一边维护显式 3D 体素状态 M_t，一边决定是先走一步主动扫描去补全视角，还是确认已经就绪、直接输出最优底盘位姿 p* 交给 S0 去执行；

目标就是在不重训 pi_S1 的前提下，让 S0 把底盘从 p0 真实开到 p*，最大化下游操作成功率，同时满足五个硬约束：不用 3DGS、不做在线渲染、不依赖仿真器特权信号、绝对无碰撞、实时（25 ms 以内）。

---

## Slide 9: Key Idea: Explicit 3D S1.5 Middleware
这一页我们直接具象讲清楚两件事：3D 模型怎么建，以及怎么用它调机器人位置。

看上面 Part 1（怎么建 3D）：拿到 VLM 给的目标 2D 框后，第一步先在框里做前景深度过滤（取前景 35% 分位深度），把框里漏进来的背景墙直接滤掉；第二步把多视角 RGB-D 反投影融合成一张 2 cm 稀疏体素图——蓝色是目标体素，灰色是严格过滤到底盘真实碰撞高度（0.05 到 0.70 m）的障碍体素，这样就不会把高处的吊柜误判成底盘撞墙；第三步直接从目标体素里在线算出 3D 中心点，再把体素投影到水平面做一次 2D PCA，自动算出柜门或微波炉的正面朝向（surface normal），全程零训练。

再看下面 Part 2（怎么用 3D 调位置）：第一步围绕目标中心撒一圈候选底盘位姿，直接用灰色底盘障碍剪掉会撞柜子的点（红 ×）；第二步完全不渲染图像，而是把目标体素一次性在 GPU 上批量投影到每个候选视角里，按无遮挡可见率、避障裕度、近距可达和正面法向对齐四项打分，整个过程只要 20.5 ms（49 Hz）；第三步选出最高分位姿 p*，交给 20 Hz 的 S0 真实轮式底盘开到位，再无缝触发冻结 S1。

---

## Slide 10: System Overview
这张 System Overview 按 Input、中间核心 Design、右边 Output 三段把整个闭环串起来。

最左边 Input 进来的是 S2 粗到达（带 34–40 cm 误差）、机载 RGB-D 加 VLM 目标框、底盘和机械臂位姿，以及下方冻结的 S1 策略。

中间三个无边框浅色区就是我们核心的 Design（S1.5）：
- 上面 ① 建 3D 模型：先做前景深度去墙，再融合成中间这个立体的 3D 体素空间 (X, Y, Z)——可以清楚看到高处蓝色的门体素和低处灰色 ≤0.7 m 的底盘障碍体素是分层的，配多视角橙色 3D 射线——最后在线算出 3D Center 和正面 PCA 法向；
- 左下 ② 用 3D 调位置：在俯视平面上拿障碍体素剪掉碰撞点（红 ×），GPU 上 20.5 ms 算出零渲染 4 项评分热力图，挡路时自动绕障，选出正对门面的绿星 p*；
- 右下 ③ 做盆地校验，进入 Ready? 判断。

最右边 Output 分两条路：如果 Ready? 是 ×，说明遮挡还没解开或者还没对齐，就走 Next Scan 让底盘做一次 20 Hz 平滑侧移，沿着顶部虚线回到 ① 继续补 3D；一旦 Ready? 是 ✓，就直接发给 S0 做 20 Hz 真实底盘驱动（零瞬移）开到 p*，停稳后直接 Run Policy 执行冻结 S1。

---

## Slide 11: Results: SOTA VLA (π0.5) & WAM (GAM)
下面看端到端实验效果。第一组实验测的是：我们的 S1.5 能不能直接把最强的 SOTA VLA 和 WAM 救活。

我们在 5 个没见过的 LIBERO-Spatial 任务上，按 Small、Medium、Large 三档 S2 到达误差一共跑了 45 条完全配对的 episode，分别接上冻结的 3B VLA OpenPI π0.5 和 14 GB 的 WAM GAM。

大家看左边图 (a)：加上 S1.5 以后，π0.5 的总成功率从 37.8% 直接拉到了 97.8%（45 条里成功 44 条），GAM 也从 22.2% 拉到了 93.3%（42/45）；尤其是 42 cm 的 Large 误差，两个模型原本都是 0%，加上 S1.5 后全部做到了 100%。

看右边图 (b) 就知道为什么这么稳：S1.5 把三档原本 16.8、29.8、42.4 cm 的到达误差，全部精准压进了 5 cm 盆地以内（4.5、3.4、2.1 cm，整体平均残差 3.3 cm、2.7°），所以 S1 权重一个参数不用改就能直接成功。

---

## Slide 12: Results: Unseen RoboCasa Kitchens
第二组实验我们搬到遮挡更严重、布局变化更大的 5 个未见 RoboCasa 厨房里，一共跑了 348 条真实 rollout，测冻结的标准 BC-Xfmr（ResNet-18 + 18.9M GPT-Transformer）和导航增强版 BC-Nav 1500，覆盖关柜门（CloseSingleDoor）和开微波炉（TurnOnMicrowave）两个任务。

大家看左边图 (a) 的汇总成功率：S2 Direct 只有 2.3%，Best-View 3D 升到 9.2%，单视角 Single-View 升到 14.9%，而我们完整的多视角主动扫描 S1.5 Full 达到了 19.5%。

看右边图 (b) 的分任务对比更有意思：在 CloseSingleDoor (BC-Xfmr) 上，成功率从 0% 提到了 29%；而在 TurnOnMicrowave 这种单视角容易遮挡、对正面朝向很敏感的任务上，Single-View 只有 3%，我们多视角融合做到了 20%，直接说明了多视角主动补全 3D 的价值。

此外，我们也顺手验证了整套系统的工程闭环——GPU 批处理把规划耗时从 814.8 ms 压到了 20.5 ms（49 Hz），并且把仿真器的瞬移换成真实 20 Hz 轮式底盘驱动、把仿真器语义分割换成真实的本地 Qwen2.5-VL-3B（ViT + Qwen2.5-3B）后，在未见厨房依然能完全追平 Oracle 分割（28.6%，中大误差区间 44.4%）。

---

## Slide 13: Core Novelty
最后总结一下我们的三点 Core Novelty：

第一，S2–S1–S0 Spatial Bridge：我们实证了哪怕在最新 S2/S1/S0 架构下，粗到达依然会让 SOTA VLA（π0.5）和 WAM（GAM）崩盘，并用轻量的 S1.5 显式 3D 层在不重训 S1 的前提下把成功率拉升到 93%–98%。

第二，Lightweight Explicit 3D：抓住接触前属于刚体几何视角变换的本质，用在线 2 cm 稀疏体素加 2D PCA 法向和 GPU 零渲染评分，不需要 3DGS，也不需要重型外部世界模型，20.5 ms 实时规划且能直接跨厨房泛化。

第三，Zero-Privilege Closed Loop：打通了真实 VLM（Qwen2.5-VL-3B）+ 20 Hz S0 真实轮式底盘连续驱动 + 冻结 S1 策略的全链路零特权闭环，在未见厨房中追平 Oracle 分割。

---

## Slide 14: Demo: Explicit 3D Map & Pose Adjustment
这里放一段我们在未见 RoboCasa 厨房（Layout 7 CloseSingleDoor）里录制的、全程零瞬移的三联同步动画，大家可以直观看到 3D 模型怎么建、又怎么把机器人调到位：

左边是真实厨房仿真画面和左下角的手腕相机，中间是实时生长的 3D 体素空间 (X, Y, Z)，右边是 2D 俯视位姿优化和底盘轨迹。

整个过程没有任何瞬移：
- Stage 1，S2 粗到达停在离柜门 34 cm 外；
- Stage 2，View 1 先反投影出第一批 2 cm 体素，然后底盘用 20 Hz S0 真实连续侧移到 View 2 补全视角——中间的 3D 图能清楚看到高处蓝色的柜门体素和低处灰色齐膝底盘障碍是分层的，随后在线算出黄色 3D 质心和青色正面法向；
- Stage 3，机器人在当前扫描点原地分三步完成规划：先剪掉红色碰撞点 ×，再 GPU 20 ms 零渲染打出评分热力图，最后锁定正对门面的绿色最优位姿 p*；
- Stage 4，S0 真实轮式底盘平滑开进 p*，再把控制权无缝交给冻结 S1 去执行操作。

---

## Slide 15: Demo Video
最后附上两段已有 baseline 的 Demo Video 作为对比参考：左边是 Mobi-π 在 RoboCasa 厨房里的移动操作，右边是 N2M 在真机书架场景的 transition 演示。谢谢大家！
