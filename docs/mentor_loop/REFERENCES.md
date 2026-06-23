# REFERENCES — 危险轨迹 / 安全关键场景生成（导师文献清单）

Maintainer: Claude (mentor). Last updated: 2026-06-23.
Purpose: 给 Codex 写论文 Related Work / Method / Validation 时直接取用的文献库,按项目当前痛点组织。
本项目定位:以 INTERACTION 无信号交叉口真实轨迹为锚 + conflict-graph 条件扩散 + 物理对抗精修 + 闭环 AV 验证。

> 可信度标注:
> - [VERIFIED] = 导师有较高把握存在、作者/出处大致正确,但**引用前仍应自行核对**确切年份/会议/作者拼写。
> - [CHECK] = 方向/主题可信,但具体题名或出处可能有记忆偏差,**必须**在引用前核实,否则不要写进论文。
> - deep-research 检索结果将在跑完后合并到第 7 节,届时把核验通过的条目升级标注。

---

## 方向 1｜Diffusion 注入危险的正确做法
（对应痛点:你的 `_guided_step` 想做 classifier guidance,但 balanced profile 的 refine `blend=1.0` 把它覆盖了;若要 claim「diffusion 本身能产生危险」,必须走 guidance 注入而非脚本覆盖。）

| 文献 | 出处/年 | 方法一句话 | 对我们的启示 | 标注 |
|---|---|---|---|---|
| CTG: Guided Conditional Diffusion for Controllable Traffic Generation | Zhong et al., ICRA 2023 | 用 STL 规则 + classifier guidance 在扩散采样时引导轨迹满足约束 | 危险应写成 guidance loss 在采样时回灌,而非事后几何脚本覆盖 | [VERIFIED] |
| CTG++ / Language-Guided Traffic Simulation via Scene-Level Diffusion | Zhong et al., CoRL 2023 | LLM 生成损失函数→引导场景级扩散,可控且真实 | 可控危险注入的范式样板;支撑「可控生成」叙事 | [VERIFIED] |
| Safe-Sim: Safety-Critical Closed-Loop Traffic Simulation with Diffusion-Controllable Adversaries | 2024 (arXiv/ECCV 系) | 扩散对手 + 闭环可控,对抗性通过 guidance 注入 | 最贴「方案 B」:证明 diffusion 自身能制造危险,且闭环 | [VERIFIED] |
| DiffScene: Diffusion-Based Safety-Critical Scenario Generation | 2023–2024 | guided diffusion 生成安全关键场景 | 扩散做安全场景生成的标杆,对照参照 | [CHECK] |
| AdvDiffuser: Generating Adversarial Safety-Critical Scenarios via Guided Diffusion | 2024 | 引导扩散生成对抗性安全关键场景 | 你 conflict/risk-guidance 的直接对照 | [CHECK] |
| LD-Scene: LLM-Guided Diffusion for Controllable Safety-Critical Scenarios | 2025 | LLM 引导扩散可控生成对抗场景 | 若后期加 LLM 过滤器可引 | [CHECK] |

## 方向 2｜「危险但可解 / realistic」论证范式
（对应痛点:你现在的被测 ego 是「只会沿固定路线刹车、不能避让」的瞎子,危险变成必然;须改成对一个真 planner 危险且原则上可解。）

| 文献 | 出处/年 | 方法一句话 | 对我们的启示 | 标注 |
|---|---|---|---|---|
| STRIVE: Generating Useful Accident-Prone Driving Scenarios via a Learned Traffic Prior | Rempe et al., CVPR 2022 | 在学习到的交通先验潜空间优化,生成对被测 planner 危险但可避免的场景 | 直接治循环论证:危险须对真 planner 成立、可解;是你「闭环验证」的标准参照 | [VERIFIED] |
| ReGentS: Realistic Generation of Safety-Critical Scenarios | 2024 | 在真实性约束下生成安全关键场景 | 你的「危险-真实性权衡」帕累托论证范式 | [CHECK] |
| CaDRE: Controllable and Diverse Generation of Safety-Critical Driving Scenarios | 2024 | 可控 + 多样的安全关键生成 | 支撑 conflict-graph/guidance 的「可控性/多样性」卖点(你危险性打平基线,可控性才是差异化) | [CHECK] |
| KING: Generating Safety-Critical Driving Scenarios for Robust Imitation via Kinematics Gradients | Hanselmann et al., ECCV 2022 | 用运动学梯度生成可微、物理可行的对抗场景 | 你 refine 的「物理可行对抗」有方法论同类;引来支撑 kinematic feasibility | [CHECK] |

## 方向 3｜交叉口 / pre-crash 轨迹生成
（对应痛点:你的场景就是无信号交叉口冲突,需对齐这一支文献。）

| 文献 | 出处/年 | 方法一句话 | 对我们的启示 | 标注 |
|---|---|---|---|---|
| Generating Intersection Pre-Crash Trajectories using Transformer Time-Series GAN (TTS-GAN) | Liu et al., 2025 | TTS-GAN 从碰撞数据生成交叉口 pre-crash 轨迹,导入仿真测 Apollo | 你的直接对标 + 已是你的基线之一;实验框架(crash rate/PET/Delta-V)可借 | [VERIFIED]（项目内有原文 PDF） |
| MARL-Based High-Risk Multivehicle Scenario Generation for AV Safety Testing | Zhou et al., 2025 | MADDPG 控多车 + Apollo 控 ego,GTTC/distance reward 生成高风险多车场景 | 与你 MARL 思路最近;reward/动作空间设置可对照 | [VERIFIED]（项目内有原文 PDF） |
| DiffSCTG: Diffusion-Based Safety-Critical Trajectory Generation for AVs | Zhao & Zhan, 2025 | 扩散生成安全关键轨迹,输出 CSV 轨迹 | 你的扩散基线之一 + 方向最贴 | [VERIFIED]（项目内有原文 PDF） |
| High-Risk Trajectory Generation for AV Safety Testing based on In-Depth Crash Data | 2025 | crash data + 扩散生成高风险轨迹 | crash-data 驱动范式参照 | [CHECK] |

## 方向 4｜闭环安全关键仿真 + 被测 planner 设置
（对应痛点:避免「瞎子 ego」;被测对象应有真实规避能力。）

| 文献 | 出处/年 | 方法一句话 | 对我们的启示 | 标注 |
|---|---|---|---|---|
| STRIVE (见方向 2) | CVPR 2022 | 同上 | 被测 planner 设置的标准参照 | [VERIFIED] |
| Safe-Sim (见方向 1) | 2024 | 闭环 + 扩散对手 | 闭环验证协议参照 | [VERIFIED] |
| nuPlan: A closed-loop ML-based planning benchmark | Caesar et al., 2021/2022 | 大规模闭环规划基准,提供真实 planner 与闭环指标 | 你若要一个「非瞎子」被测 planner,可引 nuPlan 的 IDM/规则/学习 planner 作参照 | [CHECK] |

## 方向 5｜Surrogate Safety Measures（替代你自定义且耦合的阈值）
（对应痛点:你的 `near_miss<2.5` / `low_ttc<1.5` 与生成端 refine 瞄准距离耦合,构成循环论证;换 SSM 标准定义。）

| 文献 | 出处/年 | 内容 | 对我们的启示 | 标注 |
|---|---|---|---|---|
| Surrogate safety measures 综述(TTC / PET / DRAC / PSD / Time-to-Accident 定义) | 多篇 review（如 Mahmud et al. 2017; Arun et al. 2021） | 系统定义各 SSM 及其适用条件与阈值 | 用标准 SSM 定义替换自定义阈值,且生成端不得直接优化评估端同一阈值 | [CHECK]（务必核实具体 review 题名/作者） |

## 方向 6｜公平评测 / 真实性度量
（对应痛点:你当前唯一硬阻塞——ICG 与基线非同源场景;以及证明 diffusion 真实性价值。）

| 文献 / 思路 | 内容 | 对我们的启示 | 标注 |
|---|---|---|---|
| STRIVE / nuPlan 的「同源初始场景 + 多方法同测」设置 | 所有方法在同一组初始场景上评测 | 正是你需要的 source-matched 主表协议 | [VERIFIED]（思路层面） |
| 真实性度量:与真实分布的 JS divergence / Wasserstein（speed/accel/jerk 分布） | 量化生成轨迹与真实 INTERACTION 的分布距离 | 证明 conflict-graph/guidance 让对抗车更像真车,是 diffusion 的正面证据 | [VERIFIED]（方法层面） |
| 综述:A Survey on Safety-Critical Driving Scenario Generation — A Methodological Perspective | Ding et al., IEEE T-ITS 2023 | 安全关键场景生成方法论权威综述 | Related Work 的总框架与分类来源 | [VERIFIED] |

---

## 7. deep-research 检索结果（已合并，附 arXiv ID）

> 状态:deep-research 于 2026-06-23 在 verify 阶段被主动终止(省 token),**未产出最终综合报告,但 search/fetch 阶段已抓到大量论文**。导师从 workflow 日志中提取了 117 个论文 URL、17 篇带标题与 arXiv ID 的核心文献,核验后合并如下。
>
> ⚠️ **引用纪律(重要)**:下表 arXiv ID 由搜索 agent 抓取,**导师未逐一在 arxiv.org 上点开核对 ID↔标题是否精确对应**。个别条目可能 ID 与标题错配(例如 STRIVE 在日志中出现过两个不同 ID)。**Codex 引用前必须用 arxiv.org 核对每个 ID 对应的真实标题**,核不上的以标题为准重新搜。这些是高质量线索,不是免核的终稿。

| arXiv ID（待核） | 标题 / 方法 | 方向 | 对我们的启示 |
|---|---|---|---|
| 2112.05077 | **STRIVE**: Generating Useful Accident-Prone Driving Scenarios via a Learned Traffic Prior (CVPR 2022) | 闭环/可解 | 治"瞎子 ego";被测对真 planner 危险且可解的标准参照 |
| 2204.13683 | **KING**: Safety-Critical Scenarios via Kinematics Gradients (Hanselmann et al., ECCV 2022) | 物理可行对抗 | 你 refine 的"运动学可行对抗"同类,支撑 kinematic feasibility |
| 2210.12810 / 2306.04634 | **CTG**: Guided Conditional Diffusion for Controllable Traffic Generation (Zhong et al., 2023) | 扩散+guidance | 你 `_guided_step` 想做的范式:危险写成 guidance loss 注入,非脚本覆盖 |
| 2306.04300 | **CTG++**: Language-Guided Traffic Simulation via Scene-Level Diffusion (Zhong et al., CoRL 2023) | 扩散+可控 | 可控危险注入样板 |
| 2401.00391 | **Safe-Sim**: Safety-Critical Closed-Loop Traffic Simulation with Diffusion-Controllable Adversaries (Chang et al., 2024) | 扩散闭环对手 | 最贴"方案 B":diffusion 自身经 guidance 产生危险且闭环 |
| 2311.12858 | **DiffScene**: Diffusion-Based Safety-Critical Scenario Generation (Xu et al., AdvML/2023) | 扩散对抗 | 你 conflict/risk-guidance 的对照基准 |
| 2410.08453 | **AdvDiffuser**: Generating Adversarial Safety-Critical Scenarios via Guided Diffusion (2024) | 扩散对抗 | guided diffusion 对抗场景对照 |
| 2410.22094 | **LD-Scene**: LLM-Guided Diffusion for Controllable Adversarial Scenarios (2024) | LLM+扩散 | 若后期加 LLM 过滤器可引 |
| 2403.07065 | **CaDRE**: Controllable and Diverse Generation of Safety-Critical Scenarios using Real-World Trajectories | 可控+多样 | 支撑 conflict-graph 的"可控/多样"卖点 |
| 2405.16100 | **ReGentS**: Real-World Safety-Critical Driving Scenario Generation Made Stable (Yin et al., ECCV-W 2024) | 真实-危险权衡 | 帕累托式"真实-危险"论证范式 |
| 2310.12858 | **CAT**: Closed-loop Adversarial Training for Safe End-to-End Driving (CoRL 2023) | 闭环对抗 | 闭环对抗训练参照 |
| 2206.13371 | **A Survey on Safety-Critical Driving Scenario Generation — A Methodological Perspective** (Ding et al., IEEE T-ITS 2023) | 综述 | Related Work 总框架与分类来源（与项目内已有同篇,ID 可核） |
| 2306.14685 | Survey: Closed-loop / Safety-critical Scenario Generation for AD | 综述 | 闭环训练综述补充 |
| 2208.03242 | TTS-GAN-based pre-crash trajectory generation at unsignalized intersections | 交叉口 pre-crash | 你的直接对标支线(注:与桌面 PDF 的 Liu 2025 是否同篇需核) |
| 2009.07738 | Surrogate safety measures (TTC/PET/DRAC) conflict-based evaluation | SSM 指标 | 替换你自定义且耦合的危险阈值（注:此 ID 像综合检索条目,需核真实出处） |

> 其余 ~100 个 URL 多为同一批论文的不同版本(v1/v2/pdf/html)或作者检索页,无新增信息,未单列。

### 本批最该精读的 4 篇(按对项目价值排序)
1. **Safe-Sim (2401.00391)** — 直接回答"diffusion 能不能自己产生危险"(你 Round-1 被质疑的核心)。
2. **STRIVE (2112.05077)** — 闭环 + 危险可解,治"瞎子 ego"。
3. **CTG / CTG++ (2210.12810 / 2306.04300)** — guidance 注入危险的正确做法。
4. **ReGentS (2405.16100)** — 真实-危险权衡论证,对应你 ICG/DiffSCTG 互补叙事。

> 一手素材仍是写作主力(与上表互补):
> - `C:\Users\Hacker\Desktop\轨迹生成论文\literature_note.md` — 13 篇完整笔记(已聚合进 `PAIN_POINTS.md`)。
> - `...\危险轨迹生成参考文献精选.md` — 77 篇引用库。
> - `...\文献调研报告.md` — 技术演进 + 方法对比 + 评估三维度。

---

## 给 Codex 的引用纪律

1. 标 [CHECK] 的条目,引用前**必须**核实确切题名/作者/年份/出处;核不到就不要写进论文,宁缺毋滥。
2. 标 [VERIFIED] 的条目,引用前仍核对一次拼写与年份。
3. 这份清单是 Related Work 的弹药,不是终稿;按论文实际章节(Related Work / Method 对照 / Validation 协议 / Limitation)取用。
4. 三篇项目内已有 PDF（TTS-GAN intersection、Zhou MARL、DiffSCTG）是你最该精读并在实验框架上对齐的。
