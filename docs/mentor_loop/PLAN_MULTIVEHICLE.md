# PLAN — 扩多车（agent_slots≥3）专项作战计划

Author: Claude (mentor). Date: 2026-06-23.
决策来源:用户在 Round-7 后选定"扩多车"作为下一阶段重点,以让核心卖点 P-C(突破两车交互)真正成立。
本文件是给 Codex 的执行蓝图 + 风险预判。导师不改代码,Codex 执行;每步附"生效自检"。

## 0. 为什么要扩多车（问题陈述）

框架审计(2026-06-23)发现:
- 当前 `agent_slots=2` → 每个 rollout 恒定只有 ego + 2 非ego车(1 primary + 1 support)。
- `risk_refine` **只精修 primary(slot0)**(`icg_diffusion_adapter.py` line ~1462: `if agent_slot == 0`),support 车只是普通回放。
- 历史 ablation 中 support guidance 对危险性零贡献。

后果:论文最想打的差异化卖点 P-C「突破只盯两车交互」**名不副实**——实际只比两车多 1 辆,且那辆没被证明有用。审稿人会问"这跟两车方法本质区别在哪"。

## 1. 核心原则（最容易踩的坑）

> **扩多车 ≠ 把 `agent_slots` 改成 3。**
> 若新增 support 车仍只是背景回放、不参与危险构型,ablation 照样显示零贡献 → 等于换个数字重蹈 P-C 覆辙,白扩。
> **必须让新增车对危险有可验证的贡献**,否则不要做。

这是本计划的成败点。Codex 每做一步都要回答:"这辆新增车,如果删掉,危险指标会变吗?"——若不会,设计就是错的。

## 2. 三步走（每步含生效自检,做不过不许进下一步）

### Step 1：扩槽位 + 重训（基础设施）
- 改 `agent_slots=3`(ego + primary + 2 support),重训 ICG 模型。
- seed 文件**不用改**(support 车在生成时由 `_select_support_agents` 自动选),但要确认:有足够多的 seed 在其源窗口内真的有 ≥3 个可用非ego车,否则很多 rollout 的第 3/4 槽是空的(active=0)。
- **生效自检 1**:统计重训后生成的 rollout 里,实际 active 非ego车数的分布。若大量 rollout 仍只有 2 车(凑不齐),说明 seed 池场景车太稀疏 → 需换/筛车更密的 seed,否则扩槽无意义。

### Step 2：让 support 车参与危险（关键设计,决定成败）
当前 support 只回放。要让它有贡献,二选一(建议先做 A,简单且可解释):
- **方案 A(推荐):support 协同精修。** 把 `risk_refine` 或一个轻量 guidance 扩展到 support 车,让它们朝"封堵 ego 规避路径 / 第二冲突点"运动,而非对心撞 ego(避免又变成 N 辆车一起对撞的脚本)。物理可行约束照旧。
- **方案 B:guidance-only 多车协同。** 不用脚本精修,纯靠 `support_guidance` 损失在采样时让 support 车形成多车合围,blend 调低让 diffusion 主导。更诚实但更难调。
- **生效自检 2(最重要)**:做"删 support 车"对照——同样场景,有/无 support 车两版,比 ego 的 collision/near-miss/min-dist。**若 support 车的存在不改变 ego 危险指标,本步失败**,回炉重做方案。这是证明"多车有贡献"的唯一硬证据,也是 P-C 卖点的命根。

### Step 3：多车 ablation + 主表重跑
- 在 source-matched 协议下,跑"2车 vs 3车 vs 4车"的危险与真实性对比;以及 support 车的 leave-one-out ablation。
- **生效自检 3**:多车 ablation 必须显示新增车有**非零、可解释**的危险或真实性贡献(如:多车制造了两车给不出的"间接碰撞 / 规避受阻"模式)。这是写进论文支撑 P-C 的核心证据。

## 3. 三条红线（防止重蹈覆辙）

1. **别让多车变成"N 车一起对心撞 ego"的脚本** —— 那是 Round-1 refine 问题的多车放大版,审稿人一眼识破。support 车应制造"结构性危险"(封堵、连锁、第二冲突点),不是叠加碰撞数。
2. **每步先证伪自己再报 done** —— 沿用 Round-2/3 教训:"改了 agent_slots + 重训完成"≠"多车有贡献"。必须过生效自检。
3. **诚实优先于好看** —— 若扩到 3 车后 support 仍证不出贡献,诚实结论是"主冲突对是危险主因,支撑车贡献有限",据此弱化 P-C,而不是调参硬凑。

## 4. 与现有进度的衔接

- 当前 P0 已清(source-matched 终表),CI/真实性分析是 P1。
- 扩多车是**新的一条主线工作**,会让主表/ablation 全部重跑。建议:
  - 先把当前 2 车版本的 CI + 真实性分析做完、**存档为 v1 结果**(保底,万一多车不 work 还能写)。
  - 再开扩多车 v2;若 v2 的多车贡献成立,v2 升为主结果,v1 进对照。
- 不要直接覆盖 2 车结果——保留回退路径。

## 5. 后续(暂不做,记录待议)

- 多路口泛化(EP0/EP1/MA + 中德路口):数据现成,无需重训,只需重跑生成+验证。等多车定下来后再做,作为泛化性补强(堵"换路口还成立吗")。
- 环岛/汇入场景:工程量大,标题可升级但慎选,留作未来工作。

## 6. 给 Codex 的执行指令（命令式）

1. 设 `agent_slots=3`,用现有 seed 池重训 ICG 模型;输出新 model_card,记录 num_training_samples。
2. 自检 1:统计新模型生成 rollout 的 active 非ego车数分布;若 >30% rollout 凑不齐 3 车,报告并停下等指示(可能需筛更密的 seed)。
3. 实现方案 A:把危险精修/guidance 扩展到 support 车,目标是封堵 ego 规避路径或第二冲突点,保持物理可行;不要做成多车对心撞。
4. 自检 2(硬门槛):同场景 有/无 support 车 两版对比 ego 的 collision/near-miss/min-dist;若 support 不改变 ego 危险,回炉。把对比数写进报告。
5. 在 source-matched 协议下重跑 2/3/4 车对比 + support leave-one-out ablation。
6. 全程保留 2 车 v1 结果,不覆盖;多车成立才升 v2 为主。
7. 每步在 STUDENT_REPORT 里报"自检通过/未通过 + 具体数字",未过不报 done。
