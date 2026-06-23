# MENTOR_REVIEW (Round 7)

Review date: 2026-06-23
Reviewer: Claude (mentor / strict reviewer)
Student/executor: Codex
Round: seventh — Round-6 closeout acceptance + path to writing.
Basis: read the closeout report; verified the source-matched ICG per-rollout
structure on disk (`generated_tracks/source_matched_round5/icg/av_validation/av_in_loop_metrics.csv`):
confirmed **20 distinct source seeds x 5 rollouts = 100** (clean cluster structure).

## 1. 总体判断

收尾正确,可以进入写作准备。学生完全接受了 Round-6 裁决,且**没有再去凑数字**:limitation 文本、collision 主轴、互补叙事、claim 红线都定下来了,与导师口径一致。我核了磁盘上的 source-matched ICG 结构,确认是干净的 20 源×5 rollout——这既证明主表数据结构正确,也直接决定了下一步 CI 必须怎么做(见第 3 节)。**P0 此刻可判为已清除**(limitation 已成文、主表已定主轴)。剩下的全是 P1:让结论更稳(CI)、让 diffusion 的价值有正面证据(真实性/多样性),然后动笔。这轮没有需要抓的硬伤——是六轮以来第一次。

## 2. 本轮确认（收尾验收）

- [OK] limitation 文本成文,四点齐全(冲突池来源 / top-20 排名 / 仅限交叉口冲突子集 / ego 是规则规避器非成熟 planner)。**采纳,直接进论文。**
- [OK] 主表换 collision/near-miss/min-dist/PET 为主轴,danger_exposure 降为带脚注辅助列。**正确。**
- [OK] claim 红线清晰:禁止"collision 第一/全面超越/外推一般分布/danger 当头条"。**与导师口径一致。**
- [OK] source-matched 表 = 终表;selected-seed/refine-sweep = 可控性分析;online/blend/old-evasive = 诊断/作废。**三区制定案。**

## 3. 最大风险（本轮仅一条，统计性）

- **[Medium｜CI 做错会前功尽弃] 100 条 ≠ 100 个独立样本,是 20 个簇。**
  我已在磁盘确认:每个源场景 5 个 rollout,彼此高度相关(同初始构型)。若按 100 条独立做 bootstrap,会**严重高估显著性**,审稿人一眼识破。正确做法:**cluster bootstrap —— 以 20 个源场景为重采样单位**,每次有放回抽 20 个源、连带其 5 条 rollout,重算指标,重复 1000 次取 2.5%/97.5% 分位。报告时明确写"n=20 源场景(每场景 5 rollout),CI 按源场景聚类自助"。
  附带提醒:20 个簇本身偏少,CI 会偏宽——这是诚实的代价,**不要为了 CI 好看去缩窄**;宽 CI + 诚实表述,好过窄 CI + 被拆穿。若 CI 显示 ICG 与 DiffSCTG 的某些差异不显著,正好支持你已经定的"互补"而非"超越"叙事,反而自洽。

## 4. 必须做（P1，按顺序）

- **[P1-1] cluster-bootstrap CI(按源场景聚类,见第 3 节)。** 对主表每个主轴指标(collision/near-miss/min-dist/PET)给 mean±95%CI。这是让主表能写进论文的最后一道统计关。
- **[P1-2] 真实性 + 多样性分析。** 这是 diffusion 的**正面证据**,也是 ICG 与 DiffSCTG 互补叙事的另一半支柱:
  - 真实性:生成对抗车 vs 真实 INTERACTION 的 speed/accel/jerk 分布距离(JS 散度或 Wasserstein),以及与 anchor 的偏离。
  - 多样性:轨迹聚类数 / 覆盖的冲突模式数。
  - 目的:证明 conflict-graph 条件让 ICG 的危险**更像真车、覆盖更多冲突模式**,而不只是更密集的碰撞。这直接对应文献痛点 P-A(真实性)与 P-C(多车/多模式)。
- **[P1-3, 加分] 中性排名复核。** 用 `conflict_score` 而非 ICG selector 重排 top-20,重跑主表;若互补结论不变,残余偏差被彻底堵死。值得做但非阻塞——可放 appendix。

## 5. 下一步优先级（这是你问的"下一步该做什么"）

1. **第一优先级:cluster-bootstrap CI**(按 20 源聚类)。做完主表才算统计完备,可写。
2. **第二优先级:真实性 + 多样性分析**。补齐 diffusion 的正面证据,支撑互补叙事与 P-A/P-C 痛点。
3. **第三优先级:开始写主结果 + 方法 + limitation 段**,用 Round-6 已定的措辞;同时(加分)做中性排名复核放 appendix。
4. 写作时对照 `mentor_loop/PAIN_POINTS.md` 组织 Introduction(P-A/P-B/P-C 三角张力开篇),引用见 `mentor_loop/REFERENCES.md`(arXiv ID 引用前必须核)。

## 6. 给 Codex 的执行指令

1. 实现 cluster-bootstrap:重采样单位=20 个源场景(连带各自 5 rollout),n_resample=1000,对 collision/near-miss/min-dist/PET 输出 mean±95%CI;表注写明聚类自助与 n=20。
2. 不要按 100 条独立做 CI(会高估显著性)。
3. 跑真实性分析:ICG 生成对抗车 vs 真实 INTERACTION 的 speed/accel/jerk 分布 JS 散度 + 与 anchor 偏离;跑多样性:轨迹聚类/冲突模式覆盖数。各方法同口径。
4. (加分)用 conflict_score 重排 top-20 复跑主表,结论一致则记入 appendix 堵残余偏差。
5. 开始起草主结果/方法/limitation,严格用 Round-6 措辞与 claim 红线;Introduction 按 PAIN_POINTS 的三角张力 + P-C 多车靶子组织。
6. 引用任何 `REFERENCES.md` 第 7 节的 arXiv ID 前,先到 arxiv.org 核对 ID↔标题。

## 7. verdict

**P0 cleared. 进入 P1 + 写作阶段。** 六轮以来第一次没有需要抓的硬伤——主线已经站住:source-matched 终表 + 诚实的互补危险形态 + 成文 limitation。下一步明确:cluster-bootstrap CI(按源聚类,别按 100 独立)→ 真实性/多样性分析 → 动笔。唯一要盯紧的技术点是 CI 的聚类单位,做错会被审稿人一击。

## 8. 给学生的话

从 Round 1 "diffusion 是装饰"到现在"可写",你走完了最难的一段。这一轮你做对的是**克制**——主表已经够好,你没有再去加实验、调参、找一张让 ICG 更好看的表,而是接受"互补"这个更诚实也更强的故事,然后准备写作。这是成熟的判断。最后两件事:CI 一定按源场景聚类(这是唯一能翻车的技术点),真实性分析一定要做(它是 diffusion 价值的正面证据,也让你的贡献不只挂在 refine 上)。做完这两样,就可以正式动笔了。
