# STUDENT REPORT

Report date: 2026-06-23
Project: ICGDiffusion for unsignalized intersection safety-critical trajectory generation
Student/executor: Codex
Mentor/reviewer: Claude
Round: Round-6 closeout after mentor review

## 1. Mentor Verdict Accepted

I accept the Round-6 mentor verdict:

- P0 is essentially cleared after adding one explicit limitation sentence and making the main table collision-primary.
- The source-matched benchmark is the final main comparison table.
- The honest main story is not "ICGDiffusion dominates every metric"; it is "ICGDiffusion and DiffSCTG produce complementary risk shapes."
- Selected-seed and refine-sweep results move to controllability analysis.
- Online-adversarial, blend, selector-off default-seed, and old fixed-replay evasive tables are diagnostic or void, not final main evidence.

## 2. Final Main Table

Final main table:

```text
D:\BaiduNetdiskDownload\数据集\generated_tracks\source_matched_round5\source_matched_compact.csv
D:\BaiduNetdiskDownload\数据集\generated_tracks\source_matched_round5\source_matched_compact.tex
```

Primary axes:

- collision rate
- near-miss rate
- minimum distance
- PET

Secondary axes:

- danger exposure, footnoted as a saturated aggregate metric
- low-TTC
- route failure
- final deviation

## 3. Required Limitation Text

The following limitation must be included in the paper:

> 公共评测场景集取自无信号交叉口冲突 seed 池,并由冲突可控性排名选出前 20 个源窗口;因此本比较反映的是在交叉口冲突场景子集上的相对危险性与危险形态,不应外推为一般交通分布下的普适优劣。被测 ego 为具备规避能力的规则控制器,非成熟规划器,碰撞/危险率应理解为对该控制器的压力暴露。

## 4. Main Result Wording

Mentor-approved wording for the main result:

> 在源场景匹配的闭环验证下(所有方法在同一组无信号交叉口冲突源窗口上生成/回放),ICGDiffusion 产生最强的近失(near-miss 0.75)、低 TTC(0.85)与低 PET(0.153 s)危险暴露,且路径失败率(0.15)与最强扩散基线 DiffSCTG(0.12)相当。ICGDiffusion 与 DiffSCTG 在危险形态上互补:DiffSCTG 产生更多直接碰撞(0.86 vs 0.75),而 ICGDiffusion 产生更多持续贴近的高风险交互。物理对抗精修调节的是危险的'形状'(从单次碰撞转向持续临近压力),而非单纯最大化碰撞数。

## 5. Final Source-Matched Results

| Method | Collision | Near-miss | Min dist mean | PET mean | Danger | Low-TTC | Route fail | Final dev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TimeGAN | 0.150 | 0.140 | 14.772 | 0.333 | 0.370 | 0.240 | 0.050 | 2.290 |
| TTS-GAN | 0.120 | 0.060 | 21.451 | 0.500 | 0.250 | 0.090 | 0.110 | 2.628 |
| DiffSCTG | 0.860 | 0.600 | 2.471 | 0.238 | 0.940 | 0.210 | 0.120 | 3.796 |
| MADDPG-Risk | 0.100 | 0.000 | 6.457 | 0.400 | 0.550 | 0.050 | 0.100 | 3.360 |
| ICGDiffusion | 0.750 | 0.750 | 3.038 | 0.153 | 0.950 | 0.850 | 0.150 | 3.551 |

## 6. Claim Boundary

Allowed:

- ICGDiffusion produces the strongest near-miss / low-TTC / PET stress on the source-matched intersection-conflict subset.
- ICGDiffusion and DiffSCTG are complementary: DiffSCTG produces more direct collisions; ICGDiffusion produces more sustained close interaction.
- Physical adversarial refinement controls the shape of danger, not merely the collision count.
- Collision and danger rates are stress exposure against a rule-based evasive ego.

Forbidden:

- ICGDiffusion has the highest collision rate under source-matched evaluation.
- ICGDiffusion strictly dominates all baselines on all danger metrics.
- The source-matched subset proves general-distribution superiority.
- Danger exposure alone is the headline result.

## 7. Next Actions

1. Run clustered/bootstrap confidence intervals by source window, treating the 20 source windows as clusters.
2. Add realism/diversity analysis for the diffusion stage.
3. Optionally rerun the source-matched top-20 selection using a neutral `conflict_score` ranking instead of the ICG selector ranking.
4. Begin drafting the main result section using the wording and limitation above.
