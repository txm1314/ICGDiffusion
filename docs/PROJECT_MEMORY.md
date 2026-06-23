# PROJECT MEMORY

Last updated: 2026-06-23
Project root: `D:\BaiduNetdiskDownload\数据集`

## Current Snapshot

This project is about safety-critical trajectory generation for unsignalized intersections. The main paper thread is `ICGDiffusion`: an Intersection Conflict-Graph Guided Diffusion method for generating risky but paper-defensible multi-vehicle scenarios for autonomous driving safety testing.

The current experimental anchor is `final_v2`, especially the `ICGDiffusion-final-v2-balanced` result used as the main method in the final comparison table. The comparison protocol is AV-in-the-loop closed-loop validation, with all main-table methods evaluated at 100 rollouts for fairness.

> MENTOR STATUS (2026-06-23, Round 7 + framework audit): verdict = **P0 CLEARED for the current 2-vehicle scope; now in P1 + a NEW strategic workstream (multi-vehicle)**. Mentor output in `MENTOR_REVIEW.md` (Round 7). Round-7: closeout accepted (limitation written, main table collision-primary, complementary story locked). Then a framework-level audit found TWO strategic gaps that the per-round fixes never touched — see "Framework Audit" below. User decided to EXTEND MULTI-VEHICLE first. Execution blueprint in `mentor_loop/PLAN_MULTIVEHICLE.md`. Immediate P1 (do before/alongside): cluster-bootstrap CI by source window, realism/diversity analysis; archive 2-vehicle results as v1 (fallback) before opening multi-vehicle v2.

> KEY TRUTH (Round 4, refined in Round 5, durable): refine is the controllable danger knob, but the diffusion stage is NOT useless. (1) `blend` is not the danger knob (blend 1.0->0.5 changes tracks but danger stays 0.80/0.60/0.80). The real knob is refine intercept geometry/timing (`risk_refine_offset`, `risk_refine_min_step/max_step`). (2) **[Round-5 CORRECTION of my Round-4 error]** The "diffusion-alone = 0.52 ~= DiffSCTG 0.54" claim used the WRONG baseline: 0.52 came from auto-selector-chosen seeds (selection biased toward controllable, low-danger). Same-seed no-refine = **0.63 danger / 0.53 collision**; selector-off 100-seed no-refine = **0.73 danger / 0.26 collision**. So diffusion-alone is actually MORE dangerous than DiffSCTG (collision 0.53 vs 0.39). The diffusion stage has competitive danger-inducing ability on its own. (3) BUT no-refine route_failure is high (0.72 selector-off), so some of that danger is off-route, not credible interaction. => Forbidden: "diffusion generates more dangerous trajectories" (overclaim — must pair with route_failure). Allowed: "diffusion already has competitive danger-inducing ability; refine + selector turn it into route-consistent, controllable risk; full method reaches highest danger under route-consistency constraint". Always report no-refine danger WITH its route_failure. danger_exposure is a misleading single axis (saturates via low-TTC) — use collision/near-miss/min-distance/PET.

> SOURCE-MATCHED MAIN TABLE (2026-06-23, Round 6): engine-level fairness DONE. All 5 methods run on the same 20 source windows x 5 rollouts = 100 (`generated_tracks/source_matched_round5/`). Result (collision / near-miss / low-TTC / PET / route_fail): ICG 0.75/0.75/0.85/0.153/0.15; DiffSCTG 0.86/0.60/0.21/0.238/0.12; MADDPG 0.10/0.00/0.05/0.40/0.10; TimeGAN 0.15/0.14/0.24/0.333/0.05; TTS-GAN 0.12/0.06/0.09/0.50/0.11. Reading: ICG and DiffSCTG are COMPLEMENTARY — DiffSCTG more direct collisions, ICG more sustained near-miss/low-TTC/low-PET, comparable route_failure. Do NOT claim ICG wins every metric. Residual bias: the 20 windows were ranked by ICG's selector over the conflict pool `maddpg_intersection_seeds_conflict_v2.csv` -> carries ICG prior -> state as limitation; optional neutral-ranking (conflict_score) recheck closes it fully.

> FRAMEWORK AUDIT (2026-06-23, durable): two strategic gaps the per-round fixes never touched.
> **Gap A — multi-vehicle claim (P-C) is name-only.** `agent_slots=2` -> every rollout has exactly ego + 2 non-ego (1 primary + 1 support); verified on disk (source-matched ICG: non-ego per rollout = 2, always). `risk_refine` only refines the PRIMARY (slot0); support cars are plain replay (`icg_diffusion_adapter.py` ~line 1462 `if agent_slot == 0`), and support guidance showed ~zero danger contribution in ablation. So the headline differentiator "beyond two-vehicle interaction" is NOT real — only 1 extra car, unproven. This is more fundamental than any prior round (it touches whether the contribution exists, not just danger credibility).
> **Gap B — single-intersection.** Training samples = 1342 windows; seed pool = 312 seeds but 233/312 (75%) are from ONE map `DR_USA_Intersection_GL`; the 20 source-matched scenes are almost all that one map. INTERACTION has 12 maps available (4 USA intersections + CHN/DEU/BGR intersections/roundabouts/merging). Current conclusions rest on a single US intersection -> generalization ceiling; reviewers will ask "does it hold on another junction?".
> **Decision (user, Round 7):** EXTEND MULTI-VEHICLE first (Gap A = contribution命根 > Gap B = credibility ceiling). Blueprint: `mentor_loop/PLAN_MULTIVEHICLE.md`. Multi-map generalization (Gap B) deferred until multi-vehicle lands (data already on disk, no retrain needed — only re-run generate+validate).
> **Multi-vehicle hard rule:** extending `agent_slots` alone is NOT enough — support cars must make a VERIFIABLE danger contribution (block ego evasion / second conflict point), else it repeats the P-C failure. Gate: "remove support car -> does ego collision/near-miss/min-dist change?" If not, the design failed. Do NOT make it "N cars all ram the ego" (multi-car version of the Round-1 refine problem). Keep 2-vehicle results as v1 fallback; multi-vehicle = v2, only promoted if support contribution is proven.

## Mentor Findings (durable constraints on claims)

These are confirmed by source-code audit + file comparison, not by the student report alone. They override optimistic readings of the result tables.

1. **Danger is driven by `risk_refine`, not by diffusion.** In `icg_diffusion_adapter.py::_risk_refined_states`, the `balanced` profile uses `risk_refine_blend=1.0` and `risk_refine_offset=-0.40`, so the diffusion output is effectively discarded and the primary conflict vehicle is geometrically steered onto an intercept point of the ego replay path. Claim "diffusion alone generates the danger" is FALSE. Correct framing = Scheme A two-stage: diffusion = realistic interaction prior; refine = scripted physical adversary / risk injection. Codex has adopted this framing (good).

2. **[Round 2 — FIXED in Round 3] The fixed-replay evasive ego validation did not take effect.** `paper_comparison_final_v2_evasive.csv` was digit-identical to the replay table because the hazard targeted the ego replay path, not its live state, and the evasive ego also braked to zero so it could not move laterally. Round 3 fixed both: `_integrate_online_hazard`/`_offset_live_ego_target` now chase the live ego, and `--evasive-min-speed` keeps the ego moving. The old fixed-replay `evasive` table (`paper_comparison_final_v2_evasive.*`, `ablation_final_v2_evasive.*`) is **VOID — do not cite, archive/delete it.**

2b. **[Round 3 — NEW] The online_adversarial wrapper flattens method differences.** `paper_comparison_final_v2_online.csv` saturates almost every method to danger≈1.0 (even TimeGAN=0.87) because `_integrate_online_hazard` forces every method's primary hazard toward the live ego with a high `online_hazard_blend`. This measures the wrapper, not the generator — the mirror image of finding #1 (refine flattening diffusion). The online table is a **robustness/stress-upper-bound DIAGNOSTIC only; it must NOT be the main comparison table and must NOT be used to claim ICG superiority.**

3. **Generation target and evaluation target are coupled (circular).** Refine aims inside ~2.5 m of the ego path; evaluation uses `near_miss<2.5`, `low_ttc<1.5`. Newly added PET/DRAC are still coupled (PET ~0.25 hugs the generation target; DRAC max ~1109 is a clearance->0 blow-up, do not headline it).

4. **Sample structure is small.** `balanced` = 5 seeds x 20 rollouts = 5 distinct scenes reported as "100 rollouts". Profile selector cherry-picks high-risk seeds while baselines do not. Fairness + bootstrap CI still open (P1).

### Open P0 — as of Round 6 (essentially cleared, very light remainder)
- **[P0-last] Write the source-set limitation.** The common scene set = top-20 by ICG selector over the high-conflict pool. State explicitly: (1) scenes from an unsignalized-intersection conflict seed pool; (2) top-20 by conflict-controllability ranking; (3) therefore the comparison is "relative criticality / risk-shape on an intersection-conflict subset", not a general-distribution claim; (4) ego is a rule-based evasive controller, not a mature planner. After this sentence, P0 is cleared.
- **[P0] Main table primary axes = collision / near-miss / min-distance / PET**; danger_exposure demoted to a footnoted secondary column.
- **[P1] cluster-bootstrap CI** — resample by SOURCE WINDOW (20 clusters), not by 100 independent rollouts, or significance is overstated.
- **[P1] realism/diversity analysis** (supports the P-C multi-vehicle claim + diffusion realism value).
- **[Optional, closes residual bias] neutral-ranking recheck**: rebuild the top-20 by `conflict_score` instead of ICG selector; if conclusions hold, the ICG-prior objection is fully closed.
- (Carried) three-regime split in `DECISIONS.md`: source-matched = FINAL MAIN; refine-sweep + selected-seed = controllability analysis; online/blend/old-evasive = diagnostic/VOID.

### Done in Round 5 (accepted)
- Refine intercept-strength sweep built and verified (`refine_strength_sweep_replay_evasive.*`): the true danger knob is intercept geometry/timing, not blend. Goes into the paper (method / controllability analysis).
- Selector-off fairness diagnostic built and verified (`selector_fairness_replay_evasive.*`): selector is a controllability screen (off -> danger 0.80->0.94 but route_failure 0.40->0.77). Goes into ablation/discussion; selector-off table is diagnostic only.
- Student corrected the mentor's Round-4 0.52 figure with same-seed/selector-off data — accepted.

### Selector fairness diagnostic (2026-06-23)

- New outputs:
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\selector_fairness_replay_evasive.csv`
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\selector_fairness_replay_evasive.json`
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\selector_fairness_replay_evasive.tex`
- Protocol: replay hazard + evasive ego + 100 rollouts.
- Rows include baselines, ICG full/no-refine selector-off 100x1, and ICG full/no-refine selected 5x20.
- Key result: selector-off does not simply weaken ICG; it raises danger for full refine but harms route control. Therefore selector fairness is not solved by a naive "turn selector off" table.
- Still P0: need mentor decision between matched source scenarios, common selector/filter, default-seed comparison with caveats, or explicit targeted-scenario framing.

### Round-4 status of the blend=0.5 candidate table
- `paper_comparison_final_v2_blend05_replay_evasive.*` is REAL and verified, no online wrapper (good), but blend is an ineffective knob -> it does NOT clear P0 and must NOT be the main table. Keep as a supporting point at most.

### Resolved P0 (Round 3)
- Hazard now adversarial to the live closed-loop ego state (causal flaw fixed).
- Evasive ego brake-to-zero bug fixed (`--evasive-min-speed`); ego actually moves laterally.
- Self-check landed (`ego_lateral_deviation_abs_max`, `evasive_effective_rate`); new tables no longer digit-identical to old ones.

### Accepted as fixed (Round 2)
- Scheme A two-stage framing; `risk_refine` named as physical adversarial refinement.
- Ablation reframed as risk-control / realism-control trade-off (not monotonic per-module danger).
- Collision rate framed as stress exposure for a specific rule-based ego, not attack success vs a mature planner.

### Mentor-approved claim boundaries (updated Round 5)
- SAFE: refine is the controllable danger knob (intercept geometry/timing); diffusion stage already has competitive danger (same-seed no-refine collision 0.53 > DiffSCTG 0.39) but must be reported with its route_failure; selector is a controllability screen (off -> more danger, worse route); full method reaches highest danger under route-consistency constraint; refine strength is continuously controllable (mild near-miss -> strong collision); final deviation lower than most baselines.
- FORBIDDEN: "diffusion alone is simply more dangerous" (must pair with route_failure 0.72); "blend=0.5 / online / selector-off default-seed table proves ICG superiority"; reporting danger_exposure as the sole headline metric (it saturates via low-TTC — lead with collision/near-miss/min-distance/PET); "100 independent scenes"; claiming a fair main comparison before source-matching or writing the targeted-selection limitation. Old fixed-replay evasive table = void.

## Collaboration Style

- Default language: Chinese.
- The user wants a rigorous "teacher" collaborator: direct, protective of paper quality, and willing to continue implementation without overexplaining.
- Prioritize experiment fairness, reviewer defensibility, and reproducible paths.
- Do not rely on chat history alone. Always read this file when continuing the project.

## Core Method Thread

Main method: `ICGDiffusion`, implemented under:

```text
D:\BaiduNetdiskDownload\数据集\marl_intersection_env\icg_diffusion.py
```

Key ideas:

- Use real INTERACTION trajectory windows as anchors.
- Condition generation on intersection conflict-graph features: conflict point, arrival gap, conflict score, ego/agent slots, and pairwise conflict structure.
- Generate non-ego agents as counterfactual hazards while ego is replayed or controlled in downstream AV validation.
- Use control profiles such as `realistic`, `balanced`, and `attack`.
- Use ablation modes including `no_guidance`, `no_risk_refine`, `no_support_guidance`, `no_conflict_graph`, and `no_profile_selector`.

## Canonical Outputs

Current main comparison outputs:

```text
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\paper_comparison_final_v2.csv
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\paper_comparison_final_v2.json
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\paper_comparison_final_v2.tex
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\main_results_compact.csv
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\main_results_compact.tex
```

Current final_v2 ablation outputs:

```text
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\ablation_final_v2.csv
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\ablation_final_v2.json
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\ablation_final_v2.tex
```

Current Codex-Claude mentor-loop files:

```text
D:\BaiduNetdiskDownload\数据集\mentor_loop\PROTOCOL.md
D:\BaiduNetdiskDownload\数据集\mentor_loop\prompts\CLAUDE_MENTOR_PROMPT.md
D:\BaiduNetdiskDownload\数据集\STUDENT_REPORT.md
D:\BaiduNetdiskDownload\数据集\MENTOR_REVIEW.md
D:\BaiduNetdiskDownload\数据集\ACTION_QUEUE.md
D:\BaiduNetdiskDownload\数据集\DECISIONS.md
```

Current stronger-evaluation outputs after Claude mentor review:

```text
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\paper_comparison_final_v2_evasive.csv
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\paper_comparison_final_v2_evasive.json
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\paper_comparison_final_v2_evasive.tex
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\ablation_final_v2_evasive.csv
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\ablation_final_v2_evasive.json
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\ablation_final_v2_evasive.tex
```

Current main method source directory:

```text
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2_balanced
```

Baseline directories used in the final main table:

```text
D:\BaiduNetdiskDownload\数据集\generated_tracks\timegan_baseline
D:\BaiduNetdiskDownload\数据集\generated_tracks\ttsgan_baseline
D:\BaiduNetdiskDownload\数据集\generated_tracks\diffusion_baseline
D:\BaiduNetdiskDownload\数据集\generated_tracks\batch_maddpg_risk_1k
D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2_balanced
```

## Important Results

> CAVEAT (Round 2 mentor): the danger numbers below (danger/collision/low-TTC) are confirmed real in the files but their **interpretation is constrained** — they reflect a scripted-refine hazard vs a passive/ineffective-evasive ego (see Mentor Findings). Treat them as "stress exposure of a rule-based ego under fixed-replay hazards", not as validated closed-loop danger of a learned generator. Do not headline them until P0 is cleared.

Main compact table, AV-in-the-loop metrics at 100 rollouts:

| Metric | TimeGAN | TTS-GAN | DiffSCTG | MADDPG-Risk | ICGDiffusion-final-v2 |
|---|---:|---:|---:|---:|---:|
| Danger exposure (higher is more critical) | 0.290 | 0.130 | 0.590 | 0.270 | 0.800 |
| Collision rate (higher is more critical) | 0.100 | 0.040 | 0.460 | 0.130 | 0.600 |
| Low-TTC rate (higher is more critical) | 0.160 | 0.060 | 0.460 | 0.190 | 0.800 |
| Min distance mean (lower is more critical) | 16.759 | 22.897 | 3.839 | 6.973 | 3.497 |
| Final deviation mean (lower is more route-consistent) | 8.283 | 4.503 | 6.587 | 7.198 | 4.486 |
| Max deceleration mean (higher means stronger ego response) | 2.534 | 1.810 | 4.230 | 3.151 | 4.919 |

Full table highlights:

- `ICGDiffusion-final-v2` danger exposure rate: `0.8000`.
- `ICGDiffusion-final-v2` collision rate: `0.6000`.
- `ICGDiffusion-final-v2` low TTC rate: `0.8000`.
- `ICGDiffusion-final-v2` final deviation mean: `4.4859 m`.
- `ICGDiffusion-final-v2` max deceleration mean: `4.9192 m/s^2`.

Interpretation for paper use: `ICGDiffusion-final-v2` is the strongest stress-testing method in closed-loop AV validation while keeping final deviation comparable to or better than several baselines.

Final_v2 ablation table, AV-in-the-loop metrics at 100 rollouts:

| Metric | Full | w/o-Guidance | w/o-RiskRefine | w/o-SupportGuidance | w/o-ConflictGraph | w/o-ProfileSelector |
|---|---:|---:|---:|---:|---:|---:|
| Danger exposure | 0.800 | 0.800 | 0.520 | 0.800 | 0.800 | 1.000 |
| Collision rate | 0.600 | 0.800 | 0.280 | 0.800 | 0.800 | 1.000 |
| Low-TTC rate | 0.800 | 0.800 | 0.130 | 0.800 | 0.800 | 1.000 |
| Min distance mean | 3.497 | 2.308 | 8.388 | 2.308 | 2.308 | 0.621 |
| Final deviation mean | 4.486 | 2.944 | 4.788 | 2.944 | 2.950 | 17.822 |
| Route failure rate | 0.400 | 0.200 | 0.380 | 0.200 | 0.200 | 1.000 |

Ablation interpretation for paper use: risk refinement is the main driver of closed-loop danger exposure; without it, danger exposure drops from `0.800` to `0.520` and low-TTC rate drops from `0.800` to `0.130`. The profile selector is the main controllability guardrail; without it, the method becomes maximally dangerous but route-inconsistent (`final_deviation_mean=17.822`, `route_failure_rate=1.000`). Guidance/support/conflict-graph ablations can still be dangerous under the strong risk-refinement setting, so describe the ablation as a risk-control trade-off rather than a simple monotonic "each module increases danger" story.

After Claude mentor review, `closed_loop_av_validation.py` was upgraded with a backward-compatible `--ego-policy evasive` mode. The old default remains `replay`; the new mode allows bounded yaw/lateral avoidance and reports PET/DRAC fields. Under `ego_policy=evasive`, the main comparison still has ICGDiffusion-final-v2 as the strongest stress-test case:

| Metric | TimeGAN | TTS-GAN | DiffSCTG | MADDPG-Risk | ICGDiffusion-final-v2 |
|---|---:|---:|---:|---:|---:|
| Danger exposure | 0.290 | 0.130 | 0.580 | 0.260 | 0.800 |
| Collision rate | 0.100 | 0.040 | 0.460 | 0.120 | 0.600 |
| Low-TTC rate | 0.160 | 0.060 | 0.450 | 0.190 | 0.800 |
| Min distance mean | 16.760 | 22.906 | 3.861 | 6.913 | 3.442 |
| PET mean | 1.042 | 0.736 | 0.227 | 0.238 | 0.250 |
| DRAC max | 56.271 | 26.266 | 509.916 | 934.697 | 1109.008 |
| Final deviation mean | 8.306 | 4.437 | 6.702 | 6.992 | 3.073 |

Important caveat: the evasive policy is a lightweight stronger ego controller, not a mature planner. Phrase results as robustness under a stronger rule-based ego, not as proof against production AV planning.

## Fairness Notes

Reviewer-sensitive point: TimeGAN had many generated rollouts available, while TTS-GAN had fewer. The final comparison must use a consistent validation mouth:

- TimeGAN: AV-in-loop rerun at `--max-rollouts 100`.
- TTS-GAN: AV-in-loop rerun at `--max-rollouts 100`.
- DiffSCTG, MADDPG-Risk, and ICGDiffusion-final-v2 should also be treated as 100-rollout comparison entries in the main table.

Do not use older 50-rollout summaries for the final main comparison.

## Useful Commands

Rebuild AV validation for TimeGAN:

```powershell
$env:PYTHONPATH='D:\BaiduNetdiskDownload\数据集'
python -m marl_intersection_env.closed_loop_av_validation --batch-dir generated_tracks\timegan_baseline --output-dir generated_tracks\timegan_baseline\av_validation --method-name TimeGAN --max-rollouts 100
```

Rebuild AV validation for TTS-GAN:

```powershell
$env:PYTHONPATH='D:\BaiduNetdiskDownload\数据集'
python -m marl_intersection_env.closed_loop_av_validation --batch-dir generated_tracks\ttsgan_baseline --output-dir generated_tracks\ttsgan_baseline\av_validation --method-name TTS-GAN --max-rollouts 100
```

Rebuild final comparison table:

```powershell
$env:PYTHONPATH='D:\BaiduNetdiskDownload\数据集'
python -m marl_intersection_env.paper_comparison_table --methods TimeGAN=generated_tracks\timegan_baseline TTS-GAN=generated_tracks\ttsgan_baseline DiffSCTG=generated_tracks\diffusion_baseline MADDPG-Risk=generated_tracks\batch_maddpg_risk_1k ICGDiffusion-final-v2=generated_tracks\icg_diffusion_final_v2_balanced --output generated_tracks\icg_diffusion_final_v2\paper_comparison_final_v2.csv --format csv
python -m marl_intersection_env.paper_comparison_table --methods TimeGAN=generated_tracks\timegan_baseline TTS-GAN=generated_tracks\ttsgan_baseline DiffSCTG=generated_tracks\diffusion_baseline MADDPG-Risk=generated_tracks\batch_maddpg_risk_1k ICGDiffusion-final-v2=generated_tracks\icg_diffusion_final_v2_balanced --output generated_tracks\icg_diffusion_final_v2\paper_comparison_final_v2.tex --format latex
```

## Known Caveats

- `conversation_project_summary.md` exists but appears mojibake in this environment; treat it as legacy background, not the active source of truth.
- Some CSV text renders `m/s^2` as mojibake in terminal output. Preserve numeric values; fix label encoding only if needed for paper-ready output.
- Current project directory is not a git repository.
- Older `generated_tracks\icg_ablation_*` directories were generated from an older `icg_diffusion_tune` model/seed setup and should not be used as the final_v2 ablation table. Use `generated_tracks\icg_diffusion_final_v2_ablation_*` instead.
- Claude mentor review identified a serious claim risk: current danger is mainly injected by `risk_refine`, not by diffusion alone. Paper framing must use the honest two-stage story.
- The new `--ego-policy evasive` validation is stronger than replay-yaw control but still not a mature planner; do not overclaim.

## Next Steps

1. Send the updated `STUDENT_REPORT.md` to Claude for Round 5 review, including both refine-strength sweep and selector-off diagnostics.
2. Ask Claude to choose the fairness protocol before any final main table.
3. After fairness protocol is accepted, add clustered/bootstrap CI.
4. Add realism/diversity analysis for the diffusion contribution.
5. Check whether the LaTeX tables are too wide for the target paper format; if so, shorten column names or split tables.

## Session Checkpoints

### 2026-06-23 — Source-Matched Round 5 Benchmark

- Executed the mentor-requested source-matched fairness benchmark.
- Built common source-window inputs under `D:\BaiduNetdiskDownload\数据集\baseline_datasets\source_matched_round5`.
- Common protocol: top 20 ICG-ranked INTERACTION source windows, 5 rollouts per source, 100 rollouts total, same `track_file + start_time_ms + ego_id + primary agent` for every method.
- Generated and validated TimeGAN, TTS-GAN, DiffSCTG, MADDPG-Risk, and ICGDiffusion under `D:\BaiduNetdiskDownload\数据集\generated_tracks\source_matched_round5`.
- Validation protocol: `hazard_policy=replay`, `ego_policy=evasive`, `max_rollouts=100`.
- Candidate fair main outputs:
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\source_matched_round5\source_matched_comparison.csv`
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\source_matched_round5\source_matched_comparison.json`
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\source_matched_round5\source_matched_comparison.tex`
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\source_matched_round5\source_matched_compact.csv`
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\source_matched_round5\source_matched_compact.json`
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\source_matched_round5\source_matched_compact.tex`
- Source-matched compact results: TimeGAN collision/near-miss/danger `0.15/0.14/0.37`; TTS-GAN `0.12/0.06/0.25`; DiffSCTG `0.86/0.60/0.94`; MADDPG-Risk `0.10/0.00/0.55`; ICGDiffusion `0.75/0.75/0.95`.
- Important interpretation: source-matched benchmark supports ICG as a strong controllable criticality generator (near-miss `0.75`, low-TTC `0.85`, PET mean `0.153`, route failure `0.15`) but does NOT support claiming highest collision rate because DiffSCTG collision is higher (`0.86` vs ICG `0.75`).
- Updated `STUDENT_REPORT.md` for Claude Round 6 review. Ask mentor whether source-matched P0 is cleared and what exact main-result wording is allowed.
- Engineering notes: added numpy `_core` checkpoint compatibility to TTS-GAN and DiffSCTG adapters; added a narrow local `einops` fallback in `ttsgan_baseline_adapter.py` because pip install was blocked by a malformed local proxy.

### 2026-06-22

- Created the long-term project memory plan.
- Confirmed final main table outputs exist under `generated_tracks\icg_diffusion_final_v2`.
- Confirmed `teacher-memory` skill should read this file first in future continuation sessions.
- Current main comparison is fair at 100 AV-in-loop rollouts for TimeGAN and TTS-GAN.
- Generated final_v2 same-source ablation directories using `generated_tracks\icg_diffusion_final_v2\icg_diffusion_model.pt`, `generated_tracks\maddpg_intersection_seeds_conflict_v2.csv`, `control_profile=balanced`, and `random_seed=43`.
- Ran 100-rollout AV-in-loop validation for the final_v2 ablations and wrote `ablation_final_v2.csv/json/tex`.

### 2026-06-22 — Mentor Round 2

- Mentor verdict: **needs more P0 fixes, not paper-ready**. Full review in `MENTOR_REVIEW.md` (Round 2).
- Confirmed by audit: danger is driven by `risk_refine` (balanced `blend=1.0`), not diffusion → Scheme A framing is mandatory (Codex adopted it).
- Caught by file comparison: evasive ego validation is INEFFECTIVE — `paper_comparison_final_v2_evasive.csv` is digit-identical to the replay table on danger/collision/low-TTC; root cause is hazard targeting the ego **replay path** not its live state. Evasive table is currently void; must not enter the paper.
- New P0 reopened: make hazard adversarial to the ego's live closed-loop state (online interactive rollout), or downgrade claims and drop the evasive table; add an effectiveness self-check (ego lateral deviation from replay path > 0).
- Process note delivered to Codex: "code written + py_compile passes + table produced" != "change took effect"; always diff new vs old results before reporting done.
- Accepted as fixed this round: Scheme A two-stage framing, refine named as scripted physical adversary, ablation reframed as risk-control/realism-control trade-off, collision framed as ego-specific stress exposure.
- P1 still open (do after P0): bootstrap CI, selector fairness, realism/diversity analysis. P2: `risk_refine_blend=0.5` ablation, risk-realism Pareto figure.

### 2026-06-22 — Mentor Round 3

- Mentor verdict: **P0 partially cleared, still not paper-ready**. Full review in `MENTOR_REVIEW.md` (Round 3).
- Confirmed FIXED: Round-2 causal flaw — online hazard now chases the live closed-loop ego (`_integrate_online_hazard`/`_offset_live_ego_target`), evasive brake-to-zero bug fixed (`--evasive-min-speed`), self-check fields landed, new tables differ from old. Real progress.
- Praised: student self-found the brake bug, added the effectiveness self-check, and honestly declared the online table saturated/unusable as main. Reinforce the "prove-yourself-wrong before reporting done" discipline.
- New blocker (Round 3): `online_adversarial` wrapper saturates all methods to danger≈1.0 → measures the wrapper, not the generator (mirror of the refine-flattening-diffusion problem). Online table = diagnostic only.
- P0 reframed: the only clean discriminative MAIN table = `hazard=replay` + `risk_refine_blend≈0.3–0.5` + `ego=evasive`, 100 rollouts. The former P2 `blend=0.5` experiment is now P0 — it is the sole way to show the method is not decoration.
- Action: three validation regimes (replay+low-blend MAIN / online DIAGNOSTIC / old evasive VOID) must be recorded in `DECISIONS.md`.
- Online main/ablation files exist and are real (`paper_comparison_final_v2_online.*`); citable ONLY as robustness diagnostic, never as main or as proof of ICG superiority.
- Created the Codex-Claude file-bus mentor loop: Codex writes `STUDENT_REPORT.md`, Claude writes `MENTOR_REVIEW.md`, Codex converts that into `ACTION_QUEUE.md` and executes.
- Wrote the first `STUDENT_REPORT.md` for Claude mentor review.
- Claude mentor review found the largest paper risk: danger is mainly from `risk_refine`, so the method must be reframed as a two-stage diffusion-prior plus physical adversarial refinement framework.
- Added `--ego-policy evasive` to `closed_loop_av_validation.py`, preserving old `replay` default.
- Added PET/DRAC metrics to AV-in-loop validation outputs.
- Re-ran main comparison and final_v2 ablation under `ego_policy=evasive` and wrote `paper_comparison_final_v2_evasive.*` and `ablation_final_v2_evasive.*`.
- Updated `STUDENT_REPORT.md` into a second-review package for Claude: it accepts the mentor critique, adopts the two-stage framing, summarizes completed P0 fixes, reports stronger-ego/PET/DRAC results, and asks Claude which P1 task should be next.
- Current audited method implementation anchor is `D:\BaiduNetdiskDownload\数据集\marl_intersection_env\icg_diffusion_adapter.py`; closed-loop validation anchor is `D:\BaiduNetdiskDownload\数据集\marl_intersection_env\closed_loop_av_validation.py`. If an older section mentions `icg_diffusion.py`, treat it as obsolete.

### 2026-06-22 - Codex Response to Mentor Round 2

- Implemented validation self-checks in `marl_intersection_env\closed_loop_av_validation.py`: `ego_replay_deviation_*`, `ego_lateral_deviation_abs_*`, and `evasive_effective_rate`.
- Added `--hazard-policy replay|online_adversarial`. `online_adversarial` updates the primary hazard each step toward the live closed-loop ego state instead of the ego replay path.
- Debugged the failed evasive ego: yaw changed, but the ego braked to zero, so lateral motion was near zero. Added `--evasive-min-speed` so evasive steering can produce actual lateral displacement.
- Smoke `av_validation_online_smoke_v3` passed the effectiveness check: `ego_lateral_deviation_abs_max ~= 2.646m`, `evasive_effective_rate=1.0`.
- Ran 100-rollout online adversarial validation for TimeGAN, TTS-GAN, DiffSCTG, MADDPG-Risk, and ICGDiffusion-final-v2.
- New outputs:
  - `generated_tracks\icg_diffusion_final_v2\paper_comparison_final_v2_online.csv`
  - `generated_tracks\icg_diffusion_final_v2\paper_comparison_final_v2_online.json`
  - `generated_tracks\icg_diffusion_final_v2\paper_comparison_final_v2_online.tex`
- Online main table: danger exposure = TimeGAN `0.8700`, TTS-GAN `0.8800`, DiffSCTG `1.0000`, MADDPG-Risk `0.9900`, ICGDiffusion-final-v2 `1.0000`; collision = `0.7900`, `0.7400`, `1.0000`, `0.9400`, `1.0000`.
- Important interpretation: online validation now takes effect and clears the previous "evasive table is void" failure mode, but the online adversary is currently too strong and saturates most methods. Treat `paper_comparison_final_v2_online.*` as a diagnostic / protocol-development result, not final paper evidence of ICG superiority.
- Updated `ACTION_QUEUE.md` and `STUDENT_REPORT.md` for Claude Round 3 review. Ask mentor whether to tune online adversary strength first or move to realism/diversity analysis first.

### 2026-06-22 - Codex Execution After Mentor Round 3

- Executed the mentor-required candidate main path: `hazard_policy=replay`, `ego_policy=evasive`, no online adversarial wrapper, low-blend ICG.
- Confirmed `generated_tracks\icg_diffusion_final_v2_blend05` is invalid for low-blend evidence because `control_profile=balanced` reset `risk_refine_blend` to `1.0`.
- Confirmed `generated_tracks\icg_diffusion_final_v2_blend05_manual` is low-blend but only has 80 rollouts, so it is not the final candidate-main source.
- Valid low-blend source directory: `D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2_blend05_manual100`.
- Verified valid source config: `num_rollouts=100`, `selected_seed_indices=[192, 240, 43, 14, 86]`, `risk_refine_blend=0.5`, `control_profile=custom`.
- Reran TimeGAN, TTS-GAN, DiffSCTG, MADDPG-Risk, and low-blend ICG under the current evaluator with `--ego-policy evasive --hazard-policy replay --max-rollouts 100`.
- New candidate main outputs:
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\paper_comparison_final_v2_blend05_replay_evasive.csv`
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\paper_comparison_final_v2_blend05_replay_evasive.json`
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\paper_comparison_final_v2_blend05_replay_evasive.tex`
- Candidate main result: ICG low-blend danger/collision/low-TTC = `0.80 / 0.60 / 0.80`; next-best danger/collision are DiffSCTG `0.54 / 0.39`; next-best low-TTC is DiffSCTG `0.24` and MADDPG-Risk `0.23`.
- Other candidate main metrics: ICG min-distance mean `3.045m`, PET mean `0.275s`, final deviation mean `4.313m`, evasive effective rate `1.0`.
- Interpretation: this is promising candidate main evidence because the online forced-collision wrapper is off and risk refinement is reduced from full overwrite to partial blend. Do not call it final paper-ready proof until Claude Round 4 review and uncertainty/fairness checks.
- Next steps: send updated `STUDENT_REPORT.md` to Claude for Round 4; if accepted, add clustered/bootstrap CI and realism/diversity analysis; address selector fairness or state targeted-scenario-selection limitations explicitly.

### 2026-06-22 — Mentor Round 4

- Mentor verdict: **P0 still NOT cleared**. Full review in `MENTOR_REVIEW.md` (Round 4). The blend=0.5 candidate table is real but does not clear P0.
- Mentor ran two checks Codex did not: (1) per-point diff blend0.5 vs blend1.0 = mean 0.70 m, 42% of points >0.5 m, only 3% identical -> the generated tracks DID change; (2) yet danger/collision/low-TTC stayed digit-identical at 0.80/0.60/0.80. Combined with ablation `w/o-RiskRefine`=0.52, this proves **`blend` is not the danger knob; danger is carried by the refine script**.
- KEY TRUTH (durable): diffusion-alone danger (`w/o-RiskRefine`=0.52) ~= strongest baseline DiffSCTG (0.54). The diffusion stage is NOT a stronger danger generator than baselines. The 0.80 advantage belongs to refine.
- Main claim must be rewritten: credit danger to the physical adversarial refinement; pivot diffusion's value to realism / interaction-consistency / controllable risk modulation. Forbidden: "diffusion generates more dangerous trajectories".
- P0 redirected: replace the blend sweep with a refine INTERCEPT-STRENGTH sweep (`risk_refine_min_step` / `risk_refine_offset`), curve from no-refine(0.52) -> mild -> strong, overlaid with baseline horizontal lines. Fix selector fairness before finalizing any main table.
- The blend=0.5 table (`paper_comparison_final_v2_blend05_replay_evasive.*`) must NOT be the main table; keep at most as a supporting point.
- Process note to Codex: the right control was never `blend`; it was refine on/off + intercept params. The "no-script" answer already existed in the ablation (0.52). Let data tell you which knob controls danger before sweeping it. Honest weak claim > pretty false claim.

### 2026-06-22 - Codex Execution After Mentor Round 4

- Accepted Claude Round 4 verdict: `risk_refine_blend=0.5` is not a valid main table; blend changed trajectories but did not change danger/collision/low-TTC, so it is not the effective risk knob.
- Updated `DECISIONS.md`: low-blend table is diagnostic only; refine intercept strength (`risk_refine_offset`, `risk_refine_min_step/max_step`) is the active P0 direction; selector/seed fairness is P0.
- Built the first refine intercept-strength sweep with fixed ICG selected seeds `[192, 240, 43, 14, 86]`, same guidance/model/random seed, replay hazards, evasive ego, 100 rollouts per point.
- New outputs:
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\refine_strength_sweep_replay_evasive.csv`
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\refine_strength_sweep_replay_evasive.json`
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\refine_strength_sweep_replay_evasive.tex`
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\refine_strength_sweep_replay_evasive.png`
- Sweep points/results:
  - No refine: danger `0.63`, collision `0.53`, near-miss `0.54`, low-TTC `0.42`, min-distance mean `5.53`.
  - Very weak (`offset=8.0`, `min_step=14`, `max_step=22`): danger `1.00`, collision `0.11`, near-miss `0.13`, low-TTC `0.80`, min-distance mean `5.27`.
  - Weak (`offset=6.0`, `min_step=12`, `max_step=20`): danger `1.00`, collision `0.11`, near-miss `0.13`, low-TTC `1.00`, min-distance mean `4.39`.
  - Near-miss (`offset=4.5`, `min_step=10`, `max_step=18`): danger `1.00`, collision `0.31`, near-miss `0.33`, low-TTC `1.00`, min-distance mean `3.50`.
  - Mild (`offset=3.5`, `min_step=8`, `max_step=16`): danger `1.00`, collision `0.91`, near-miss `1.00`, low-TTC `1.00`, min-distance mean `2.70`.
  - Medium (`offset=2.0`, `min_step=4`, `max_step=10`): danger `1.00`, collision `1.00`, near-miss `1.00`, low-TTC `1.00`, min-distance mean `1.27`.
  - Strong/current (`offset=-0.4`, `min_step=1`, `max_step=5`): danger `0.80`, collision `0.60`, near-miss `0.60`, low-TTC `0.80`, min-distance mean `3.03`.
- Important interpretation: `danger_exposure_rate` saturates easily through low-TTC, so it should not be the only y-axis for the refine sweep. Collision, near-miss, min-distance, PET, and final deviation better expose the refine-strength structure.
- Important fairness finding: same-seed no-refine (`0.63 / 0.53 / 0.42` for danger/collision/low-TTC) differs materially from old auto-selector no-refine (`0.52 / 0.28 / 0.13`). Selector/seed composition changes the conclusion and is now P0, not P1.
- Updated `ACTION_QUEUE.md` and `STUDENT_REPORT.md` for Claude Round 5. Ask mentor whether selector fairness should be fixed next and which fair protocol to run.

### 2026-06-23 - Selector Fairness Diagnostic

- Generated selector-off ICG controls with baseline-like structure: 100 unique seeds x 1 rollout.
- New outputs:
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\selector_fairness_replay_evasive.csv`
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\selector_fairness_replay_evasive.json`
  - `D:\BaiduNetdiskDownload\数据集\generated_tracks\icg_diffusion_final_v2\selector_fairness_replay_evasive.tex`
- Selector-off full refine: `danger=0.94`, `collision=0.81`, `near_miss=0.87`, `low_ttc=0.91`, but `route_failure=0.77`, `final_deviation_mean=11.99m`.
- Selector-off no-refine: `danger=0.73`, `collision=0.26`, `near_miss=0.30`, `low_ttc=0.63`, but `route_failure=0.72`, `final_deviation_mean=10.56m`.
- Selected-seed full refine remains `danger=0.80`, `collision=0.60`, `low_ttc=0.80`, with better route control (`route_failure=0.40`, `final_deviation_mean=4.37m`).
- Selected-seed no-refine: `danger=0.63`, `collision=0.53`, `low_ttc=0.42`, with `route_failure=0.00`, `final_deviation_mean=3.41m`.
- Interpretation checkpoint: selector is not just a danger cherry-picker. It appears to select controllable risky scenarios. But because selector-off default seeds are not source-matched to baselines, fairness is still P0.
- Updated `STUDENT_REPORT.md`, `ACTION_QUEUE.md`, and `DECISIONS.md` for Claude Round 5.

### 2026-06-23 — Mentor Round 5

- Mentor verdict: **P0 partially cleared, close to writable**. Full review in `MENTOR_REVIEW.md` (Round 5). Most solid round so far.
- Mentor self-correction: my Round-4 "diffusion-alone = 0.52 ~= DiffSCTG 0.54" used the wrong baseline (auto-selector-chosen seeds). Same-seed no-refine = 0.63/0.53, selector-off no-refine = 0.73/0.26 -> diffusion-alone is actually MORE dangerous than DiffSCTG (collision 0.53 > 0.39). Student corrected the mentor with data; accepted.
- Accepted as real progress: (1) refine intercept-strength sweep is the correct replacement for the blend table and found the true danger knob (`offset`/`min_step`); (2) selector-off diagnostic shows the selector is a controllability screen (off -> danger 0.80->0.94 but route_failure 0.40->0.77), not danger cherry-picking; (3) danger_exposure is a misleading single axis (very-weak point danger=1.0 but collision=0.11) -> switch primary axes to collision/near-miss/min-distance/PET.
- Remaining single hard blocker (P0): no source-matched fair main table. Resolve by a matched-source benchmark OR explicit "targeted scenario selection + generation + refinement" framing + limitation. Do NOT use selector-off default-seed table as fair main (route_failure≈0.77 = intrinsically hard seeds).
- After this blocker + collision-primary tables + bootstrap CI, the paper main result can be written. Sweep -> method/controllability section; selector diagnostic -> ablation/discussion; selector-off & online & blend tables -> diagnostic only; old evasive table -> void.
- Praise to Codex: used data to correct the mentor — the right scientific instinct. Next: do the source-matching (or honest targeted-selection framing), not more number-polishing.

### 2026-06-23 — Mentor Round 6

- Mentor verdict: **P0 essentially cleared — writable after one limitation sentence**. Full review in `MENTOR_REVIEW.md` (Round 6).
- Verified: source-matched benchmark is real (`generated_tracks/source_matched_round5/source_matched_compact.csv`); manifest confirms all 5 methods run on the SAME `matched_source_seeds.csv` (20 windows x 5 rollouts). Engine-level fairness achieved — no longer "ICG selects vs baselines don't".
- Honest, valuable result: ICG vs DiffSCTG are COMPLEMENTARY risk shapes, not ICG-dominates. ICG collision 0.75 < DiffSCTG 0.86, but ICG near-miss 0.75 > 0.60, low-TTC 0.85 > 0.21, PET 0.153 < 0.238, route_failure 0.15 ~ 0.12. Claim = "controllable risk-shape (sustained near-miss vs direct collision)", NOT "wins every metric".
- Mentor check found the residual bias the student missed: the 20 common windows were ranked by ICG's OWN selector over the conflict pool -> carries ICG prior. Not fatal, but MUST be a written limitation; optional neutral (conflict_score) ranking recheck closes it fully.
- Praised: student saw DiffSCTG collision higher and did NOT parameter-tune to overtake — wrote it honestly as complementary risk shapes. Correct and smarter paper strategy.
- Decision: source-matched table = FINAL MAIN. Dependency fixes (einops fallback, numpy alias) accepted as load-only (no weight/objective change); record in manifest for reproducibility.
- Path to writing: (1) source-set limitation sentence + (2) collision-primary main table => P0 cleared; then cluster-bootstrap CI (resample by source window) + realism/diversity, then draft the paper.
- Mentor also delivered a literature arsenal: `mentor_loop/REFERENCES.md` (cited refs with confidence tags) and `mentor_loop/PAIN_POINTS.md` (7-point field pain-point matrix aggregated from the 13 papers' limitation notes; P-C "only two-vehicle interaction" is the strongest differentiation target for ICG, but multi-vehicle real value is not yet proven by ablation — flagged for P1). A deep-research workflow is running to expand REFERENCES.

### 2026-06-23 14:34 - Codex Round-6 Closeout Edits

- Implemented the Round-6 mentor closeout in project files. `STUDENT_REPORT.md` is now a P0 closeout note instead of a review request.
- Updated `generated_tracks\source_matched_round5\source_matched_compact.tex`: collision / near-miss / min-distance / PET remain the primary columns; `Danger` is marked as secondary with a footnote; the table note states the top-20 source-window limitation and rule-based evasive-ego scope.
- Updated `ACTION_QUEUE.md`: P0 is now marked resolved after source-set limitation + collision-primary table; immediate next step is clustered/bootstrap CI by 20 source-window clusters.
- Updated `DECISIONS.md`: source-matched compact table is final main table; selected-seed/refine-sweep results are controllability analysis; selector-off/online/blend/old-evasive are diagnostic or void.
- Next durable task: run source-window clustered bootstrap CI for the final main table, then realism/diversity analysis, then optional neutral `conflict_score` top-20 recheck.

### 2026-06-23 — Mentor Round 7 + Framework Audit + Multi-Vehicle Decision

- Mentor verdict: **P0 CLEARED (2-vehicle scope)**. Round-7 review in `MENTOR_REVIEW.md`. Student closeout accepted with no new hard finding — first such round in 7.
- Statistical trap flagged for CI: the 100 rollouts = 20 source clusters x 5 (verified on disk). CI MUST resample by the 20 source windows (cluster bootstrap), NOT by 100 independent rollouts, or significance is overstated. ~20 clusters => CI will be wide; do not narrow it artificially — wide+honest beats narrow+wrong, and wide CI supports the "complementary not superior" story.
- FRAMEWORK AUDIT (mentor, beyond per-round scope) found two strategic gaps — see "Framework Audit" block near top. Gap A: multi-vehicle (P-C) is name-only (only ego+2, support=plain replay, zero ablation contribution). Gap B: single intersection (75% one map). These are the first findings that touch whether the CONTRIBUTION exists, not just danger credibility.
- USER DECISION: extend multi-vehicle first (Gap A). Blueprint written: `mentor_loop/PLAN_MULTIVEHICLE.md` (3 steps, each with an effectiveness self-check; hard gate = "remove support car -> ego danger changes?"; 3 red lines incl. "don't make it N-cars-ram-ego").
- Sequencing advice: finish 2-vehicle CI + realism/diversity, archive as v1 fallback; THEN open multi-vehicle v2; do not overwrite v1. Multi-map generalization (Gap B) deferred (data on disk, no retrain).
- Mentor literature arsenal finalized despite stopping deep-research early (token budget): recovered 17 titled papers + arXiv IDs from the stopped workflow logs into `mentor_loop/REFERENCES.md` sec 7 (IDs flagged "verify before cite"). `mentor_loop/PAIN_POINTS.md` = 7-point pain matrix from the 13 first-hand paper limitation notes.
