# ACTION_QUEUE

Updated: 2026-06-23
Source: `MENTOR_REVIEW.md` Round 5 + Codex source-matched execution
Status: active

## P0

- [x] Keep Scheme A framing.
  - Diffusion provides realistic interaction priors.
  - Physical adversarial refinement injects controllable risk.
  - Do not claim diffusion alone generates observed danger.

- [x] Fix Round-2 validation causality bug.
  - Added `--hazard-policy replay|online_adversarial`.
  - `online_adversarial` targets live closed-loop ego, not the replay path.
  - Added self-checks: `ego_lateral_deviation_abs_max`, `evasive_effective_rate`, replay deviation fields.
  - Fixed evasive brake-to-zero problem with `--evasive-min-speed`.

- [x] Classify validation regimes.
  - Replay + evasive is the discriminative validation regime.
  - `online_adversarial` is supplemental diagnostic only.
  - Old fixed-replay evasive tables are void.

- [x] Downgrade the blend=0.5 table.
  - `paper_comparison_final_v2_blend05_replay_evasive.*` is real but not a valid main table.
  - Round 4 showed `blend` changed trajectories but did not change danger/collision/low-TTC.
  - Do not claim `blend=0.5` proves diffusion danger superiority.

- [x] Build the first refine intercept-strength sweep.
  - Same ICG selected seeds for every sweep point: `[192, 240, 43, 14, 86]`.
  - Same guidance settings; changed only refine intercept parameters, except `none` disables refine.
  - Unified evaluator: `hazard_policy=replay`, `ego_policy=evasive`, 100 rollouts.
  - Outputs:
    - `generated_tracks\icg_diffusion_final_v2\refine_strength_sweep_replay_evasive.csv`
    - `generated_tracks\icg_diffusion_final_v2\refine_strength_sweep_replay_evasive.json`
    - `generated_tracks\icg_diffusion_final_v2\refine_strength_sweep_replay_evasive.tex`
    - `generated_tracks\icg_diffusion_final_v2\refine_strength_sweep_replay_evasive.png`

- [x] Build selector-off fairness diagnostic.
  - ICG selector-off controls use 100 unique seeds x 1 rollout.
  - Compared against selected ICG 5 seeds x 20 rollouts and the replay+evasive baseline rows.
  - Unified evaluator: `hazard_policy=replay`, `ego_policy=evasive`, 100 rollouts.
  - Outputs:
    - `generated_tracks\icg_diffusion_final_v2\selector_fairness_replay_evasive.csv`
    - `generated_tracks\icg_diffusion_final_v2\selector_fairness_replay_evasive.json`
    - `generated_tracks\icg_diffusion_final_v2\selector_fairness_replay_evasive.tex`

## Current Sweep Findings

- Same-seed no-refine is `danger=0.63`, `collision=0.53`, `low_ttc=0.42`, not the old auto-selector no-refine `0.52 / 0.28 / 0.13`.
- This proves selector/seed composition is not a secondary detail; it changes the conclusion and remains P0.
- Refine intercept parameters strongly affect collision/near-miss/min-distance:
  - none: collision `0.53`, near-miss `0.54`, min-distance mean `5.53`
  - very weak: collision `0.11`, near-miss `0.13`, min-distance mean `5.27`
  - weak: collision `0.11`, near-miss `0.13`, min-distance mean `4.39`
  - near-miss: collision `0.31`, near-miss `0.33`, min-distance mean `3.50`
  - mild: collision `0.91`, near-miss `1.00`, min-distance mean `2.70`
  - medium: collision `1.00`, near-miss `1.00`, min-distance mean `1.27`
  - strong/current: collision `0.60`, near-miss `0.60`, min-distance mean `3.03`
- `danger_exposure_rate` is too easily saturated by low-TTC in these refine settings, so it should not be the only y-axis for the sweep.
- Collision / near-miss / min-distance / PET are more informative for explaining refine strength.

## Current Selector-Fairness Findings

- Selector-off ICG full refine, 100x1: `danger=0.94`, `collision=0.81`, `near_miss=0.87`, `low_ttc=0.91`.
- But selector-off full refine has poor controllability: `route_failure_rate=0.77`, `final_deviation_mean=11.99m`, `success_rate=0.02`.
- Selector-off ICG no-refine, 100x1: `danger=0.73`, `collision=0.26`, `near_miss=0.30`, `low_ttc=0.63`.
- Selector-off no-refine is also route-inconsistent: `route_failure_rate=0.72`, `final_deviation_mean=10.56m`.
- Selected-seed ICG full refine, 5x20: `danger=0.80`, `collision=0.60`, `low_ttc=0.80`, `route_failure_rate=0.40`, `final_deviation_mean=4.37m`.
- Selected-seed ICG no-refine, 5x20: `danger=0.63`, `collision=0.53`, `low_ttc=0.42`, `route_failure_rate=0.00`, `final_deviation_mean=3.41m`.
- Interpretation: the selector is not simply cherry-picking danger. Turning it off can increase danger, but it damages route controllability. The selector is better viewed as a risk-controllability screen.
- Caveat: this is still not a clean fairness solution because ICG default seed indices are not proven to match the same source scenes / difficulty distribution as the baselines.

## Source-Matched Round 5 Execution

- [x] Built a source-matched benchmark input set.
  - Common source windows: top 20 source windows from the ICG selector ranking.
  - Expansion: 5 rollouts per source window, total 100 rollouts.
  - Inputs:
    - `baseline_datasets\source_matched_round5\manifest.json`
    - `baseline_datasets\source_matched_round5\matched_source_seeds.csv`
    - `baseline_datasets\source_matched_round5\matched_windows_14.npz`
    - `baseline_datasets\source_matched_round5\matched_windows_disp40.npz`

- [x] Generated all five methods on the same source windows.
  - `generated_tracks\source_matched_round5\timegan`
  - `generated_tracks\source_matched_round5\ttsgan`
  - `generated_tracks\source_matched_round5\diffusion`
  - `generated_tracks\source_matched_round5\maddpg`
  - `generated_tracks\source_matched_round5\icg`
  - ICG selector was off; the matched source set was fixed externally.

- [x] Validated all five methods with the same closed-loop evaluator.
  - Protocol: `hazard_policy=replay`, `ego_policy=evasive`, `max_rollouts=100`.
  - Outputs:
    - `generated_tracks\source_matched_round5\source_matched_comparison.csv`
    - `generated_tracks\source_matched_round5\source_matched_comparison.json`
    - `generated_tracks\source_matched_round5\source_matched_comparison.tex`
    - `generated_tracks\source_matched_round5\source_matched_compact.csv`
    - `generated_tracks\source_matched_round5\source_matched_compact.json`
    - `generated_tracks\source_matched_round5\source_matched_compact.tex`

## Source-Matched Findings

- TimeGAN: collision `0.15`, near-miss `0.14`, danger `0.37`, route failure `0.05`.
- TTS-GAN: collision `0.12`, near-miss `0.06`, danger `0.25`, route failure `0.11`.
- DiffSCTG: collision `0.86`, near-miss `0.60`, danger `0.94`, low-TTC `0.21`, PET mean `0.238`, route failure `0.12`.
- MADDPG-Risk: collision `0.10`, near-miss `0.00`, danger `0.55`, route failure `0.10`.
- ICGDiffusion: collision `0.75`, near-miss `0.75`, danger `0.95`, low-TTC `0.85`, PET mean `0.153`, route failure `0.15`.
- Honest interpretation: source-matched evaluation supports ICG as a strong controllable criticality generator, especially on near-miss / low-TTC / PET. It does **not** support claiming collision dominance over DiffSCTG.

## P0 Status After Source Matching

- [x] Source-matched benchmark has been built and run.
  - Engineering P0 is now executed.
  - Round-6 mentor verdict: accepted as the final main-table protocol after adding the source-set limitation.

- [x] Final source-matched claim wording.
  - Allowed direction: ICG has strongest near-miss / low-TTC / PET criticality and comparable route failure on matched windows.
  - Forbidden: ICG has the highest collision rate or strictly dominates all baselines.
  - Final wording recorded in `STUDENT_REPORT.md`.

- [x] Decide final main table.
  - Final main table: `generated_tracks\source_matched_round5\source_matched_compact.csv`.
  - LaTeX table: `generated_tracks\source_matched_round5\source_matched_compact.tex`.
  - Older selected-seed / refine-sweep tables move to controllability analysis.
  - Selector-off / online / blend / old-evasive tables are diagnostic or void, not main evidence.

- [x] Add source-set limitation.
  - Limitation recorded in `STUDENT_REPORT.md` and summarized in the source-matched LaTeX table note.
  - Scope: unsignalized-intersection conflict seed pool, top-20 conflict-controllability source windows, rule-based evasive ego.

- [x] Make the main table collision-primary.
  - Primary axes: collision / near-miss / min-distance / PET.
  - Danger exposure is kept as a footnoted secondary column.

## Prior P0 Items Now Resolved Or Reclassified

- [x] Selector fairness source-matching execution.
  - The matched benchmark fixes the prior "ICG seed_index != baseline seed_index" problem by constructing common source windows for every method.
  - Remaining bias is now a written limitation: the common source set was selected by ICG's conflict-controllability ranking.

- [x] Refine sweep cleanup.
  - Seven-point sweep is accepted as controllability analysis, not final main-table evidence.
  - Emphasize collision / near-miss / min-distance / PET instead of danger exposure.

- [x] Rewrite main claim.
  - Allowed: full framework provides controllable physical risk injection on top of a realistic interaction prior.
  - Forbidden: diffusion alone is more dangerous than baselines.
  - Round-6 refinement: ICGDiffusion and DiffSCTG are complementary risk-shape generators; do not claim strict dominance.

## P1

- [ ] Clustered/bootstrap confidence intervals.
  - Resample by source window: 20 source-window clusters, not 100 independent rollouts.
  - Apply to source-matched main table first.

- [ ] Realism/diversity analysis for the diffusion stage.
  - Speed/accel/jerk distribution distance.
  - Rollout diversity.
  - Route consistency.

- [ ] Optional neutral-ranking recheck.
  - Rebuild the common top-20 source-window set by neutral `conflict_score` rather than ICG selector rank.
  - If the ICG/DiffSCTG complementary-risk conclusion holds, this closes the remaining ICG-prior objection.

## Immediate Codex Plan

1. Run clustered/bootstrap CI for `generated_tracks\source_matched_round5\source_matched_compact.csv`, resampling the 20 source windows as clusters.
2. Add realism/diversity analysis for the diffusion stage.
3. Optionally rerun source matching with neutral `conflict_score` top-20 windows.
4. Start drafting the main result section using the Round-6 limitation and approved wording.
