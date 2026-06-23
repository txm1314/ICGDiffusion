# DECISIONS

## 2026-06-22

- Use `ICGDiffusion-final-v2-balanced` as the current main method for paper comparison.
- Use 100-rollout AV-in-loop validation for the main comparison table.
- Do not use older `generated_tracks\icg_ablation_*` directories for final_v2 ablation, because they come from an older model/seed setup.
- Use `generated_tracks\icg_diffusion_final_v2_ablation_*` directories for the current final_v2 ablation.
- Interpret ablation as a risk-control trade-off, not as a monotonic proof that every module increases danger.
- After Claude mentor review, adopt the honest two-stage framing by default: diffusion supplies realistic conflict-conditioned interaction priors, while `risk_refine` is an explicit physical adversarial refinement module that injects risk.
- Do not claim that diffusion alone is responsible for the observed closed-loop danger unless a lower-blend / no-hard-refine experiment supports that claim.
- Treat current collision-rate results as stress exposure for a weak replay-yaw ego controller, not as attack success against a mature autonomous-driving planner.
- After Claude Round 3, use three validation regimes:
  - Candidate MAIN regime: `hazard_policy=replay`, `ego_policy=evasive`, and low `risk_refine_blend` around `0.3-0.5`. This tests whether generated trajectories themselves, without online forced collision, induce danger.
  - Supplemental DIAGNOSTIC regime: `hazard_policy=online_adversarial`. This tests robustness / ego avoidance limits under an adaptive threat, but it must not be used as the main comparison or as proof of ICGDiffusion superiority because it can saturate all methods.
  - VOID regime: old fixed-replay `evasive` outputs (`paper_comparison_final_v2_evasive.*`, `ablation_final_v2_evasive.*`). These should not be cited because the evasive ego did not materially affect danger metrics.
- Treat `paper_comparison_final_v2_online.*` as a diagnostic/protocol-development output only. It is real and useful, but too saturated for a discriminative main table.
- Promote the lower-blend experiment (`risk_refine_blend=0.5`, possibly `0.3`) from P2 to P0. The paper main claim needs this table before writing.
- After Claude Round 4, downgrade the lower-blend experiment again: `risk_refine_blend=0.5` changed trajectories but left danger/collision/low-TTC unchanged, so blend is not the controlling risk knob under the current early-intercept setup.
- Do not use `paper_comparison_final_v2_blend05_replay_evasive.*` as the paper main table. It is a supporting diagnostic at most.
- The honest P0 direction is now a refine intercept-strength sweep over `risk_refine_offset` and `risk_refine_min_step/max_step`, with no-refine as the anchor and baselines as horizontal reference lines.
- For the refine sweep, do not rely on `danger_exposure_rate` alone because it can saturate via low-TTC. Report collision, near-miss, min-distance, PET, and route/final-deviation metrics alongside danger exposure.
- Treat selector/seed fairness as P0, not P1. Same-seed no-refine (`0.63/0.53/0.42` for danger/collision/low-TTC) differs materially from old auto-selector no-refine (`0.52/0.28/0.13`), so seed composition can change the scientific conclusion.

## 2026-06-23

- Selector-off ICG controls have been generated and evaluated under `hazard_policy=replay`, `ego_policy=evasive`, `max_rollouts=100`.
- New selector diagnostic outputs:
  - `generated_tracks\icg_diffusion_final_v2\selector_fairness_replay_evasive.csv`
  - `generated_tracks\icg_diffusion_final_v2\selector_fairness_replay_evasive.json`
  - `generated_tracks\icg_diffusion_final_v2\selector_fairness_replay_evasive.tex`
- Do not treat selector-off as a cleared fairness solution yet. It removes the 5 selected seeds x 20 rollouts structure, but the default 100 ICG seeds are not proven to match the same source-scene distribution as baseline rows.
- Selector-off full refine is highly dangerous (`danger=0.94`, `collision=0.81`, `low_ttc=0.91`) but route-inconsistent (`route_failure=0.77`, `final_deviation_mean=11.99m`).
- Selector-off no-refine remains high-danger (`danger=0.73`, `collision=0.26`, `low_ttc=0.63`) and also route-inconsistent (`route_failure=0.72`, `final_deviation_mean=10.56m`).
- Current selected-seed full refine is less dangerous than selector-off full refine but more controllable (`danger=0.80`, `collision=0.60`, `low_ttc=0.80`, `route_failure=0.40`, `final_deviation_mean=4.37m`).
- Working interpretation: the profile selector should not be described simply as danger cherry-picking. It appears to act as a risk-controllability screen. This claim still needs mentor approval and/or matched-scenario evidence.
- Next fairness decision must choose one of these paths before a final main table:
  - default-seed ICG vs default-seed baselines, accepting route-failure caveats;
  - matched source-scenario benchmark across all methods;
  - common risk/route selector applied to all methods;
  - explicit paper framing as targeted scenario selection + diffusion/refinement, with pure generator comparison separated.
- Round-5 source-matched benchmark has now been executed. Use the common source-window set under `baseline_datasets\source_matched_round5` and outputs under `generated_tracks\source_matched_round5`.
- The source-matched protocol uses the ICG selector ranking only to define a common top-20 source-window test set. All methods are evaluated on the same source windows with 5 rollouts per source, 100 rollouts total.
- Treat `generated_tracks\source_matched_round5\source_matched_compact.csv` as the candidate fair main table pending mentor approval.
- The source-matched result does not support collision dominance for ICG: DiffSCTG collision is `0.86`, ICG collision is `0.75`.
- The source-matched result does support ICG as a strong controllable criticality generator: ICG near-miss is `0.75`, low-TTC is `0.85`, PET mean is `0.153`, with route failure `0.15`.
- Final claim must be shaped around risk profile / near-miss / PET / controllable criticality, not "highest collision rate".
- After Round-6 mentor review, promote `generated_tracks\source_matched_round5\source_matched_compact.csv` from candidate to the FINAL main comparison table.
- Use collision / near-miss / min-distance / PET as the main table's primary axes. Keep `danger_exposure` only as a footnoted secondary metric because it can saturate through low-TTC.
- Required limitation: the common source windows are the top-20 conflict-controllability windows from an unsignalized-intersection conflict seed pool; therefore the result is a relative risk-shape comparison on an intersection-conflict subset, not a general traffic-distribution superiority claim.
- Treat the tested ego as a rule-based evasive controller, not a mature AV planner. Collision and danger rates are stress exposure against that controller.
- Main interpretation: ICGDiffusion and DiffSCTG are complementary. DiffSCTG produces more direct collisions (`0.86` vs `0.75`), while ICGDiffusion produces more sustained close-interaction stress (near-miss `0.75`, low-TTC `0.85`, PET `0.153s`).
- Move selected-seed and refine-sweep results to controllability analysis. Keep selector-off, online-adversarial, blend, and old fixed-replay evasive tables as diagnostic or void artifacts only.
- Next statistical step: clustered/bootstrap CI must resample by the 20 source windows, not by 100 rollouts.
- Optional final bias check: rebuild the common top-20 windows by neutral `conflict_score`; if the conclusion holds, the remaining ICG-prior objection is closed.
