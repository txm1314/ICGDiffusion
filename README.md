# ICGDiffusion

**Intersection Conflict-Graph Guided Diffusion for Safety-Critical Trajectory Generation at Unsignalized Intersections**

ICGDiffusion generates safety-critical, route-consistent multi-vehicle trajectories
for autonomous-driving (AV) safety testing at unsignalized intersections. It anchors
generation on real [INTERACTION](https://interaction-dataset.com/) trajectory windows,
conditions a diffusion denoiser on an **intersection conflict graph** (conflict point,
arrival gap, conflict score, ego/agent slots, pairwise structure), and applies a
**physical adversarial refinement** stage to inject controllable risk. Generated
non-ego agents are replayed as hazards while a rule-based evasive ego is evaluated in
closed loop.

> **Two-stage design (important framing):**
> 1. **Conflict-graph guided diffusion** — supplies realistic interaction priors.
> 2. **Physical adversarial refinement** — a kinematically-feasible, controllable risk
>    injector (scripted physical adversary). The danger knob is the refinement's
>    intercept geometry/timing, not the noise blend.
>
> The method is positioned as **controllable risk-shape generation**, not as
> "diffusion alone produces more collisions than baselines". See `docs/` for the full
> development rationale.

## Repository layout

```
ICGDiffusion/
├── marl_intersection_env/      # core code (env, ICG diffusion, baselines adapters, eval, tables)
├── INTERACTION/INTERACTION/    # dataset reader + maps (trackfiles downloaded separately)
│   ├── python/                 # official INTERACTION reader (code dependency)
│   ├── maps/                   # lanelet maps
│   └── recorded_trackfiles/    # <-- you place the real trajectories here (not in git)
├── data/seeds/                 # conflict seed CSVs
├── baseline_datasets/          # preprocessed trajectory windows (.npz)
├── results/                    # curated final artifacts (model weights + main/ablation tables)
│   ├── icg_diffusion_final_v2/         # ICG model weights (.pt) + ablation
│   ├── source_matched_round5/          # FINAL source-matched main comparison table
│   ├── icg_diffusion_final_v2_balanced/
│   └── {timegan,ttsgan,diffusion,batch_maddpg_risk_1k}_baseline/
├── baselines/                  # TimeGAN / TTS-GAN reference source
└── docs/                       # development + mentor-review records (see docs/README.md)
```

## Installation

```bash
pip install -r requirements.txt   # torch, numpy, matplotlib
```

CUDA optional (pass `--cuda` to training/generation commands when available).

## Dataset setup (required to train / generate)

This repo ships the INTERACTION **reader and maps** but **not the trajectory files**
(licensing + size). To run training or generation:

1. Request and download the **INTERACTION dataset** from <https://interaction-dataset.com/>.
2. Place the recorded track files under:
   ```
   INTERACTION/INTERACTION/recorded_trackfiles/<scenario>/vehicle_tracks_XXX.csv
   ```
   The project uses the `DR_USA_Intersection_*` scenarios (primarily `DR_USA_Intersection_GL`).

The curated `results/` (including the trained ICG model
`results/icg_diffusion_final_v2/icg_diffusion_model.pt` and the final comparison
tables) are included, so the **main results can be inspected without the dataset**.

## Quick look at the final result

```bash
cat results/source_matched_round5/source_matched_compact.csv
```

Final source-matched closed-loop comparison (all methods on the same 20 intersection-
conflict source windows × 5 rollouts). Primary axes are collision / near-miss /
min-distance / PET; ICG and DiffSCTG are **complementary risk shapes** (DiffSCTG more
direct collisions, ICG more sustained near-miss / low-TTC / low-PET). See the table
note for scope/limitations.

## Reproducing (requires the dataset)

Run module-style from the repo root (`PYTHONPATH=.`).

Train ICGDiffusion:
```bash
python -m marl_intersection_env.icg_diffusion_adapter train \
  --seed-file data/seeds/maddpg_intersection_seeds_conflict_v2.csv \
  --output-dir results/icg_diffusion_rerun --agent-slots 2 --cuda
```

Generate hazards (balanced profile):
```bash
python -m marl_intersection_env.icg_diffusion_adapter generate \
  --seed-file data/seeds/maddpg_intersection_seeds_conflict_v2.csv \
  --load-model results/icg_diffusion_final_v2/icg_diffusion_model.pt \
  --output-dir results/icg_rerun --control-profile balanced --cuda
```

Closed-loop AV validation (evasive ego, replay hazards):
```bash
python -m marl_intersection_env.closed_loop_av_validation \
  --batch-dir results/icg_diffusion_final_v2_balanced \
  --output-dir results/icg_diffusion_final_v2_balanced/av_validation \
  --method-name ICGDiffusion --max-rollouts 100 \
  --ego-policy evasive --hazard-policy replay
```

Build the comparison table:
```bash
python -m marl_intersection_env.paper_comparison_table --help
python -m marl_intersection_env.source_matched_benchmark --help
```

## Scope & limitations (honest framing)

- Comparisons are on an **unsignalized-intersection conflict-scenario subset**, not a
  general traffic distribution.
- The evaluated ego is a **rule-based evasive controller**, not a mature planner;
  collision/danger rates are stress exposure for that controller.
- The current public results use **2 non-ego vehicles**; a multi-vehicle extension is
  planned (`docs/mentor_loop/PLAN_MULTIVEHICLE.md`).

## Acknowledgements

- [INTERACTION dataset](https://interaction-dataset.com/) for the real trajectories.
- Baseline references under `baselines/` (TimeGAN, TTS-GAN) retain their original licenses.

## License

MIT for original code in this repo (see `LICENSE`). Dataset and baseline code retain
their own licenses.
