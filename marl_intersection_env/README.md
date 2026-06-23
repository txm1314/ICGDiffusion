# MARL Intersection Environment Prototype

This folder is a lightweight prototype for high-risk intersection trajectory generation on the INTERACTION dataset.

## What it does

- Extracts high-risk seed moments from `recorded_trackfiles/*Intersection*`.
- Replays one ego vehicle and uncontrolled background traffic from the original track file.
- Loads matching `pedestrian_tracks_*.csv` as background vulnerable road users when available.
- Loads matching `maps/*.osm_xy` or `maps/*.osm` to add a coarse map-bounds/off-road penalty.
- Lets selected vehicles act as MARL-controlled adversarial agents.
- Uses continuous actions `[acceleration, steering_angle]` with a kinematic bicycle model by default.
- Returns per-agent observations, per-agent rewards, termination flags, and risk info.
- Exports generated controlled-agent trajectories back to INTERACTION-style CSV.

## Quick seed extraction

```bash
python -m marl_intersection_env.seed_extractor --max-seeds 20 --output danger_seeds.csv
```

## Quick environment usage

```python
import numpy as np

from marl_intersection_env import MultiAgentIntersectionEnv

env = MultiAgentIntersectionEnv(
    track_file="recorded_trackfiles/DR_USA_Intersection_GL/vehicle_tracks_000.csv",
    ego_id=7,
    agent_ids=[10, 13],
    start_time_ms=8200,
)

obs = env.reset()
for _ in range(30):
    actions = np.zeros((len(env.controlled_agent_ids), 2), dtype=float)
    obs, rewards, terminated, truncated, info = env.step(actions)
    if terminated or truncated:
        break

env.export_generated_csv("generated_tracks/example_agents.csv")
```

## Run a visual demo

```bash
python -m marl_intersection_env.demo_policy
```

Outputs:

- `generated_tracks/demo_agents.csv`
- `generated_tracks/demo_plot.png`

## Train a minimal MADDPG policy

```bash
python -m marl_intersection_env.train_maddpg --episodes 200 --seed-count 50 --agent-count 2
```

For a quick smoke test:

```bash
python -m marl_intersection_env.train_maddpg --episodes 3 --horizon-steps 5 --seed-count 2 --batch-size 4 --output-dir runs/smoke_maddpg
```

Outputs:

- `runs/maddpg_intersection/training_log.csv`
- `runs/maddpg_intersection/models/actor_*.pt`
- `runs/maddpg_intersection/models/critic_*.pt`

## Visualize a trained MADDPG policy

```bash
python -m marl_intersection_env.evaluate_maddpg --model-dir runs/maddpg_intersection/models
```

If you used the smoke-test model:

```bash
python -m marl_intersection_env.evaluate_maddpg --model-dir runs/smoke_maddpg/models --plot-output generated_tracks/smoke_maddpg_eval.png
```

Outputs:

- `generated_tracks/maddpg_eval_agents.csv`
- `generated_tracks/maddpg_eval_plot.png`

## Batch generation and metrics

Generate many rollouts and aggregate risk metrics:

```bash
python -m marl_intersection_env.batch_generate_maddpg \
  --model-dir runs/maddpg_bicycle/models \
  --num-seeds 100 \
  --rollouts-per-seed 3 \
  --output-dir generated_tracks/batch_maddpg \
  --save-plots \
  --max-plots 30
```

Outputs:

- `generated_tracks/batch_maddpg/all_generated_tracks.csv`
- `generated_tracks/batch_maddpg/metrics.csv`
- `generated_tracks/batch_maddpg/summary.csv`
- `generated_tracks/batch_maddpg/plots/*.png` when `--save-plots` is set

## Project diffusion model: ICGDiffusion

`icg_diffusion_adapter.py` is the project-specific diffusion model, distinct from
the DiffSCTG baseline adapter. It uses INTERACTION danger seeds directly and
conditions generation on intersection conflict information: conflict point,
arrival gap, conflict score, primary vehicle role, and optional supporting
vehicle slots.

Train a small project model:

```bash
python -m marl_intersection_env.icg_diffusion_adapter train \
  --seed-file maddpg_intersection_seeds.csv \
  --output-dir generated_tracks/icg_diffusion \
  --agent-slots 2 \
  --max-seeds 100 \
  --epochs 300
```

Generate counterfactual multi-vehicle hazard trajectories:

```bash
python -m marl_intersection_env.icg_diffusion_adapter generate \
  --seed-file maddpg_intersection_seeds.csv \
  --load-model generated_tracks/icg_diffusion/icg_diffusion_model.pt \
  --output-dir generated_tracks/icg_diffusion \
  --num-seeds 100 \
  --rollouts-per-seed 1
```

Run the existing AV-in-the-loop validation:

```bash
python -m marl_intersection_env.closed_loop_av_validation \
  --batch-dir generated_tracks/icg_diffusion \
  --output-dir generated_tracks/icg_diffusion/av_validation \
  --method-name ICGDiffusion \
  --max-rollouts 100
```

By default ICGDiffusion exports generated non-ego vehicles only. Ego is kept as
the replay/control reference for counterfactual safety testing. Add
`--include-ego` during generation only when a downstream comparison requires
ego rows in `all_generated_tracks.csv`.

## Paper-style visualization

Create a presentation-ready figure with map background, original/generated trajectories, vehicle boxes, and risk metrics:

```bash
python -m marl_intersection_env.paper_visualize \
  --generated-csv generated_tracks/maddpg_intersection_1k_eval.csv \
  --track-file recorded_trackfiles/DR_USA_Intersection_EP0/vehicle_tracks_000.csv \
  --ego-id 2 \
  --output generated_tracks/paper_style_intersection.png
```

Show the full intersection map instead of cropping around the trajectories:

```bash
python -m marl_intersection_env.paper_visualize \
  --generated-csv generated_tracks/maddpg_intersection_1k_eval.csv \
  --track-file recorded_trackfiles/DR_USA_Intersection_EP0/vehicle_tracks_000.csv \
  --ego-id 2 \
  --output generated_tracks/paper_style_intersection_full_map.png \
  --full-map
```

## Observation layout

Each controlled agent receives a 13-dimensional vector:

```text
[x, y, speed, yaw,
 ego_dx, ego_dy, ego_dvx, ego_dvy, ego_distance, ego_ttc,
 nearest_agent_dx, nearest_agent_dy, nearest_agent_distance]
```

## Reward sketch

The current reward is intentionally simple and should be treated as a baseline:

```text
distance reward + TTC reward + multi-agent proximity reward + collision bonus
- acceleration/yaw smoothness penalty - speed violation penalty
- coarse off-road penalty - pedestrian proximity penalty
```

For research use, extend it with lane-level drivable-area checks, intersection conflict-point timing, PET, and imitation/realism constraints.

## Vehicle dynamics

The default controlled-agent dynamics use a kinematic bicycle model:

```text
v_next = v + acceleration * dt
yaw_rate = v_next / wheelbase * tan(steering_angle)
yaw_next = yaw + yaw_rate * dt
x_next = x + v_next * cos(yaw_next) * dt
y_next = y + v_next * sin(yaw_next) * dt
```

Default limits:

```text
acceleration ∈ [-6, 6] m/s²
steering_angle ∈ [-35°, 35°]
wheelbase = 2.8 m
```

For the older direct yaw-rate model, create the environment with `dynamics_model="yaw_rate"`.
