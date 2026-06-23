import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List

for candidate in [Path(__file__).resolve().parents[1] / "INTERACTION" / "INTERACTION", Path.cwd()]:
    if (candidate / "python" / "utils" / "dataset_reader.py").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
        break

import matplotlib.pyplot as plt
import numpy as np
import torch

from python.utils import dataset_reader

from .intersection_env import MultiAgentIntersectionEnv
from .maddpg import MADDPG, MADDPGConfig
from .risk_metrics import (
    VehicleState,
    interaction_risk_stats,
    trajectory_motion_stats,
)
from .seed_extractor import DangerSeed, extract_danger_seeds, load_seeds_csv


def _obs_dict_to_array(obs_dict: Dict[int, np.ndarray], agent_ids: List[int]) -> np.ndarray:
    return np.stack([obs_dict[agent_id] for agent_id in agent_ids], axis=0).astype(np.float32)


def _extra_nearest_agents(track_file: str, ego_id: int, existing_agent_ids: List[int], start_time_ms: int, target_count: int):
    tracks = dataset_reader.read_tracks(track_file)
    ego_motion = tracks[ego_id].motion_states[start_time_ms]
    excluded = {ego_id, *existing_agent_ids}
    candidates = []
    for track_id, track in tracks.items():
        if track_id in excluded or start_time_ms not in track.motion_states:
            continue
        motion = track.motion_states[start_time_ms]
        distance = math.hypot(motion.x - ego_motion.x, motion.y - ego_motion.y)
        candidates.append((distance, track_id))
    candidates.sort()
    return [track_id for _, track_id in candidates[:max(0, target_count - len(existing_agent_ids))]]


def _make_env(seed: DangerSeed, agent_count: int, horizon_steps: int, reward_mode: str = "balanced") -> MultiAgentIntersectionEnv:
    agent_ids = list(seed.agent_ids)
    if len(agent_ids) < agent_count:
        agent_ids.extend(_extra_nearest_agents(seed.track_file, seed.ego_id, agent_ids, seed.start_time_ms, agent_count))
    if len(agent_ids) < agent_count:
        raise ValueError("not enough controllable agents")
    conflict_point = None
    if seed.conflict_x is not None and seed.conflict_y is not None:
        conflict_point = (float(seed.conflict_x), float(seed.conflict_y))
    return MultiAgentIntersectionEnv(
        track_file=seed.track_file,
        ego_id=seed.ego_id,
        agent_ids=agent_ids[:agent_count],
        start_time_ms=seed.start_time_ms,
        horizon_steps=horizon_steps,
        collision_is_terminal=False,
        conflict_point=conflict_point,
        target_arrival_gap=seed.arrival_time_gap,
        reward_mode=reward_mode,
    )


def _filter_valid_seeds(seeds: List[DangerSeed], agent_count: int, horizon_steps: int) -> List[DangerSeed]:
    valid = []
    for seed in seeds:
        try:
            env = _make_env(seed, agent_count, horizon_steps, reward_mode="balanced")
            obs = env.reset()
            if len(obs) == agent_count:
                valid.append(seed)
        except Exception:
            continue
    return valid


def _load_actors(maddpg: MADDPG, model_dir: str) -> None:
    model_path = Path(model_dir)
    for index, actor in enumerate(maddpg.actors):
        actor_path = model_path / f"actor_{index}.pt"
        if not actor_path.exists():
            raise FileNotFoundError(f"missing actor model: {actor_path}")
        actor.load_state_dict(torch.load(actor_path, map_location=maddpg.device))
        actor.eval()


def _recorded_xy(track, start_time_ms: int, horizon_steps: int, dt: float):
    xs, ys = [], []
    for step in range(horizon_steps + 1):
        timestamp_ms = start_time_ms + int(round(step * dt * 1000.0))
        if timestamp_ms in track.motion_states:
            motion = track.motion_states[timestamp_ms]
            xs.append(motion.x)
            ys.append(motion.y)
    return xs, ys


def _plot_rollout(env: MultiAgentIntersectionEnv, output_path: Path, title: str) -> None:
    plt.figure(figsize=(7, 7))
    ego_x, ego_y = _recorded_xy(env.tracks[env.ego_id], env.start_time_ms, env.horizon_steps, env.dt)
    plt.plot(ego_x, ego_y, "k-", linewidth=2.2, label=f"ego {env.ego_id}")
    colors = ["tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple"]
    for index, agent_id in enumerate(env.controlled_agent_ids):
        color = colors[index % len(colors)]
        original_x, original_y = _recorded_xy(env.tracks[agent_id], env.start_time_ms, env.horizon_steps, env.dt)
        generated = env.generated_history[agent_id]
        plt.plot(original_x, original_y, "--", color=color, alpha=0.45, label=f"orig {agent_id}")
        plt.plot([s.x for s in generated], [s.y for s in generated], "-", color=color, linewidth=2, label=f"gen {agent_id}")
    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.title(title)
    plt.legend(fontsize=8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def _write_summary(metrics_rows: List[dict], output_path: Path) -> None:
    if not metrics_rows:
        return
    collisions = np.asarray([row["collision"] for row in metrics_rows], dtype=float)
    offroads = np.asarray([row["offroad"] for row in metrics_rows], dtype=float)
    min_distances = np.asarray([row["min_distance"] for row in metrics_rows], dtype=float)
    finite_ttc = np.asarray([row["min_ttc"] for row in metrics_rows if math.isfinite(row["min_ttc"])], dtype=float)
    rewards = np.asarray([row["total_reward"] for row in metrics_rows], dtype=float)
    max_replay_deviations = np.asarray([row["max_replay_deviation"] for row in metrics_rows], dtype=float)
    mean_replay_deviations = np.asarray([row["mean_replay_deviation"] for row in metrics_rows], dtype=float)
    max_action_deltas = np.asarray([row["max_action_delta"] for row in metrics_rows], dtype=float)
    mean_action_deltas = np.asarray([row["mean_action_delta"] for row in metrics_rows], dtype=float)
    # Paper-level motion stats (aggregate across agents)
    speed_means = np.asarray([row.get("speed_mean", math.nan) for row in metrics_rows], dtype=float)
    accel_means = np.asarray([row.get("accel_mean", math.nan) for row in metrics_rows], dtype=float)
    jerk_means = np.asarray([row.get("jerk_mean", math.nan) for row in metrics_rows], dtype=float)
    yaw_rate_means = np.asarray([row.get("yaw_rate_mean", math.nan) for row in metrics_rows], dtype=float)
    min_gttc_vals = np.asarray([row.get("min_gttc", math.inf) for row in metrics_rows], dtype=float)
    min_pet_vals = np.asarray([row.get("min_pet", math.nan) for row in metrics_rows], dtype=float)
    max_delta_v_vals = np.asarray([row.get("max_delta_v", 0.0) for row in metrics_rows], dtype=float)
    summary = {
        "num_rollouts": len(metrics_rows),
        "collision_rate": float(collisions.mean()),
        "offroad_rate": float(offroads.mean()),
        "min_distance_mean": float(min_distances.mean()),
        "min_distance_min": float(min_distances.min()),
        "min_ttc_mean_finite": float(finite_ttc.mean()) if len(finite_ttc) else math.inf,
        "min_ttc_min_finite": float(finite_ttc.min()) if len(finite_ttc) else math.inf,
        "total_reward_mean": float(rewards.mean()),
        "total_reward_max": float(rewards.max()),
        "max_replay_deviation_mean": float(max_replay_deviations.mean()),
        "max_replay_deviation_max": float(max_replay_deviations.max()),
        "mean_replay_deviation_mean": float(mean_replay_deviations.mean()),
        "max_action_delta_mean": float(max_action_deltas.mean()),
        "max_action_delta_max": float(max_action_deltas.max()),
        "mean_action_delta_mean": float(mean_action_deltas.mean()),
        # Paper-level motion realism
        "speed_mean_mean": float(np.nanmean(speed_means)) if np.any(np.isfinite(speed_means)) else math.nan,
        "accel_mean_mean": float(np.nanmean(accel_means)) if np.any(np.isfinite(accel_means)) else math.nan,
        "jerk_mean_mean": float(np.nanmean(jerk_means)) if np.any(np.isfinite(jerk_means)) else math.nan,
        "yaw_rate_mean_mean": float(np.nanmean(yaw_rate_means)) if np.any(np.isfinite(yaw_rate_means)) else math.nan,
        # Paper-level interaction risk
        "min_gttc_mean": float(np.nanmean(min_gttc_vals[np.isfinite(min_gttc_vals)])) if np.any(np.isfinite(min_gttc_vals)) else math.inf,
        "min_gttc_min": float(min_gttc_vals[np.isfinite(min_gttc_vals)].min()) if np.any(np.isfinite(min_gttc_vals)) else math.inf,
        "min_pet_mean": float(np.nanmean(min_pet_vals)) if np.any(np.isfinite(min_pet_vals)) else math.nan,
        "max_delta_v_mean": float(np.nanmean(max_delta_v_vals)) if np.any(np.isfinite(max_delta_v_vals)) else math.nan,
        "max_delta_v_max": float(np.nanmax(max_delta_v_vals)) if np.any(np.isfinite(max_delta_v_vals)) else math.nan,
    }
    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        for key, value in summary.items():
            writer.writerow([key, value])


def batch_generate(args) -> None:
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = load_seeds_csv(args.seed_file, max_seeds=args.seed_pool_size) if args.seed_file else extract_danger_seeds(max_seeds=args.seed_pool_size)
    seeds = _filter_valid_seeds(seeds, args.agent_count, args.horizon_steps)
    seeds = seeds[:args.num_seeds]
    if not seeds:
        raise RuntimeError("No valid seeds found. Try increasing --seed-pool-size or lowering --agent-count.")

    probe_env = _make_env(seeds[0], args.agent_count, args.horizon_steps, reward_mode=args.reward_mode)
    obs_dim = next(iter(probe_env.reset().values())).shape[0]
    angular_limit = probe_env.max_steer if probe_env.dynamics_model == "bicycle" else probe_env.max_yaw_rate
    maddpg = MADDPG(
        n_agents=args.agent_count,
        obs_dim=obs_dim,
        action_dim=2,
        action_low=[-probe_env.max_acceleration, -angular_limit],
        action_high=[probe_env.max_acceleration, angular_limit],
        config=MADDPGConfig(hidden_dim=args.hidden_dim, batch_size=1),
        device=device,
    )
    _load_actors(maddpg, args.model_dir)

    all_tracks_path = output_dir / "all_generated_tracks.csv"
    metrics_path = output_dir / "metrics.csv"
    summary_path = output_dir / "summary.csv"
    metrics_rows = []

    with open(all_tracks_path, "w", newline="", encoding="utf-8") as track_file:
        track_writer = csv.writer(track_file)
        track_writer.writerow([
            "scenario", "seed_index", "rollout_index", "ego_id", "source_track_file",
            "track_id", "frame_id", "timestamp_ms", "agent_type", "x", "y", "vx", "vy", "psi_rad", "length", "width",
        ])

        rollout_id = 0
        for seed_index, seed in enumerate(seeds):
            for rollout_index in range(args.rollouts_per_seed):
                env = _make_env(seed, args.agent_count, args.horizon_steps, reward_mode=args.reward_mode)
                agent_ids = env.controlled_agent_ids
                obs = _obs_dict_to_array(env.reset(), agent_ids)
                min_distance = math.inf
                min_ttc = math.inf
                collision = False
                offroad = False
                pedestrian_min_distance = math.inf
                total_reward = 0.0
                max_replay_deviation = 0.0
                mean_replay_deviation_sum = 0.0
                max_action_delta = 0.0
                mean_action_delta_sum = 0.0
                step_count = 0

                for _ in range(args.horizon_steps):
                    actions = maddpg.select_actions(obs, explore=args.explore)
                    if args.explore and args.extra_noise > 0.0:
                        actions[:, 0] += np.random.randn(args.agent_count) * args.extra_noise * env.max_acceleration
                        actions[:, 1] += np.random.randn(args.agent_count) * args.extra_noise * angular_limit
                    next_obs_dict, rewards_dict, terminated, truncated, info = env.step(actions)
                    total_reward += float(sum(rewards_dict.values()))
                    min_distance = min(min_distance, float(info["min_distance"]))
                    if math.isfinite(float(info["min_ttc"])):
                        min_ttc = min(min_ttc, float(info["min_ttc"]))
                    collision = collision or bool(info["collision"])
                    offroad = offroad or bool(info.get("offroad", False))
                    ped_dist = float(info.get("pedestrian_min_distance", math.inf))
                    if math.isfinite(ped_dist):
                        pedestrian_min_distance = min(pedestrian_min_distance, ped_dist)
                    max_replay_deviation = max(max_replay_deviation, float(info.get("max_replay_deviation", 0.0)))
                    mean_replay_deviation_sum += float(info.get("mean_replay_deviation", 0.0))
                    max_action_delta = max(max_action_delta, float(info.get("max_action_delta", 0.0)))
                    mean_action_delta_sum += float(info.get("mean_action_delta", 0.0))
                    step_count += 1
                    obs = _obs_dict_to_array(next_obs_dict, agent_ids)
                    if terminated or truncated:
                        break

                for agent_id in agent_ids:
                    for state in env.generated_history[agent_id]:
                        track_writer.writerow([
                            seed.scenario,
                            seed_index,
                            rollout_index,
                            seed.ego_id,
                            seed.track_file,
                            state.track_id,
                            max(0, state.timestamp_ms // 100),
                            state.timestamp_ms,
                            state.agent_type,
                            f"{state.x:.3f}",
                            f"{state.y:.3f}",
                            f"{state.vx:.3f}",
                            f"{state.vy:.3f}",
                            f"{state.psi_rad:.6f}",
                            f"{state.length:.3f}",
                            f"{state.width:.3f}",
                        ])

                # Paper-level motion and risk stats for this rollout
                speed_mean = math.nan
                accel_mean = math.nan
                jerk_mean = math.nan
                yaw_rate_mean = math.nan
                min_gttc = math.inf
                min_pet = math.nan
                max_delta_v = 0.0
                for agent_id in agent_ids:
                    gen_traj = env.generated_history[agent_id]
                    if len(gen_traj) >= 2:
                        motion = trajectory_motion_stats(gen_traj)
                        if math.isfinite(motion.speed_mean):
                            speed_mean = motion.speed_mean if math.isnan(speed_mean) else (speed_mean + motion.speed_mean) / 2
                            accel_mean = motion.accel_mean if math.isnan(accel_mean) else (accel_mean + motion.accel_mean) / 2
                            jerk_mean = motion.jerk_mean if math.isnan(jerk_mean) else (jerk_mean + motion.jerk_mean) / 2
                            yaw_rate_mean = motion.yaw_rate_mean if math.isnan(yaw_rate_mean) else (yaw_rate_mean + motion.yaw_rate_mean) / 2
                    if agent_id != env.ego_id and env.ego_id in env.tracks:
                        ego_traj = env.generated_history.get(env.ego_id, [])
                        if ego_traj:
                            risk = interaction_risk_stats(ego_traj, gen_traj, seed.conflict_point and (
                                (float(seed.conflict_x), float(seed.conflict_y))
                                if seed.conflict_x is not None and seed.conflict_y is not None else None
                            ))
                            if math.isfinite(risk.min_gttc):
                                min_gttc = min(min_gttc, risk.min_gttc)
                            if math.isfinite(risk.min_pet):
                                min_pet = risk.min_pet if math.isnan(min_pet) else min(min_pet, risk.min_pet)
                            if math.isfinite(risk.max_delta_v):
                                max_delta_v = max(max_delta_v, risk.max_delta_v)

                row = {
                    "rollout_id": rollout_id,
                    "scenario": seed.scenario,
                    "seed_index": seed_index,
                    "rollout_index": rollout_index,
                    "track_file": seed.track_file,
                    "ego_id": seed.ego_id,
                    "agent_ids": " ".join(str(agent_id) for agent_id in agent_ids),
                    "start_time_ms": seed.start_time_ms,
                    "min_distance": min_distance,
                    "min_ttc": min_ttc,
                    "collision": int(collision),
                    "offroad": int(offroad),
                    "pedestrian_min_distance": pedestrian_min_distance,
                    "max_replay_deviation": max_replay_deviation,
                    "mean_replay_deviation": mean_replay_deviation_sum / max(1, step_count),
                    "max_action_delta": max_action_delta,
                    "mean_action_delta": mean_action_delta_sum / max(1, step_count),
                    "total_reward": total_reward,
                    # Paper-level motion realism
                    "speed_mean": speed_mean,
                    "accel_mean": accel_mean,
                    "jerk_mean": jerk_mean,
                    "yaw_rate_mean": yaw_rate_mean,
                    # Paper-level interaction risk
                    "min_gttc": min_gttc,
                    "min_pet": min_pet,
                    "max_delta_v": max_delta_v,
                }
                metrics_rows.append(row)
                if args.save_plots and rollout_id < args.max_plots:
                    title = f"rollout={rollout_id} min_dist={min_distance:.2f} TTC={min_ttc:.2f} col={int(collision)}"
                    _plot_rollout(env, output_dir / "plots" / f"rollout_{rollout_id:04d}.png", title)
                rollout_id += 1

    with open(metrics_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metrics_rows)
    _write_summary(metrics_rows, summary_path)

    print(f"generated {len(metrics_rows)} rollouts from {len(seeds)} seeds")
    print(f"tracks={all_tracks_path.resolve()}")
    print(f"metrics={metrics_path.resolve()}")
    print(f"summary={summary_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-generate trajectories and metrics with a trained MADDPG policy.")
    parser.add_argument("--model-dir", default="logs/maddpg_bicycle/models")
    parser.add_argument("--seed-file", default=None)
    parser.add_argument("--output-dir", default="generated_tracks/batch_maddpg")
    parser.add_argument("--num-seeds", type=int, default=20)
    parser.add_argument("--seed-pool-size", type=int, default=200)
    parser.add_argument("--rollouts-per-seed", type=int, default=1)
    parser.add_argument("--agent-count", type=int, default=2)
    parser.add_argument("--horizon-steps", type=int, default=30)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--explore", action="store_true")
    parser.add_argument("--extra-noise", type=float, default=0.0)
    parser.add_argument("--reward-mode", choices=["balanced", "risk_seeking"], default="balanced",
                        help="Reward mode used to instantiate the environment for rollout accounting.")
    parser.add_argument("--save-plots", action="store_true")
    parser.add_argument("--max-plots", type=int, default=20)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    batch_generate(args)


if __name__ == "__main__":
    main()
