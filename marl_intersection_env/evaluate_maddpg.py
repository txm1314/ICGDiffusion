import argparse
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
from .seed_extractor import DangerSeed, extract_danger_seeds, load_seeds_csv


def _obs_dict_to_array(obs_dict: Dict[int, np.ndarray], agent_ids: List[int]) -> np.ndarray:
    return np.stack([obs_dict[agent_id] for agent_id in agent_ids], axis=0).astype(np.float32)


def _recorded_xy(track, start_time_ms: int, horizon_steps: int, dt: float):
    xs, ys = [], []
    for step in range(horizon_steps + 1):
        timestamp_ms = start_time_ms + int(round(step * dt * 1000.0))
        if timestamp_ms in track.motion_states:
            motion = track.motion_states[timestamp_ms]
            xs.append(motion.x)
            ys.append(motion.y)
    return xs, ys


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
        raise ValueError(
            f"seed has only {len(agent_ids)} controllable agents, "
            f"but agent_count={agent_count}: {seed.track_file} @ {seed.start_time_ms}"
        )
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
    valid_seeds = []
    for seed in seeds:
        try:
            env = _make_env(seed, agent_count, horizon_steps, reward_mode="balanced")
            obs = env.reset()
            if len(env.controlled_agent_ids) == agent_count and len(obs) == agent_count:
                valid_seeds.append(seed)
        except Exception:
            continue
    return valid_seeds


def _plot_result(env: MultiAgentIntersectionEnv, output_path: str, title: str) -> None:
    plt.figure(figsize=(8, 8))
    ego_x, ego_y = _recorded_xy(env.tracks[env.ego_id], env.start_time_ms, env.horizon_steps, env.dt)
    plt.plot(ego_x, ego_y, "k-", linewidth=2.5, label=f"ego replay {env.ego_id}")
    if ego_x:
        plt.scatter(ego_x[0], ego_y[0], c="k", marker="o", s=40)
        plt.scatter(ego_x[-1], ego_y[-1], c="k", marker="x", s=50)

    colors = ["tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple"]
    for index, agent_id in enumerate(env.controlled_agent_ids):
        color = colors[index % len(colors)]
        original_x, original_y = _recorded_xy(env.tracks[agent_id], env.start_time_ms, env.horizon_steps, env.dt)
        generated = env.generated_history[agent_id]
        generated_x = [state.x for state in generated]
        generated_y = [state.y for state in generated]
        plt.plot(original_x, original_y, linestyle="--", color=color, alpha=0.5, label=f"original {agent_id}")
        plt.plot(generated_x, generated_y, linestyle="-", color=color, linewidth=2, label=f"MADDPG {agent_id}")
        plt.scatter(generated_x[0], generated_y[0], color=color, marker="o", s=35)
        plt.scatter(generated_x[-1], generated_y[-1], color=color, marker="x", s=50)

    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.xlabel("x / m")
    plt.ylabel("y / m")
    plt.title(title)
    plt.legend()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def _load_actors(maddpg: MADDPG, model_dir: str) -> None:
    model_path = Path(model_dir)
    for index, actor in enumerate(maddpg.actors):
        actor_path = model_path / f"actor_{index}.pt"
        if not actor_path.exists():
            raise FileNotFoundError(f"missing actor model: {actor_path}")
        actor.load_state_dict(torch.load(actor_path, map_location=maddpg.device))
        actor.eval()


def evaluate(args) -> None:
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    seeds = load_seeds_csv(args.seed_file, max_seeds=max(args.seed_index + 1, 20)) if args.seed_file else extract_danger_seeds(max_seeds=max(args.seed_index + 1, 20))
    if not seeds:
        raise RuntimeError("No danger seeds found. Provide --seed-file or check recorded_trackfiles/*Intersection*.")
    seeds = _filter_valid_seeds(seeds, args.agent_count, args.horizon_steps)
    if not seeds:
        raise RuntimeError(
            f"No valid seeds found with agent_count={args.agent_count}. "
            "Try --agent-count 1 or increase available seed data."
        )
    seed = seeds[min(args.seed_index, len(seeds) - 1)]
    env = _make_env(seed, args.agent_count, args.horizon_steps, reward_mode=args.reward_mode)
    agent_ids = env.controlled_agent_ids
    obs_dict = env.reset()
    obs = _obs_dict_to_array(obs_dict, agent_ids)
    obs_dim = obs.shape[-1]

    maddpg = MADDPG(
        n_agents=args.agent_count,
        obs_dim=obs_dim,
        action_dim=2,
        action_low=[-env.max_acceleration, -env.max_steer if env.dynamics_model == "bicycle" else -env.max_yaw_rate],
        action_high=[env.max_acceleration, env.max_steer if env.dynamics_model == "bicycle" else env.max_yaw_rate],
        config=MADDPGConfig(hidden_dim=args.hidden_dim, batch_size=1),
        device=device,
    )
    _load_actors(maddpg, args.model_dir)

    total_rewards = np.zeros(args.agent_count, dtype=np.float32)
    min_distance = math.inf
    min_ttc = math.inf
    collision = False
    max_replay_deviation = 0.0
    mean_replay_deviation_sum = 0.0
    max_action_delta = 0.0
    mean_action_delta_sum = 0.0
    step_count = 0
    for _ in range(args.horizon_steps):
        actions = maddpg.select_actions(obs, explore=False)
        next_obs_dict, rewards_dict, terminated, truncated, info = env.step(actions)
        total_rewards += np.asarray([rewards_dict[agent_id] for agent_id in agent_ids], dtype=np.float32)
        min_distance = min(min_distance, float(info["min_distance"]))
        if not math.isinf(float(info["min_ttc"])):
            min_ttc = min(min_ttc, float(info["min_ttc"]))
        collision = collision or bool(info["collision"])
        max_replay_deviation = max(max_replay_deviation, float(info.get("max_replay_deviation", 0.0)))
        mean_replay_deviation_sum += float(info.get("mean_replay_deviation", 0.0))
        max_action_delta = max(max_action_delta, float(info.get("max_action_delta", 0.0)))
        mean_action_delta_sum += float(info.get("mean_action_delta", 0.0))
        step_count += 1
        obs = _obs_dict_to_array(next_obs_dict, agent_ids)
        if terminated or truncated:
            break

    env.export_generated_csv(args.csv_output)
    mean_replay_deviation = mean_replay_deviation_sum / max(1, step_count)
    mean_action_delta = mean_action_delta_sum / max(1, step_count)
    title = f"MADDPG eval | min_dist={min_distance:.2f}m min_ttc={min_ttc:.2f}s collision={int(collision)}"
    _plot_result(env, args.plot_output, title)

    print("evaluation finished")
    print(f"track_file={seed.track_file}")
    print(f"ego_id={seed.ego_id}, agent_ids={agent_ids}, start_time_ms={seed.start_time_ms}")
    print(f"total_rewards={total_rewards.tolist()}")
    print(f"min_distance={min_distance:.3f}, min_ttc={min_ttc:.3f}, collision={collision}")
    print(f"max_replay_deviation={max_replay_deviation:.3f}, mean_replay_deviation={mean_replay_deviation:.3f}")
    print(f"max_action_delta={max_action_delta:.3f}, mean_action_delta={mean_action_delta:.3f}")
    print(f"csv_output={Path(args.csv_output).resolve()}")
    print(f"plot_output={Path(args.plot_output).resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and visualize a trained MADDPG policy.")
    parser.add_argument("--model-dir", default="logs/maddpg_intersection/models")
    parser.add_argument("--seed-file", default=None)
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--agent-count", type=int, default=2)
    parser.add_argument("--horizon-steps", type=int, default=30)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--reward-mode", choices=["balanced", "risk_seeking"], default="balanced")
    parser.add_argument("--csv-output", default="generated_tracks/maddpg_eval_agents.csv")
    parser.add_argument("--plot-output", default="generated_tracks/maddpg_eval_plot.png")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
