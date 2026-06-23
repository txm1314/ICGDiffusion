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

import numpy as np
import torch

from .intersection_env import MultiAgentIntersectionEnv
from .maddpg import MADDPG, MADDPGConfig, set_global_seed
from .seed_extractor import DangerSeed, extract_danger_seeds, load_seeds_csv


def _obs_dict_to_array(obs_dict: Dict[int, np.ndarray], agent_ids: List[int]) -> np.ndarray:
    return np.stack([obs_dict[agent_id] for agent_id in agent_ids], axis=0).astype(np.float32)


def _reward_dict_to_array(reward_dict: Dict[int, float], agent_ids: List[int]) -> np.ndarray:
    return np.asarray([reward_dict[agent_id] for agent_id in agent_ids], dtype=np.float32)


def _extra_nearest_agents(track_file: str, ego_id: int, existing_agent_ids: List[int], start_time_ms: int, target_count: int):
    from python.utils import dataset_reader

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


def train(args) -> None:
    set_global_seed(args.seed)
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    seeds = load_seeds_csv(args.seed_file, max_seeds=args.seed_count) if args.seed_file else extract_danger_seeds(max_seeds=args.seed_count)
    if not seeds:
        raise RuntimeError("No danger seeds found. Provide --seed-file or check recorded_trackfiles/*Intersection*.")
    seeds = _filter_valid_seeds(seeds, args.agent_count, args.horizon_steps)
    if not seeds:
        raise RuntimeError(
            f"No valid seeds found with agent_count={args.agent_count}. "
            "Try --agent-count 1 or increase --seed-count."
        )
    print(f"using {len(seeds)} valid seeds with agent_count={args.agent_count}")

    probe_env = _make_env(seeds[0], args.agent_count, args.horizon_steps, reward_mode=args.reward_mode)
    probe_obs = probe_env.reset()
    agent_ids = probe_env.controlled_agent_ids
    obs_dim = next(iter(probe_obs.values())).shape[0]
    action_dim = 2

    config = MADDPGConfig(
        gamma=args.gamma,
        tau=args.tau,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        exploration_noise=args.exploration_noise,
    )
    maddpg = MADDPG(
        n_agents=args.agent_count,
        obs_dim=obs_dim,
        action_dim=action_dim,
        action_low=[-probe_env.max_acceleration, -probe_env.max_steer if probe_env.dynamics_model == "bicycle" else -probe_env.max_yaw_rate],
        action_high=[probe_env.max_acceleration, probe_env.max_steer if probe_env.dynamics_model == "bicycle" else probe_env.max_yaw_rate],
        config=config,
        device=device,
    )

    log_rows = []
    for episode in range(1, args.episodes + 1):
        seed = seeds[(episode - 1) % len(seeds)]
        env = _make_env(seed, args.agent_count, args.horizon_steps, reward_mode=args.reward_mode)
        agent_ids = env.controlled_agent_ids
        obs = _obs_dict_to_array(env.reset(), agent_ids)
        episode_reward = np.zeros(args.agent_count, dtype=np.float32)
        last_info = {}
        update_stats = {}

        for _ in range(args.horizon_steps):
            actions = maddpg.select_actions(obs, explore=True)
            next_obs_dict, rewards_dict, terminated, truncated, last_info = env.step(actions)
            next_obs = _obs_dict_to_array(next_obs_dict, agent_ids)
            rewards = _reward_dict_to_array(rewards_dict, agent_ids)
            done = terminated or truncated
            maddpg.replay_buffer.add(obs, actions, rewards, next_obs, done)
            update_stats = maddpg.update() or update_stats
            episode_reward += rewards
            obs = next_obs
            if done:
                break

        row = {
            "episode": episode,
            "reward_mean": float(episode_reward.mean()),
            "reward_sum": float(episode_reward.sum()),
            "min_distance": float(last_info.get("min_distance", math.nan)),
            "min_ttc": float(last_info.get("min_ttc", math.nan)),
            "collision": int(bool(last_info.get("collision", False))),
            "critic_loss": update_stats.get("critic_loss", math.nan),
            "actor_loss": update_stats.get("actor_loss", math.nan),
            "noise_std": update_stats.get("noise_std", maddpg.noise_std),
        }
        log_rows.append(row)

        if episode % args.log_interval == 0 or episode == 1:
            print(
                f"episode={episode:04d} reward_mean={row['reward_mean']:.3f} "
                f"min_distance={row['min_distance']:.3f} min_ttc={row['min_ttc']:.3f} "
                f"collision={row['collision']} actor_loss={row['actor_loss']:.3f} critic_loss={row['critic_loss']:.3f}"
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    maddpg.save(str(output_dir / "models"))
    with open(output_dir / "training_log.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"saved models and training log to {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a minimal MADDPG policy on INTERACTION intersection seeds.")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--horizon-steps", type=int, default=30)
    parser.add_argument("--seed-count", type=int, default=50)
    parser.add_argument("--seed-file", default=None)
    parser.add_argument("--agent-count", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--buffer-size", type=int, default=100000)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--tau", type=float, default=0.01)
    parser.add_argument("--actor-lr", type=float, default=1e-4)
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--exploration-noise", type=float, default=0.2)
    parser.add_argument("--reward-mode", choices=["balanced", "risk_seeking"], default="balanced",
                        help="Reward shaping mode. Use risk_seeking for high-risk MADDPG baseline.")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--output-dir", default="logs/maddpg_intersection")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
