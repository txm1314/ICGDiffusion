import argparse
import math
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

from python.utils import dataset_reader

from .intersection_env import MultiAgentIntersectionEnv
from .risk_metrics import wrap_angle
from .seed_extractor import extract_danger_seeds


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
    candidates = []
    excluded = {ego_id, *existing_agent_ids}
    for track_id, track in tracks.items():
        if track_id in excluded or start_time_ms not in track.motion_states:
            continue
        motion = track.motion_states[start_time_ms]
        distance = math.hypot(motion.x - ego_motion.x, motion.y - ego_motion.y)
        candidates.append((distance, track_id))
    candidates.sort()
    return [track_id for _, track_id in candidates[:max(0, target_count - len(existing_agent_ids))]]


def _chase_ego_actions(env: MultiAgentIntersectionEnv) -> np.ndarray:
    ego = env._recorded_state(env.ego_id, env.current_time_ms)
    actions = []
    for agent_id in env.controlled_agent_ids:
        agent = env.agent_states[agent_id]
        desired_yaw = math.atan2(ego.y - agent.y, ego.x - agent.x)
        yaw_error = wrap_angle(desired_yaw - agent.psi_rad)
        if env.dynamics_model == "bicycle":
            angular_action = np.clip(yaw_error * 0.7, -env.max_steer, env.max_steer)
        else:
            angular_action = np.clip(yaw_error * 1.5, -env.max_yaw_rate, env.max_yaw_rate)
        distance = math.hypot(ego.x - agent.x, ego.y - agent.y)
        acceleration = 2.5 if distance > 6.0 else -3.0
        actions.append([acceleration, angular_action])
    return np.asarray(actions, dtype=float)


def _plot_result(env: MultiAgentIntersectionEnv, output_path: str) -> None:
    tracks = env.tracks
    plt.figure(figsize=(8, 8))

    ego_x, ego_y = _recorded_xy(tracks[env.ego_id], env.start_time_ms, env.horizon_steps, env.dt)
    plt.plot(ego_x, ego_y, "k-", linewidth=2.5, label=f"ego replay {env.ego_id}")
    plt.scatter(ego_x[:1], ego_y[:1], c="k", marker="o")

    colors = ["tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple"]
    for index, agent_id in enumerate(env.controlled_agent_ids):
        color = colors[index % len(colors)]
        original_x, original_y = _recorded_xy(tracks[agent_id], env.start_time_ms, env.horizon_steps, env.dt)
        generated = env.generated_history[agent_id]
        generated_x = [state.x for state in generated]
        generated_y = [state.y for state in generated]
        plt.plot(original_x, original_y, linestyle="--", color=color, alpha=0.55, label=f"original {agent_id}")
        plt.plot(generated_x, generated_y, linestyle="-", color=color, linewidth=2, label=f"generated {agent_id}")
        plt.scatter(generated_x[:1], generated_y[:1], color=color, marker="o")
        plt.scatter(generated_x[-1:], generated_y[-1:], color=color, marker="x")

    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.xlabel("x / m")
    plt.ylabel("y / m")
    plt.title("MARL intersection prototype demo")
    plt.legend()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a high-risk intersection generation demo.")
    parser.add_argument("--track-file", default=None)
    parser.add_argument("--ego-id", type=int, default=None)
    parser.add_argument("--agent-ids", type=int, nargs="*", default=None)
    parser.add_argument("--start-time-ms", type=int, default=None)
    parser.add_argument("--agent-count", type=int, default=2)
    parser.add_argument("--horizon-steps", type=int, default=30)
    parser.add_argument("--csv-output", default="generated_tracks/demo_agents.csv")
    parser.add_argument("--plot-output", default="generated_tracks/demo_plot.png")
    args = parser.parse_args()

    if args.track_file is None or args.ego_id is None or args.start_time_ms is None:
        seeds = extract_danger_seeds(max_seeds=1)
        if not seeds:
            raise RuntimeError("No danger seeds found. Check recorded_trackfiles/*Intersection* data.")
        seed = seeds[0]
        track_file = seed.track_file
        ego_id = seed.ego_id
        agent_ids = list(seed.agent_ids)
        start_time_ms = seed.start_time_ms
    else:
        track_file = args.track_file
        ego_id = args.ego_id
        agent_ids = list(args.agent_ids or [])
        start_time_ms = args.start_time_ms

    if len(agent_ids) < args.agent_count:
        agent_ids.extend(_extra_nearest_agents(track_file, ego_id, agent_ids, start_time_ms, args.agent_count))

    env = MultiAgentIntersectionEnv(
        track_file=track_file,
        ego_id=ego_id,
        agent_ids=agent_ids[:args.agent_count],
        start_time_ms=start_time_ms,
        horizon_steps=args.horizon_steps,
        collision_is_terminal=False,
    )
    env.reset()
    last_info: Dict[str, float] = {}
    for _ in range(args.horizon_steps):
        _, _, _, truncated, last_info = env.step(_chase_ego_actions(env))
        if truncated:
            break

    env.export_generated_csv(args.csv_output)
    _plot_result(env, args.plot_output)

    print("demo finished")
    print(f"track_file={track_file}")
    print(f"ego_id={ego_id}, agent_ids={env.controlled_agent_ids}, start_time_ms={start_time_ms}")
    print(f"last_info={last_info}")
    print(f"csv_output={Path(args.csv_output).resolve()}")
    print(f"plot_output={Path(args.plot_output).resolve()}")


if __name__ == "__main__":
    main()
