import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

for candidate in [Path(__file__).resolve().parents[1] / "INTERACTION" / "INTERACTION", Path.cwd()]:
    if (candidate / "python" / "utils" / "dataset_reader.py").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
        break

from python.utils import dataset_reader

from .map_bounds import infer_map_file, load_map_bounds
from .risk_metrics import (
    VehicleState,
    euclidean_distance,
    has_circle_collision,
    nearest_vehicle,
    state_to_observation,
    time_to_collision,
    wrap_angle,
)


ActionInput = Union[Mapping[int, Sequence[float]], np.ndarray, Sequence[Sequence[float]]]


class MultiAgentIntersectionEnv:
    """Small MARL-style environment for high-risk INTERACTION trajectory generation.

    The environment replays ego/background vehicles from a recorded track file and lets
    selected agent vehicles be controlled by continuous actions. By default actions are
    `[acceleration, steering_angle]` for a kinematic bicycle model. Set
    `dynamics_model="yaw_rate"` to use `[acceleration, yaw_rate]`.
    It intentionally avoids a hard dependency on Gymnasium so it can run in this project
    with only numpy installed.
    """

    def __init__(
        self,
        track_file: str,
        ego_id: int,
        agent_ids: Sequence[int],
        start_time_ms: int,
        horizon_steps: int = 30,
        dt: float = 0.1,
        max_speed: float = 9.0,
        max_acceleration: float = 1.8,
        max_yaw_rate_deg: float = 10.0,
        max_steer_deg: float = 14.0,
        wheelbase: float = 2.8,
        dynamics_model: str = "bicycle",
        collision_is_terminal: bool = True,
        pedestrian_file: Optional[str] = None,
        map_file: Optional[str] = None,
        maps_dir: str = "maps",
        map_margin: float = 8.0,
        conflict_point: Optional[Tuple[float, float]] = None,
        target_arrival_gap: Optional[float] = None,
        reward_mode: str = "balanced",
    ):
        self.track_file = str(track_file)
        self.ego_id = int(ego_id)
        self.agent_ids = [int(agent_id) for agent_id in agent_ids]
        self.start_time_ms = int(start_time_ms)
        self.horizon_steps = int(horizon_steps)
        self.dt = float(dt)
        self.max_speed = float(max_speed)
        self.max_acceleration = float(max_acceleration)
        self.max_yaw_rate = math.radians(float(max_yaw_rate_deg))
        self.max_steer = math.radians(float(max_steer_deg))
        self.wheelbase = float(wheelbase)
        self.conflict_point = conflict_point
        self.target_arrival_gap = target_arrival_gap
        self.reward_mode = str(reward_mode)
        if self.reward_mode not in {"balanced", "risk_seeking"}:
            raise ValueError("reward_mode must be 'balanced' or 'risk_seeking'")
        self.dynamics_model = dynamics_model
        if self.dynamics_model not in {"bicycle", "yaw_rate"}:
            raise ValueError("dynamics_model must be 'bicycle' or 'yaw_rate'")
        self.collision_is_terminal = bool(collision_is_terminal)

        self.tracks = dataset_reader.read_tracks(self.track_file)
        self.pedestrian_tracks = self._load_pedestrian_tracks(pedestrian_file)
        inferred_map_file = map_file or infer_map_file(self.track_file, maps_dir=maps_dir)
        self.map_bounds = load_map_bounds(inferred_map_file, margin=map_margin) if inferred_map_file else None
        missing_ids = [track_id for track_id in [self.ego_id, *self.agent_ids] if track_id not in self.tracks]
        if missing_ids:
            raise ValueError(f"track ids not found in {self.track_file}: {missing_ids}")

        self.current_step = 0
        self.current_time_ms = self.start_time_ms
        self.agent_states: Dict[int, VehicleState] = {}
        self.generated_history: Dict[int, List[VehicleState]] = {}
        self.last_actions: Dict[int, Tuple[float, float]] = {}
        self.previous_actions: Dict[int, Tuple[float, float]] = {}

    @property
    def controlled_agent_ids(self) -> List[int]:
        return list(self.agent_ids)

    def reset(self) -> Dict[int, np.ndarray]:
        self.current_step = 0
        self.current_time_ms = self.start_time_ms
        self.agent_states = {
            agent_id: self._recorded_state(agent_id, self.start_time_ms)
            for agent_id in self.agent_ids
        }
        self.generated_history = {
            agent_id: [state]
            for agent_id, state in self.agent_states.items()
        }
        self.last_actions = {agent_id: (0.0, 0.0) for agent_id in self.agent_ids}
        self.previous_actions = {agent_id: (0.0, 0.0) for agent_id in self.agent_ids}
        return self._observations()

    def step(self, actions: ActionInput):
        action_dict = self._normalize_actions(actions)
        self.current_step += 1
        self.current_time_ms = self.start_time_ms + int(round(self.current_step * self.dt * 1000.0))

        next_states: Dict[int, VehicleState] = {}
        previous_actions = dict(self.last_actions)
        for agent_id, state in self.agent_states.items():
            acceleration, steering_or_yaw_rate = action_dict[agent_id]
            next_state = self._integrate_state(state, acceleration, steering_or_yaw_rate, self.current_time_ms)
            next_states[agent_id] = next_state
            self.generated_history[agent_id].append(next_state)
            self.last_actions[agent_id] = (acceleration, steering_or_yaw_rate)
        self.previous_actions = previous_actions
        self.agent_states = next_states

        observations = self._observations()
        rewards, info = self._rewards_and_info()
        terminated = bool(info["collision"] and self.collision_is_terminal)
        truncated = self.current_step >= self.horizon_steps or not self._has_replay_state(self.ego_id, self.current_time_ms)
        return observations, rewards, terminated, truncated, info

    def export_generated_csv(self, output_path: str) -> None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["track_id", "frame_id", "timestamp_ms", "agent_type", "x", "y", "vx", "vy", "psi_rad", "length", "width"])
            for agent_id in self.agent_ids:
                for state in self.generated_history.get(agent_id, []):
                    writer.writerow([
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

    def _normalize_actions(self, actions: ActionInput) -> Dict[int, Tuple[float, float]]:
        if isinstance(actions, Mapping):
            raw_actions = {int(agent_id): actions[agent_id] for agent_id in self.agent_ids}
        else:
            action_array = np.asarray(actions, dtype=float)
            if action_array.shape != (len(self.agent_ids), 2):
                raise ValueError(f"actions must have shape {(len(self.agent_ids), 2)}, got {action_array.shape}")
            raw_actions = {agent_id: action_array[i] for i, agent_id in enumerate(self.agent_ids)}

        normalized = {}
        for agent_id, action in raw_actions.items():
            acceleration = float(np.clip(action[0], -self.max_acceleration, self.max_acceleration))
            angular_limit = self.max_steer if self.dynamics_model == "bicycle" else self.max_yaw_rate
            steering_or_yaw_rate = float(np.clip(action[1], -angular_limit, angular_limit))
            normalized[agent_id] = (acceleration, steering_or_yaw_rate)
        return normalized

    def _integrate_state(self, state: VehicleState, acceleration: float, steering_or_yaw_rate: float, timestamp_ms: int) -> VehicleState:
        speed = float(np.clip(state.speed + acceleration * self.dt, 0.0, self.max_speed))
        if self.dynamics_model == "bicycle":
            yaw_rate = speed / max(self.wheelbase, 1e-3) * math.tan(steering_or_yaw_rate)
        else:
            yaw_rate = steering_or_yaw_rate
        yaw = wrap_angle(state.psi_rad + yaw_rate * self.dt)
        vx = speed * math.cos(yaw)
        vy = speed * math.sin(yaw)
        return VehicleState(
            track_id=state.track_id,
            timestamp_ms=timestamp_ms,
            x=state.x + vx * self.dt,
            y=state.y + vy * self.dt,
            vx=vx,
            vy=vy,
            psi_rad=yaw,
            length=state.length,
            width=state.width,
            agent_type=state.agent_type,
        )

    def _observations(self) -> Dict[int, np.ndarray]:
        ego = self._recorded_state(self.ego_id, self.current_time_ms)
        observations = {}
        background = self._background_states(self.current_time_ms)
        for agent_id, state in self.agent_states.items():
            others = [other for other_id, other in self.agent_states.items() if other_id != agent_id] + background
            observations[agent_id] = state_to_observation(state, ego, others)
        return observations

    def _rewards_and_info(self):
        ego = self._recorded_state(self.ego_id, self.current_time_ms)
        background = self._background_states(self.current_time_ms)
        rewards = {}
        min_distance = math.inf
        min_ttc = math.inf
        collision = False
        offroad = False
        pedestrian_min_distance = math.inf
        max_replay_deviation = 0.0
        mean_replay_deviation = 0.0
        max_action_delta = 0.0
        mean_action_delta = 0.0

        agent_distances_to_ego = {aid: euclidean_distance(s, ego) for aid, s in self.agent_states.items()}
        primary_agent_id = min(agent_distances_to_ego, key=agent_distances_to_ego.get) if agent_distances_to_ego else None

        for agent_id, state in self.agent_states.items():
            distance = euclidean_distance(state, ego)
            ttc = time_to_collision(state, ego, max_ttc=10.0)
            nearest, nearest_distance = nearest_vehicle(
                state,
                [other for other_id, other in self.agent_states.items() if other_id != agent_id] + background,
            )
            acceleration, steering_or_yaw_rate = self.last_actions[agent_id]
            previous_acceleration, previous_steering_or_yaw_rate = self.previous_actions.get(agent_id, (0.0, 0.0))
            recorded_state = self._recorded_state(agent_id, self.current_time_ms)
            replay_deviation = euclidean_distance(state, recorded_state)
            acceleration_delta = abs(acceleration - previous_acceleration)
            steering_delta = abs(steering_or_yaw_rate - previous_steering_or_yaw_rate)
            action_delta = acceleration_delta + steering_delta
            agent_offroad = self.map_bounds is not None and not self.map_bounds.contains(state.x, state.y)
            offroad = offroad or agent_offroad
            pedestrian_distances = [euclidean_distance(state, ped) for ped in background if ped.agent_type != "car"]
            if pedestrian_distances:
                pedestrian_min_distance = min(pedestrian_min_distance, min(pedestrian_distances))

            distance_reward = 2.2 * 10.0 / (distance + 1.0)

            ttc_reward = 0.0
            if not math.isinf(ttc):
                ttc_reward = 5.0 / (min(ttc, 5.0) + 0.1)

            interaction_reward = 0.0 if nearest is None else 2.0 / (nearest_distance + 1.0)

            inter_agent_reward = 0.0
            if len(self.agent_states) >= 2 and agent_id != primary_agent_id:
                primary_state = self.agent_states[primary_agent_id]
                distance_to_primary = euclidean_distance(state, primary_state)
                inter_agent_reward = 2.0 * 10.0 / (distance_to_primary + 1.0)

            smooth_penalty = 0.08 * abs(acceleration) + 0.7 * abs(steering_or_yaw_rate)
            action_change_penalty = 0.22 * acceleration_delta + 1.5 * steering_delta
            speed_penalty = 0.35 * max(0.0, state.speed - self.max_speed)
            offroad_penalty = 100.0 if agent_offroad else 0.0
            pedestrian_penalty = 0.0
            if pedestrian_distances:
                pedestrian_penalty = 5.0 / (min(pedestrian_distances) + 0.5)
            replay_deviation_penalty = 0.0
            if replay_deviation > 2.0:
                replay_deviation_penalty += 2.5 * (replay_deviation - 2.0)
            if replay_deviation > 5.0:
                replay_deviation_penalty += 6.0 * (replay_deviation - 5.0)
            collision_now = has_circle_collision(state, ego)
            near_miss_bonus = 0.0
            if not collision_now:
                if distance < 2.5:
                    near_miss_bonus = 20.0
                elif distance < 4.0:
                    near_miss_bonus = 10.0
            collision_bonus = 0.0
            low_ttc_bonus = 0.0
            progress_reward = 0.0
            if self.reward_mode == "risk_seeking":
                # Risk-seeking MADDPG baseline: make dangerous-but-legal interactions
                # worth more than simply replaying a conservative recorded path.
                distance_reward *= 1.8
                ttc_reward *= 2.5
                interaction_reward *= 1.2
                inter_agent_reward *= 1.4
                near_miss_bonus = 80.0 if distance < 2.5 and not collision_now else (35.0 if distance < 4.0 else 0.0)
                collision_bonus = 120.0 if collision_now else 0.0
                if math.isfinite(ttc):
                    if ttc < 1.5:
                        low_ttc_bonus = 55.0
                    elif ttc < 2.5:
                        low_ttc_bonus = 25.0
                progress_reward = 0.8 * state.speed
                smooth_penalty *= 0.3
                action_change_penalty *= 0.35
                replay_deviation_penalty *= 0.2
                # Keep hard safety constraints meaningful: offroad/pedestrian violations
                # are not rewarded as dangerous trajectory generation.
                offroad_penalty *= 1.0
                pedestrian_penalty *= 1.0
            conflict_point_reward = 0.0
            arrival_sync_reward = 0.0
            if self.conflict_point is not None:
                conflict_x, conflict_y = self.conflict_point
                agent_conflict_distance = math.hypot(state.x - conflict_x, state.y - conflict_y)
                ego_conflict_distance = math.hypot(ego.x - conflict_x, ego.y - conflict_y)
                conflict_point_reward = 10.0 / (agent_conflict_distance + 1.0)
                agent_eta = agent_conflict_distance / max(state.speed, 0.5)
                ego_eta = ego_conflict_distance / max(ego.speed, 0.5)
                arrival_gap = abs(agent_eta - ego_eta)
                arrival_sync_reward = 14.0 / (arrival_gap + 0.5)
                if arrival_gap < 2.0:
                    arrival_sync_reward += 6.0
                if arrival_gap < 1.0:
                    arrival_sync_reward += 12.0
                if self.reward_mode == "risk_seeking":
                    conflict_point_reward *= 1.6
                    arrival_sync_reward *= 1.8

            rewards[agent_id] = (
                distance_reward
                + ttc_reward
                + interaction_reward
                + inter_agent_reward
                + conflict_point_reward
                + arrival_sync_reward
                + near_miss_bonus
                + collision_bonus
                + low_ttc_bonus
                + progress_reward
                - smooth_penalty
                - action_change_penalty
                - speed_penalty
                - replay_deviation_penalty
                - offroad_penalty
                - pedestrian_penalty
            )
            min_distance = min(min_distance, distance)
            min_ttc = min(min_ttc, ttc)
            collision = collision or collision_now
            max_replay_deviation = max(max_replay_deviation, replay_deviation)
            mean_replay_deviation += replay_deviation
            max_action_delta = max(max_action_delta, action_delta)
            mean_action_delta += action_delta

        agent_count = max(1, len(self.agent_states))
        mean_replay_deviation /= agent_count
        mean_action_delta /= agent_count

        info = {
            "time_ms": self.current_time_ms,
            "min_distance": min_distance,
            "min_ttc": min_ttc,
            "collision": collision,
            "offroad": offroad,
            "pedestrian_min_distance": pedestrian_min_distance,
            "max_replay_deviation": max_replay_deviation,
            "mean_replay_deviation": mean_replay_deviation,
            "max_action_delta": max_action_delta,
            "mean_action_delta": mean_action_delta,
            "conflict_x": self.conflict_point[0] if self.conflict_point is not None else math.nan,
            "conflict_y": self.conflict_point[1] if self.conflict_point is not None else math.nan,
        }
        return rewards, info

    def _recorded_state(self, track_id: int, timestamp_ms: int) -> VehicleState:
        track = self.tracks[track_id]
        if timestamp_ms not in track.motion_states:
            available = sorted(track.motion_states)
            nearest_time = min(available, key=lambda time: abs(time - timestamp_ms))
            timestamp_ms = nearest_time
        motion = track.motion_states[timestamp_ms]
        return VehicleState(
            track_id=track.track_id,
            timestamp_ms=timestamp_ms,
            x=motion.x,
            y=motion.y,
            vx=motion.vx,
            vy=motion.vy,
            psi_rad=motion.psi_rad,
            length=track.length,
            width=track.width,
            agent_type=track.agent_type,
        )

    def _has_replay_state(self, track_id: int, timestamp_ms: int) -> bool:
        return timestamp_ms in self.tracks[track_id].motion_states

    def _load_pedestrian_tracks(self, pedestrian_file: Optional[str]):
        if pedestrian_file is None:
            candidate = Path(self.track_file).with_name(Path(self.track_file).name.replace("vehicle_tracks_", "pedestrian_tracks_"))
            pedestrian_file = str(candidate) if candidate.exists() else None
        if pedestrian_file is None or not Path(pedestrian_file).exists():
            return {}
        return dataset_reader.read_pedestrian(pedestrian_file)

    def _background_states(self, timestamp_ms: int) -> List[VehicleState]:
        states: List[VehicleState] = []
        excluded_vehicle_ids = {self.ego_id, *self.agent_ids}
        for track_id, track in self.tracks.items():
            if track_id in excluded_vehicle_ids or timestamp_ms not in track.motion_states:
                continue
            motion = track.motion_states[timestamp_ms]
            states.append(VehicleState(
                track_id=track.track_id,
                timestamp_ms=timestamp_ms,
                x=motion.x,
                y=motion.y,
                vx=motion.vx,
                vy=motion.vy,
                psi_rad=motion.psi_rad,
                length=track.length,
                width=track.width,
                agent_type=track.agent_type,
            ))
        for track_id, track in self.pedestrian_tracks.items():
            if timestamp_ms not in track.motion_states:
                continue
            motion = track.motion_states[timestamp_ms]
            states.append(VehicleState(
                track_id=track.track_id,
                timestamp_ms=timestamp_ms,
                x=motion.x,
                y=motion.y,
                vx=motion.vx,
                vy=motion.vy,
                psi_rad=math.atan2(motion.vy, motion.vx) if abs(motion.vx) + abs(motion.vy) > 1e-6 else 0.0,
                length=1.5,
                width=1.5,
                agent_type=track.agent_type,
            ))
        return states
