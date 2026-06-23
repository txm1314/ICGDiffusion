import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

for candidate in [Path(__file__).resolve().parents[1] / "INTERACTION" / "INTERACTION", Path.cwd()]:
    if (candidate / "python" / "utils" / "dataset_reader.py").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
        break

from python.utils import dataset_reader

from .risk_metrics import (
    VehicleState,
    collision_threshold,
    euclidean_distance,
    has_circle_collision,
    range_rate,
    time_to_collision,
    wrap_angle,
)


RolloutKey = Tuple[str, str]


def _load_generated_tracks(path: Path):
    rollouts: Dict[RolloutKey, Dict[int, List[VehicleState]]] = defaultdict(lambda: defaultdict(list))
    metadata: Dict[RolloutKey, dict] = {}
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            key = (row["seed_index"], row["rollout_index"])
            state = VehicleState(
                track_id=int(row["track_id"]),
                timestamp_ms=int(row["timestamp_ms"]),
                x=float(row["x"]),
                y=float(row["y"]),
                vx=float(row["vx"]),
                vy=float(row["vy"]),
                psi_rad=float(row["psi_rad"]),
                length=float(row["length"]),
                width=float(row["width"]),
                agent_type=row.get("agent_type", "car"),
            )
            rollouts[key][state.track_id].append(state)
            if key not in metadata:
                metadata[key] = dict(row)
                metadata[key]["primary_hazard_id"] = state.track_id
    for agent_tracks in rollouts.values():
        for states in agent_tracks.values():
            states.sort(key=lambda state: state.timestamp_ms)
    return rollouts, metadata


def _recorded_state(track, timestamp_ms: int) -> VehicleState:
    if timestamp_ms not in track.motion_states:
        timestamp_ms = min(track.motion_states, key=lambda time: abs(time - timestamp_ms))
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


def _nearest_generated_states(agent_tracks: Dict[int, List[VehicleState]], timestamp_ms: int) -> List[VehicleState]:
    states = []
    for track_states in agent_tracks.values():
        if not track_states:
            continue
        nearest = min(track_states, key=lambda state: abs(state.timestamp_ms - timestamp_ms))
        if abs(nearest.timestamp_ms - timestamp_ms) <= 100:
            states.append(nearest)
    return states


def _nearest_generated_state(track_states: List[VehicleState], timestamp_ms: int) -> Optional[VehicleState]:
    if not track_states:
        return None
    nearest = min(track_states, key=lambda state: abs(state.timestamp_ms - timestamp_ms))
    if abs(nearest.timestamp_ms - timestamp_ms) <= 100:
        return nearest
    return None


def _integrate_ego(
    state: VehicleState,
    acceleration: float,
    target_yaw: float,
    timestamp_ms: int,
    dt: float,
    max_speed: float,
    max_yaw_rate_deg: float = 12.0,
) -> VehicleState:
    speed = float(np.clip(state.speed + acceleration * dt, 0.0, max_speed))
    max_yaw_step = math.radians(max_yaw_rate_deg) * dt
    yaw_delta = np.clip(wrap_angle(target_yaw - state.psi_rad), -max_yaw_step, max_yaw_step)
    yaw = wrap_angle(state.psi_rad + float(yaw_delta))
    vx = speed * math.cos(yaw)
    vy = speed * math.sin(yaw)
    return VehicleState(
        track_id=state.track_id,
        timestamp_ms=timestamp_ms,
        x=state.x + vx * dt,
        y=state.y + vy * dt,
        vx=vx,
        vy=vy,
        psi_rad=yaw,
        length=state.length,
        width=state.width,
        agent_type=state.agent_type,
    )


def _bounded_velocity(
    desired_vx: float,
    desired_vy: float,
    prev_vx: float,
    prev_vy: float,
    max_accel: float,
    max_decel: float,
    dt: float,
) -> Tuple[float, float]:
    dvx = desired_vx - prev_vx
    dvy = desired_vy - prev_vy
    dv = math.hypot(dvx, dvy)
    if dv <= 1e-9:
        return desired_vx, desired_vy

    prev_speed = math.hypot(prev_vx, prev_vy)
    max_dv = max_accel * dt
    if prev_speed > 0.01:
        dv_along = (dvx * prev_vx + dvy * prev_vy) / prev_speed
        max_dv = (max_accel if dv_along > 0.0 else max_decel) * dt
    if dv > max_dv:
        desired_vx = prev_vx + dvx * max_dv / dv
        desired_vy = prev_vy + dvy * max_dv / dv
    return desired_vx, desired_vy


def _offset_live_ego_target(ego: VehicleState, lateral_offset: float) -> Tuple[float, float]:
    yaw = math.atan2(ego.vy, ego.vx) if ego.speed > 0.05 else ego.psi_rad
    normal_x = -math.sin(yaw)
    normal_y = math.cos(yaw)
    return ego.x + lateral_offset * normal_x, ego.y + lateral_offset * normal_y


def _integrate_online_hazard(
    hazard: VehicleState,
    ego: VehicleState,
    nominal: Optional[VehicleState],
    timestamp_ms: int,
    args,
) -> VehicleState:
    target_x, target_y = _offset_live_ego_target(ego, args.online_hazard_offset)
    horizon = max(args.online_hazard_horizon, args.dt)
    intercept_x = hazard.x + (target_x - hazard.x) * min(1.0, args.dt / horizon)
    intercept_y = hazard.y + (target_y - hazard.y) * min(1.0, args.dt / horizon)

    if nominal is not None:
        blend = float(np.clip(args.online_hazard_blend, 0.0, 1.0))
        desired_x = (1.0 - blend) * nominal.x + blend * intercept_x
        desired_y = (1.0 - blend) * nominal.y + blend * intercept_y
    else:
        desired_x = intercept_x
        desired_y = intercept_y

    raw_vx = (desired_x - hazard.x) / max(args.dt, 1e-6)
    raw_vy = (desired_y - hazard.y) / max(args.dt, 1e-6)
    speed = math.hypot(raw_vx, raw_vy)
    if speed > args.online_hazard_max_speed:
        scale = args.online_hazard_max_speed / max(speed, 1e-6)
        raw_vx *= scale
        raw_vy *= scale

    raw_vx, raw_vy = _bounded_velocity(
        raw_vx,
        raw_vy,
        hazard.vx,
        hazard.vy,
        args.online_hazard_max_accel,
        args.online_hazard_max_decel,
        args.dt,
    )
    speed = math.hypot(raw_vx, raw_vy)
    yaw = math.atan2(raw_vy, raw_vx) if speed > 0.05 else hazard.psi_rad
    return VehicleState(
        track_id=hazard.track_id,
        timestamp_ms=timestamp_ms,
        x=hazard.x + raw_vx * args.dt,
        y=hazard.y + raw_vy * args.dt,
        vx=raw_vx,
        vy=raw_vy,
        psi_rad=yaw,
        length=hazard.length,
        width=hazard.width,
        agent_type=hazard.agent_type,
    )


def _policy_acceleration(ego: VehicleState, replay_target: VehicleState, hazards: List[VehicleState], args) -> Tuple[float, bool]:
    desired_speed = min(replay_target.speed, args.max_speed)
    acceleration = np.clip((desired_speed - ego.speed) / max(args.dt, 1e-6), -args.max_deceleration, args.max_acceleration)
    emergency = False
    for hazard in hazards:
        distance = euclidean_distance(ego, hazard)
        ttc = time_to_collision(ego, hazard, max_ttc=args.ttc_horizon)
        if distance < args.emergency_distance or ttc < args.emergency_ttc:
            acceleration = -args.max_deceleration
            emergency = True
        elif distance < args.caution_distance or ttc < args.caution_ttc:
            acceleration = min(acceleration, -args.comfort_deceleration)
            emergency = True
    return float(acceleration), emergency


def _evasive_target_yaw(ego: VehicleState, replay_target: VehicleState, hazards: List[VehicleState], args) -> Tuple[float, float]:
    target_yaw = replay_target.psi_rad
    best_score = 0.0
    best_offset = 0.0
    cos_yaw = math.cos(ego.psi_rad)
    sin_yaw = math.sin(ego.psi_rad)
    for hazard in hazards:
        dx = hazard.x - ego.x
        dy = hazard.y - ego.y
        longitudinal = dx * cos_yaw + dy * sin_yaw
        lateral = -dx * sin_yaw + dy * cos_yaw
        distance = euclidean_distance(ego, hazard)
        ttc = time_to_collision(ego, hazard, max_ttc=args.ttc_horizon)
        if longitudinal < -args.evasive_rear_ignore_distance and distance > args.emergency_distance:
            continue
        distance_score = max(0.0, 1.0 - distance / max(args.evasive_distance, 1e-6))
        ttc_score = 0.0 if not math.isfinite(ttc) else max(0.0, 1.0 - ttc / max(args.evasive_ttc, 1e-6))
        lane_score = max(0.25, 1.0 - abs(lateral) / max(args.evasive_lateral_window, 1e-6))
        crossing_score = max(0.0, 1.0 - abs(longitudinal) / max(args.evasive_crossing_window, 1e-6))
        score = max(distance_score, ttc_score, crossing_score * distance_score) * lane_score
        if score <= best_score:
            continue
        # Steer away from the hazard's lateral side; if centered, choose the side
        # requiring the smaller deviation from the replay heading.
        if abs(lateral) < 0.25:
            left_yaw = wrap_angle(replay_target.psi_rad + math.radians(args.evasive_yaw_deg))
            right_yaw = wrap_angle(replay_target.psi_rad - math.radians(args.evasive_yaw_deg))
            left_cost = abs(wrap_angle(left_yaw - ego.psi_rad))
            right_cost = abs(wrap_angle(right_yaw - ego.psi_rad))
            side = 1.0 if left_cost <= right_cost else -1.0
        else:
            side = -1.0 if lateral > 0.0 else 1.0
        best_score = score
        best_offset = side * math.radians(args.evasive_yaw_deg) * min(1.0, max(args.evasive_min_strength, score))
    return wrap_angle(target_yaw + best_offset), best_score


def _policy_control(
    ego: VehicleState,
    replay_target: VehicleState,
    hazards: List[VehicleState],
    args,
) -> Tuple[float, float, bool]:
    acceleration, emergency = _policy_acceleration(ego, replay_target, hazards, args)
    if args.ego_policy == "evasive":
        target_yaw, evasive_score = _evasive_target_yaw(ego, replay_target, hazards, args)
        if evasive_score > 0.0 and ego.speed < args.evasive_min_speed:
            desired_acceleration = (args.evasive_min_speed - ego.speed) / max(args.dt, 1e-6)
            acceleration = max(acceleration, min(args.max_acceleration, desired_acceleration))
    else:
        target_yaw = replay_target.psi_rad
    return acceleration, target_yaw, emergency


def _drac(ego: VehicleState, hazard: VehicleState) -> float:
    closing_speed = -range_rate(ego, hazard)
    if closing_speed <= 0.0:
        return 0.0
    clearance = euclidean_distance(ego, hazard) - collision_threshold(ego.width, hazard.width)
    if clearance <= 1e-6:
        return math.inf
    return (closing_speed * closing_speed) / (2.0 * clearance)


def _pet_from_histories(
    ego_history: List[VehicleState],
    hazard_histories: Dict[int, List[VehicleState]],
    spatial_threshold: float,
) -> float:
    min_pet = math.inf
    for hazard_states in hazard_histories.values():
        for ego_state in ego_history:
            for hazard_state in hazard_states:
                if euclidean_distance(ego_state, hazard_state) <= spatial_threshold:
                    pet = abs(ego_state.timestamp_ms - hazard_state.timestamp_ms) / 1000.0
                    min_pet = min(min_pet, pet)
    return min_pet


def _evaluate_rollout(key: RolloutKey, agent_tracks: Dict[int, List[VehicleState]], meta: dict, args) -> dict:
    tracks = dataset_reader.read_tracks(meta["source_track_file"])
    ego_id = int(meta["ego_id"])
    timestamps = sorted({state.timestamp_ms for states in agent_tracks.values() for state in states})
    if len(timestamps) < 2 or ego_id not in tracks:
        return {}

    ego = _recorded_state(tracks[ego_id], timestamps[0])
    ego_history = [ego]
    collision = False
    min_distance = math.inf
    min_ttc = math.inf
    min_pet = math.inf
    max_drac = 0.0
    max_deceleration = 0.0
    hard_brake_count = 0
    emergency_brake_count = 0
    replay_deviations = []
    lateral_deviations = []
    primary_hazard_id = int(meta.get("primary_hazard_id", next(iter(agent_tracks))))
    online_primary = _nearest_generated_state(agent_tracks.get(primary_hazard_id, []), timestamps[0])

    for timestamp_ms in timestamps[1:]:
        replay_target = _recorded_state(tracks[ego_id], timestamp_ms)
        nominal_hazards = _nearest_generated_states(agent_tracks, timestamp_ms)
        if args.hazard_policy == "online_adversarial" and online_primary is not None:
            nominal_primary = _nearest_generated_state(agent_tracks.get(primary_hazard_id, []), timestamp_ms)
            online_primary = _integrate_online_hazard(online_primary, ego, nominal_primary, timestamp_ms, args)
            hazards = [online_primary] + [hazard for hazard in nominal_hazards if hazard.track_id != primary_hazard_id]
        else:
            hazards = nominal_hazards
        acceleration, target_yaw, emergency = _policy_control(ego, replay_target, hazards, args)
        ego = _integrate_ego(
            ego,
            acceleration,
            target_yaw,
            timestamp_ms,
            args.dt,
            args.max_speed,
            max_yaw_rate_deg=args.max_yaw_rate_deg,
        )
        ego_history.append(ego)
        replay_dx = ego.x - replay_target.x
        replay_dy = ego.y - replay_target.y
        replay_deviations.append(math.hypot(replay_dx, replay_dy))
        lateral_deviations.append(abs(-replay_dx * math.sin(replay_target.psi_rad) + replay_dy * math.cos(replay_target.psi_rad)))

        if acceleration < -args.hard_brake_threshold:
            hard_brake_count += 1
        if emergency:
            emergency_brake_count += 1
        max_deceleration = max(max_deceleration, max(0.0, -acceleration))

        for hazard in hazards:
            min_distance = min(min_distance, euclidean_distance(ego, hazard))
            ttc = time_to_collision(ego, hazard, max_ttc=args.ttc_horizon)
            if math.isfinite(ttc):
                min_ttc = min(min_ttc, ttc)
            drac = _drac(ego, hazard)
            if math.isfinite(drac):
                max_drac = max(max_drac, drac)
            collision = collision or has_circle_collision(ego, hazard)

    min_pet = _pet_from_histories(ego_history, agent_tracks, args.pet_distance)
    final_replay = _recorded_state(tracks[ego_id], timestamps[-1])
    final_deviation = euclidean_distance(ego_history[-1], final_replay)
    near_miss = min_distance < args.near_miss_distance
    low_ttc = min_ttc < args.low_ttc_threshold
    hard_brake = hard_brake_count > 0 or max_deceleration > args.hard_brake_threshold
    route_failure = final_deviation > args.success_deviation
    danger_exposure = collision or near_miss or low_ttc or hard_brake
    ego_failure = collision or route_failure or low_ttc or hard_brake
    success = not ego_failure
    return {
        "seed_index": key[0],
        "rollout_index": key[1],
        "scenario": meta.get("scenario", ""),
        "method": args.method_name,
        "ego_policy": args.ego_policy,
        "hazard_policy": args.hazard_policy,
        "ego_id": ego_id,
        "primary_hazard_id": primary_hazard_id,
        "agent_ids": " ".join(str(agent_id) for agent_id in sorted(agent_tracks)),
        "steps": len(ego_history) - 1,
        "collision": int(collision),
        "near_miss": int(near_miss),
        "low_ttc": int(low_ttc),
        "hard_brake": int(hard_brake),
        "route_failure": int(route_failure),
        "danger_exposure": int(danger_exposure),
        "ego_failure": int(ego_failure),
        "success": int(success),
        "min_distance": min_distance,
        "min_ttc": min_ttc,
        "min_pet": min_pet,
        "max_drac": max_drac,
        "max_deceleration": max_deceleration,
        "hard_brake_count": hard_brake_count,
        "emergency_brake_count": emergency_brake_count,
        "final_deviation": final_deviation,
        "ego_replay_deviation_mean": float(np.mean(replay_deviations)) if replay_deviations else 0.0,
        "ego_replay_deviation_max": float(np.max(replay_deviations)) if replay_deviations else 0.0,
        "ego_lateral_deviation_abs_mean": float(np.mean(lateral_deviations)) if lateral_deviations else 0.0,
        "ego_lateral_deviation_abs_max": float(np.max(lateral_deviations)) if lateral_deviations else 0.0,
    }


def _mean(rows: List[dict], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key, "") != "" and math.isfinite(float(row[key]))]
    return float(np.mean(values)) if values else math.nan


def validate(args) -> None:
    batch_dir = Path(args.batch_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rollouts, metadata = _load_generated_tracks(batch_dir / "all_generated_tracks.csv")

    rows = []
    for key, agent_tracks in list(rollouts.items())[: args.max_rollouts]:
        row = _evaluate_rollout(key, agent_tracks, metadata[key], args)
        if row:
            rows.append(row)
    if not rows:
        raise RuntimeError("no valid rollouts were evaluated")

    per_rollout_path = output_dir / "av_in_loop_metrics.csv"
    with open(per_rollout_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "method": args.method_name,
        "ego_policy": args.ego_policy,
        "hazard_policy": args.hazard_policy,
        "num_rollouts": len(rows),
        "danger_exposure_rate": _mean(rows, "danger_exposure"),
        "ego_failure_rate": _mean(rows, "ego_failure"),
        "collision_rate": _mean(rows, "collision"),
        "near_miss_rate": _mean(rows, "near_miss"),
        "low_ttc_rate": _mean(rows, "low_ttc"),
        "hard_brake_rate": _mean(rows, "hard_brake"),
        "route_failure_rate": _mean(rows, "route_failure"),
        "success_rate": _mean(rows, "success"),
        "min_distance_mean": _mean(rows, "min_distance"),
        "min_distance_min": float(np.min([float(row["min_distance"]) for row in rows])),
        "min_ttc_mean_finite": _mean(rows, "min_ttc"),
        "min_pet_mean_finite": _mean(rows, "min_pet"),
        "min_pet_min": float(np.min([float(row["min_pet"]) for row in rows if math.isfinite(float(row["min_pet"]))]))
        if any(math.isfinite(float(row["min_pet"])) for row in rows) else math.inf,
        "max_drac_mean": _mean(rows, "max_drac"),
        "max_drac_max": float(np.max([float(row["max_drac"]) for row in rows])),
        "max_deceleration_mean": _mean(rows, "max_deceleration"),
        "hard_brake_count_mean": _mean(rows, "hard_brake_count"),
        "emergency_brake_count_mean": _mean(rows, "emergency_brake_count"),
        "final_deviation_mean": _mean(rows, "final_deviation"),
        "ego_replay_deviation_mean": _mean(rows, "ego_replay_deviation_mean"),
        "ego_replay_deviation_max": float(np.max([float(row["ego_replay_deviation_max"]) for row in rows])),
        "ego_lateral_deviation_abs_mean": _mean(rows, "ego_lateral_deviation_abs_mean"),
        "ego_lateral_deviation_abs_max": float(np.max([float(row["ego_lateral_deviation_abs_max"]) for row in rows])),
        "evasive_effective_rate": _mean([
            {**row, "evasive_effective": int(float(row["ego_lateral_deviation_abs_max"]) >= args.evasive_effective_lateral_threshold)}
            for row in rows
        ], "evasive_effective"),
    }
    summary_path = output_dir / "av_in_loop_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        for key, value in summary.items():
            writer.writerow([key, value])

    print(f"per_rollout={per_rollout_path.resolve()}")
    print(f"summary={summary_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop validation of generated trajectories with a rule-based ego AV policy.")
    parser.add_argument("--batch-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method-name", default="generated")
    parser.add_argument("--max-rollouts", type=int, default=50)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--max-speed", type=float, default=9.0)
    parser.add_argument("--max-acceleration", type=float, default=1.6)
    parser.add_argument("--max-deceleration", type=float, default=6.0)
    parser.add_argument("--ego-policy", choices=["replay", "evasive"], default="replay")
    parser.add_argument("--hazard-policy", choices=["replay", "online_adversarial"], default="replay")
    parser.add_argument("--max-yaw-rate-deg", type=float, default=12.0)
    parser.add_argument("--evasive-yaw-deg", type=float, default=28.0)
    parser.add_argument("--evasive-distance", type=float, default=10.0)
    parser.add_argument("--evasive-ttc", type=float, default=3.0)
    parser.add_argument("--evasive-lateral-window", type=float, default=4.0)
    parser.add_argument("--evasive-crossing-window", type=float, default=6.0)
    parser.add_argument("--evasive-rear-ignore-distance", type=float, default=8.0)
    parser.add_argument("--evasive-min-strength", type=float, default=0.55)
    parser.add_argument("--evasive-min-speed", type=float, default=2.0)
    parser.add_argument("--comfort-deceleration", type=float, default=3.0)
    parser.add_argument("--hard-brake-threshold", type=float, default=3.5)
    parser.add_argument("--ttc-horizon", type=float, default=10.0)
    parser.add_argument("--emergency-ttc", type=float, default=1.2)
    parser.add_argument("--caution-ttc", type=float, default=2.5)
    parser.add_argument("--emergency-distance", type=float, default=4.0)
    parser.add_argument("--caution-distance", type=float, default=8.0)
    parser.add_argument("--success-deviation", type=float, default=6.0)
    parser.add_argument("--near-miss-distance", type=float, default=2.5)
    parser.add_argument("--low-ttc-threshold", type=float, default=1.5)
    parser.add_argument("--pet-distance", type=float, default=2.5)
    parser.add_argument("--evasive-effective-lateral-threshold", type=float, default=0.25)
    parser.add_argument("--online-hazard-offset", type=float, default=-0.4)
    parser.add_argument("--online-hazard-horizon", type=float, default=0.5)
    parser.add_argument("--online-hazard-blend", type=float, default=1.0)
    parser.add_argument("--online-hazard-max-speed", type=float, default=18.0)
    parser.add_argument("--online-hazard-max-accel", type=float, default=10.0)
    parser.add_argument("--online-hazard-max-decel", type=float, default=8.0)
    args = parser.parse_args()
    validate(args)


if __name__ == "__main__":
    main()
