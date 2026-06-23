import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


EPS = 1e-6


@dataclass
class VehicleState:
    track_id: int
    timestamp_ms: int
    x: float
    y: float
    vx: float
    vy: float
    psi_rad: float
    length: float
    width: float
    agent_type: str = "car"

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def euclidean_distance(a: VehicleState, b: VehicleState) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def range_rate(a: VehicleState, b: VehicleState) -> float:
    dx = b.x - a.x
    dy = b.y - a.y
    distance = math.hypot(dx, dy)
    if distance < EPS:
        return 0.0
    dvx = b.vx - a.vx
    dvy = b.vy - a.vy
    return (dx * dvx + dy * dvy) / distance


def time_to_collision(a: VehicleState, b: VehicleState, max_ttc: float = 10.0) -> float:
    closing_rate = range_rate(a, b)
    if closing_rate >= 0.0:
        return math.inf
    return min(euclidean_distance(a, b) / max(-closing_rate, EPS), max_ttc)


def relative_heading_cosine(a: VehicleState, b: VehicleState) -> float:
    dx = b.x - a.x
    dy = b.y - a.y
    dvx = b.vx - a.vx
    dvy = b.vy - a.vy
    distance = math.hypot(dx, dy)
    relative_speed = math.hypot(dvx, dvy)
    if distance < EPS or relative_speed < EPS:
        return 1.0
    return (dx * dvx + dy * dvy) / (distance * relative_speed)


def vehicle_circle_centers(state: VehicleState) -> List[Tuple[float, float]]:
    length = max(float(state.length), EPS)
    width = max(float(state.width), EPS)
    yaw = state.psi_rad
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    half_offset = max((length - width) / 2.0, 0.0)

    offsets: Sequence[float]
    if length < 4.0:
        offsets = (-half_offset, half_offset)
    elif length < 8.0:
        offsets = (0.0, -half_offset, half_offset)
    else:
        offsets = (0.0, -half_offset, half_offset, -half_offset / 2.0, half_offset / 2.0)

    return [(state.x + off * cos_yaw, state.y + off * sin_yaw) for off in offsets]


def collision_threshold(width_a: float, width_b: float) -> float:
    return (width_a + width_b) / math.sqrt(3.8)


def min_circle_distance(a: VehicleState, b: VehicleState) -> float:
    centers_a = vehicle_circle_centers(a)
    centers_b = vehicle_circle_centers(b)
    return min(math.hypot(ax - bx, ay - by) for ax, ay in centers_a for bx, by in centers_b)


def has_circle_collision(a: VehicleState, b: VehicleState) -> bool:
    return min_circle_distance(a, b) < collision_threshold(a.width, b.width)


def nearest_vehicle(subject: VehicleState, others: Iterable[VehicleState]):
    nearest = None
    nearest_distance = math.inf
    for other in others:
        distance = euclidean_distance(subject, other)
        if distance < nearest_distance:
            nearest = other
            nearest_distance = distance
    return nearest, nearest_distance


def state_to_observation(agent: VehicleState, ego: VehicleState, other_agents: Sequence[VehicleState]) -> np.ndarray:
    nearest, nearest_distance = nearest_vehicle(agent, other_agents)
    ttc = time_to_collision(agent, ego, max_ttc=10.0)
    if math.isinf(ttc):
        ttc = 10.0

    observation = [
        agent.x,
        agent.y,
        agent.speed,
        wrap_angle(agent.psi_rad),
        ego.x - agent.x,
        ego.y - agent.y,
        ego.vx - agent.vx,
        ego.vy - agent.vy,
        euclidean_distance(agent, ego),
        ttc,
    ]
    if nearest is None:
        observation.extend([0.0, 0.0, 50.0])
    else:
        observation.extend([nearest.x - agent.x, nearest.y - agent.y, min(nearest_distance, 50.0)])
    return np.asarray(observation, dtype=np.float32)


@dataclass
class TrajectoryMotionStats:
    speed_mean: float
    speed_max: float
    speed_min: float
    accel_mean: float
    accel_max: float
    accel_min: float
    jerk_mean: float
    jerk_max: float
    jerk_min: float
    yaw_rate_mean: float
    yaw_rate_max: float
    yaw_rate_min: float
    delta_v_max: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "speed_mean": self.speed_mean,
            "speed_max": self.speed_max,
            "speed_min": self.speed_min,
            "accel_mean": self.accel_mean,
            "accel_max": self.accel_max,
            "accel_min": self.accel_min,
            "jerk_mean": self.jerk_mean,
            "jerk_max": self.jerk_max,
            "jerk_min": self.jerk_min,
            "yaw_rate_mean": self.yaw_rate_mean,
            "yaw_rate_max": self.yaw_rate_max,
            "yaw_rate_min": self.yaw_rate_min,
            "delta_v_max": self.delta_v_max,
        }


def _safe_stats(values: Sequence[float]) -> Tuple[float, float, float]:
    if not values:
        return math.nan, math.nan, math.nan
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.max()), float(array.min())


def trajectory_motion_stats(states: Sequence[VehicleState]) -> TrajectoryMotionStats:
    if len(states) < 2:
        return TrajectoryMotionStats(
            speed_mean=math.nan, speed_max=math.nan, speed_min=math.nan,
            accel_mean=math.nan, accel_max=math.nan, accel_min=math.nan,
            jerk_mean=math.nan, jerk_max=math.nan, jerk_min=math.nan,
            yaw_rate_mean=math.nan, yaw_rate_max=math.nan, yaw_rate_min=math.nan,
            delta_v_max=math.nan,
        )
    speeds = [state.speed for state in states]
    dts = np.diff([state.timestamp_ms for state in states]) / 1000.0
    if np.any(dts <= 0):
        accel, jerk, yaw_rates, delta_vs = [], [], [], []
    else:
        accel = [(speeds[i + 1] - speeds[i]) / dts[i] for i in range(len(dts))]
        yaw_rates = [wrap_angle(states[i + 1].psi_rad - states[i].psi_rad) / dts[i] for i in range(len(dts))]
        delta_vs = [math.hypot(states[i + 1].vx - states[i].vx, states[i + 1].vy - states[i].vy) for i in range(len(dts))]
        jerk = [(accel[i + 1] - accel[i]) / dts[i + 1] for i in range(len(accel) - 1)] if len(accel) >= 2 else []
    speed_mean, speed_max, speed_min = _safe_stats(speeds)
    accel_mean, accel_max, accel_min = _safe_stats(accel)
    jerk_mean, jerk_max, jerk_min = _safe_stats(jerk)
    yaw_rate_mean, yaw_rate_max, yaw_rate_min = _safe_stats(yaw_rates)
    _, delta_v_max, _ = _safe_stats(delta_vs)
    return TrajectoryMotionStats(
        speed_mean=speed_mean, speed_max=speed_max, speed_min=speed_min,
        accel_mean=accel_mean, accel_max=accel_max, accel_min=accel_min,
        jerk_mean=jerk_mean, jerk_max=jerk_max, jerk_min=jerk_min,
        yaw_rate_mean=yaw_rate_mean, yaw_rate_max=yaw_rate_max, yaw_rate_min=yaw_rate_min,
        delta_v_max=delta_v_max,
    )


def approximate_delta_v(a: VehicleState, b: VehicleState, overlap_ratio: float = 0.3) -> float:
    dvx = a.vx - b.vx
    dvy = a.vy - b.vy
    return math.hypot(dvx, dvy) * overlap_ratio


def generalized_time_to_collision(a: VehicleState, b: VehicleState, max_gttc: float = 10.0) -> float:
    distance = euclidean_distance(a, b)
    if distance < EPS:
        return 0.0
    projected_rate = range_rate(a, b)
    if projected_rate >= -EPS:
        return math.inf
    return min(distance / -projected_rate, max_gttc)


def proportion_stopping_distance(state: VehicleState, conflict_point: Tuple[float, float], max_deceleration: float = 6.0) -> float:
    speed = state.speed
    if speed < 1.0:
        return math.inf
    distance_to_conflict = math.hypot(state.x - conflict_point[0], state.y - conflict_point[1])
    minimum_stopping_distance = speed * speed / (2.0 * max(max_deceleration, EPS))
    return distance_to_conflict / max(minimum_stopping_distance, EPS)


def _closest_conflict_index(states: Sequence[VehicleState], conflict_point: Tuple[float, float]) -> Optional[int]:
    best = None
    best_dist = math.inf
    for i, state in enumerate(states):
        d = math.hypot(state.x - conflict_point[0], state.y - conflict_point[1])
        if d < best_dist:
            best_dist = d
            best = i
    return best


def post_encroachment_time(a_states: Sequence[VehicleState], b_states: Sequence[VehicleState], conflict_point: Tuple[float, float]) -> float:
    a_index = _closest_conflict_index(a_states, conflict_point)
    b_index = _closest_conflict_index(b_states, conflict_point)
    if a_index is None or b_index is None:
        return math.nan
    return abs(a_states[a_index].timestamp_ms - b_states[b_index].timestamp_ms) / 1000.0


@dataclass
class InteractionRiskStats:
    min_pet: float
    min_psd: float
    min_gttc: float
    max_delta_v: float
    conflict_time_gap: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "min_pet": self.min_pet,
            "min_psd": self.min_psd,
            "min_gttc": self.min_gttc,
            "max_delta_v": self.max_delta_v,
            "conflict_time_gap": self.conflict_time_gap,
        }


def interaction_risk_stats(
    a_states: Sequence[VehicleState],
    b_states: Sequence[VehicleState],
    conflict_point: Optional[Tuple[float, float]] = None,
    max_deceleration: float = 6.0,
) -> InteractionRiskStats:
    min_pet = math.nan
    min_psd = math.inf
    min_gttc = math.inf
    max_delta_v = 0.0
    conflict_time_gap = math.nan
    if conflict_point is not None:
        min_pet = post_encroachment_time(a_states, b_states, conflict_point)
        conflict_time_gap = min_pet
    for a_state, b_state in zip(a_states, b_states):
        gttc = generalized_time_to_collision(a_state, b_state)
        if math.isfinite(gttc):
            min_gttc = min(min_gttc, gttc)
        if conflict_point is not None:
            psd = proportion_stopping_distance(a_state, conflict_point, max_deceleration)
            if math.isfinite(psd):
                min_psd = min(min_psd, psd)
        dv = approximate_delta_v(a_state, b_state)
        max_delta_v = max(max_delta_v, dv)
    if not math.isfinite(min_gttc):
        min_gttc = math.inf
    if not math.isfinite(min_psd):
        min_psd = math.inf
    return InteractionRiskStats(
        min_pet=min_pet,
        min_psd=min_psd,
        min_gttc=min_gttc,
        max_delta_v=max_delta_v,
        conflict_time_gap=conflict_time_gap,
    )

