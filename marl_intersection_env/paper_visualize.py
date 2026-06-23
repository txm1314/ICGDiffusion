import argparse
import csv
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from python.utils import dataset_reader

from .map_bounds import infer_map_file
from .risk_metrics import VehicleState, euclidean_distance, has_circle_collision, time_to_collision


def _read_generated(csv_path: str) -> Dict[int, List[VehicleState]]:
    tracks: Dict[int, List[VehicleState]] = {}
    with open(csv_path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            track_id = int(row["track_id"])
            tracks.setdefault(track_id, []).append(VehicleState(
                track_id=track_id,
                timestamp_ms=int(row["timestamp_ms"]),
                x=float(row["x"]),
                y=float(row["y"]),
                vx=float(row["vx"]),
                vy=float(row["vy"]),
                psi_rad=float(row["psi_rad"]),
                length=float(row["length"]),
                width=float(row["width"]),
                agent_type=row.get("agent_type", "car"),
            ))
    return tracks


def _track_state(track, timestamp_ms: int) -> VehicleState:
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


def _recorded_states(track, start_time_ms: int, end_time_ms: int) -> List[VehicleState]:
    states = []
    for timestamp_ms in sorted(track.motion_states):
        if start_time_ms <= timestamp_ms <= end_time_ms:
            states.append(_track_state(track, timestamp_ms))
    return states


def _vehicle_corners(state: VehicleState) -> np.ndarray:
    half_l = state.length / 2.0
    half_w = state.width / 2.0
    corners = np.asarray([
        [-half_l, -half_w],
        [half_l, -half_w],
        [half_l, half_w],
        [-half_l, half_w],
    ])
    rotation = np.asarray([
        [math.cos(state.psi_rad), -math.sin(state.psi_rad)],
        [math.sin(state.psi_rad), math.cos(state.psi_rad)],
    ])
    return corners @ rotation.T + np.asarray([state.x, state.y])


def _draw_vehicle(ax, state: VehicleState, color: str, label: str = None, alpha: float = 0.85, linewidth: float = 1.8):
    polygon = patches.Polygon(_vehicle_corners(state), closed=True, facecolor=color, edgecolor="black", alpha=alpha, linewidth=linewidth, zorder=10)
    ax.add_patch(polygon)
    dx = math.cos(state.psi_rad) * state.length * 0.45
    dy = math.sin(state.psi_rad) * state.length * 0.45
    ax.arrow(state.x, state.y, dx, dy, width=0.05, head_width=0.7, head_length=0.9, color="black", zorder=11, length_includes_head=True)
    if label:
        ax.text(state.x, state.y + 2.0, label, ha="center", va="bottom", fontsize=9, weight="bold", zorder=12)


def _draw_map(ax, map_file: str):
    if not map_file or not Path(map_file).exists():
        return
    root = ET.parse(map_file).getroot()
    points = {int(node.get("id")): (float(node.get("x")), float(node.get("y"))) for node in root.findall("node") if node.get("x") is not None}
    style = {
        "curbstone": dict(color="#303030", linewidth=1.0, zorder=1),
        "road_border": dict(color="#303030", linewidth=1.0, zorder=1),
        "line_thin": dict(color="white", linewidth=0.8, zorder=2, alpha=0.9),
        "line_thick": dict(color="white", linewidth=1.4, zorder=2, alpha=0.95),
        "stop_line": dict(color="#f7f7f7", linewidth=2.0, zorder=2),
        "pedestrian_marking": dict(color="#f0f0f0", linewidth=0.8, zorder=2, alpha=0.65, linestyle="--"),
        "bike_marking": dict(color="#f0f0f0", linewidth=0.8, zorder=2, alpha=0.65, linestyle="--"),
        "virtual": dict(color="#8ab6ff", linewidth=0.7, zorder=1, alpha=0.6, linestyle=":"),
    }
    for way in root.findall("way"):
        way_type = None
        for tag in way.findall("tag"):
            if tag.get("k") == "type":
                way_type = tag.get("v")
                break
        if way_type not in style:
            continue
        xy = [points[int(nd.get("ref"))] for nd in way.findall("nd") if int(nd.get("ref")) in points]
        if len(xy) >= 2:
            xs, ys = zip(*xy)
            ax.plot(xs, ys, **style[way_type])


def _find_risk_frame(ego_states: List[VehicleState], generated: Dict[int, List[VehicleState]]):
    ego_by_time = {state.timestamp_ms: state for state in ego_states}
    best = None
    for agent_id, states in generated.items():
        for state in states:
            ego = ego_by_time.get(state.timestamp_ms)
            if ego is None:
                continue
            distance = euclidean_distance(state, ego)
            ttc = time_to_collision(state, ego)
            collision = has_circle_collision(state, ego)
            score = distance + (0.0 if math.isinf(ttc) else 0.5 * ttc) - (10.0 if collision else 0.0)
            if best is None or score < best[0]:
                best = (score, state.timestamp_ms, agent_id, distance, ttc, collision)
    return best


def _axis_limits(*state_groups: List[VehicleState]) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    xs, ys = [], []
    for states in state_groups:
        for state in states:
            xs.append(state.x)
            ys.append(state.y)
    pad = 15.0
    return (min(xs) - pad, max(xs) + pad), (min(ys) - pad, max(ys) + pad)


def _map_limits(map_file: str, pad: float = 8.0):
    if not map_file or not Path(map_file).exists():
        return None
    root = ET.parse(map_file).getroot()
    xs, ys = [], []
    for node in root.findall("node"):
        if node.get("x") is not None and node.get("y") is not None:
            xs.append(float(node.get("x")))
            ys.append(float(node.get("y")))
    if not xs or not ys:
        return None
    return (min(xs) - pad, max(xs) + pad), (min(ys) - pad, max(ys) + pad)


def visualize(args) -> None:
    generated = _read_generated(args.generated_csv)
    tracks = dataset_reader.read_tracks(args.track_file)
    ego_track = tracks[args.ego_id]
    all_generated_states = [state for states in generated.values() for state in states]
    start_time_ms = min(state.timestamp_ms for state in all_generated_states)
    end_time_ms = max(state.timestamp_ms for state in all_generated_states)
    ego_states = _recorded_states(ego_track, start_time_ms, end_time_ms)
    risk = _find_risk_frame(ego_states, generated)
    risk_time = risk[1] if risk else end_time_ms

    map_file = args.map_file or infer_map_file(args.track_file)
    fig, ax = plt.subplots(figsize=(10, 8), facecolor="white")
    ax.set_facecolor("#6f6f6f")
    _draw_map(ax, map_file)

    ego_x = [state.x for state in ego_states]
    ego_y = [state.y for state in ego_states]
    ax.plot(ego_x, ego_y, color="black", linewidth=3.0, label="Ego replay", zorder=5)
    ax.scatter(ego_x[0], ego_y[0], color="black", s=55, marker="o", zorder=6)
    ax.scatter(ego_x[-1], ego_y[-1], color="black", s=75, marker="X", zorder=6)

    colors = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
    generated_state_groups = []
    for index, (agent_id, states) in enumerate(sorted(generated.items())):
        color = colors[index % len(colors)]
        generated_state_groups.append(states)
        ax.plot([s.x for s in states], [s.y for s in states], color=color, linewidth=2.8, label=f"Generated agent {agent_id}", zorder=6)
        if agent_id in tracks:
            original = _recorded_states(tracks[agent_id], start_time_ms, end_time_ms)
            ax.plot([s.x for s in original], [s.y for s in original], color=color, linewidth=1.6, linestyle="--", alpha=0.55, label=f"Original agent {agent_id}", zorder=4)
        ax.scatter(states[0].x, states[0].y, color=color, s=45, marker="o", zorder=7)
        ax.scatter(states[-1].x, states[-1].y, color=color, s=65, marker="X", zorder=7)

    ego_at_risk = next((state for state in ego_states if state.timestamp_ms == risk_time), ego_states[-1])
    _draw_vehicle(ax, ego_at_risk, "#111111", label=f"ego {args.ego_id}")
    for index, (agent_id, states) in enumerate(sorted(generated.items())):
        state_at_risk = min(states, key=lambda state: abs(state.timestamp_ms - risk_time))
        _draw_vehicle(ax, state_at_risk, colors[index % len(colors)], label=f"agent {agent_id}")

    if risk:
        _, _, risk_agent, distance, ttc, collision = risk
        risk_state = min(generated[risk_agent], key=lambda state: abs(state.timestamp_ms - risk_time))
        ax.plot([ego_at_risk.x, risk_state.x], [ego_at_risk.y, risk_state.y], color="#ffcc00", linewidth=2.2, linestyle="-", zorder=9)
        ax.scatter([ego_at_risk.x, risk_state.x], [ego_at_risk.y, risk_state.y], color="#ffcc00", s=80, zorder=13, edgecolor="black")
        ttc_text = "∞" if math.isinf(ttc) else f"{ttc:.2f}s"
        metrics = (
            f"Scenario: {Path(args.track_file).parent.name}\n"
            f"Risk time: {risk_time} ms\n"
            f"Min distance: {distance:.2f} m\n"
            f"TTC: {ttc_text}\n"
            f"Collision: {int(collision)}"
        )
        ax.text(0.02, 0.98, metrics, transform=ax.transAxes, va="top", ha="left", fontsize=11,
                bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#333333", alpha=0.92), zorder=20)

    if args.full_map:
        map_limits = _map_limits(map_file)
        xlim, ylim = map_limits if map_limits else _axis_limits(ego_states, *generated_state_groups)
    else:
        xlim, ylim = _axis_limits(ego_states, *generated_state_groups)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x / m", fontsize=12)
    ax.set_ylabel("y / m", fontsize=12)
    ax.set_title(args.title, fontsize=15, weight="bold")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    ax.grid(alpha=0.15)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"saved paper-style visualization to {Path(args.output).resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create paper-style trajectory visualization.")
    parser.add_argument("--generated-csv", default="generated_tracks/maddpg_intersection_1k_eval.csv")
    parser.add_argument("--track-file", default="recorded_trackfiles/DR_USA_Intersection_EP0/vehicle_tracks_000.csv")
    parser.add_argument("--ego-id", type=int, default=2)
    parser.add_argument("--map-file", default=None)
    parser.add_argument("--output", default="generated_tracks/paper_style_intersection.png")
    parser.add_argument("--title", default="High-Risk Intersection Trajectory Generation by MADDPG")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--full-map", action="store_true", help="Show the full intersection map instead of cropping around trajectories.")
    args = parser.parse_args()
    visualize(args)


if __name__ == "__main__":
    main()
