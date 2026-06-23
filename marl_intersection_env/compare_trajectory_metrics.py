"""
Compare real vs generated trajectory metrics.

Reads real INTERACTION tracks and generated all_generated_tracks.csv files,
then computes motion realism and interaction risk metrics for comparison.
"""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

for candidate in [Path(__file__).resolve().parents[1] / "INTERACTION" / "INTERACTION", Path.cwd()]:
    if (candidate / "python" / "utils" / "dataset_reader.py").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
        break

from python.utils import dataset_reader

from .risk_metrics import (
    VehicleState,
    TrajectoryMotionStats,
    InteractionRiskStats,
    euclidean_distance,
    has_circle_collision,
    interaction_risk_stats,
    time_to_collision,
    trajectory_motion_stats,
)


def _load_generated_tracks(path: str) -> Dict[Tuple[str, str], Dict[int, List[VehicleState]]]:
    rollouts: Dict[Tuple[str, str], Dict[int, List[VehicleState]]] = defaultdict(lambda: defaultdict(list))
    metadata: Dict[Tuple[str, str], dict] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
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
            metadata.setdefault(key, row)
    for agent_tracks in rollouts.values():
        for states in agent_tracks.values():
            states.sort(key=lambda s: s.timestamp_ms)
    return rollouts, metadata


def _extract_real_trajectory(
    track_file: str,
    ego_id: int,
    agent_ids: List[int],
    start_time_ms: int,
    horizon_steps: int,
    dt: float = 0.1,
) -> Dict[int, List[VehicleState]]:
    """Extract real recorded trajectory for comparison."""
    tracks = dataset_reader.read_tracks(track_file)
    result: Dict[int, List[VehicleState]] = defaultdict(list)
    for step in range(horizon_steps + 1):
        timestamp_ms = start_time_ms + int(round(step * dt * 1000.0))
        for track_id in [ego_id] + agent_ids:
            if track_id not in tracks:
                continue
            track = tracks[track_id]
            if timestamp_ms not in track.motion_states:
                available = sorted(track.motion_states)
                ts = min(available, key=lambda t: abs(t - timestamp_ms))
            else:
                ts = timestamp_ms
            motion = track.motion_states[ts]
            result[track_id].append(VehicleState(
                track_id=track_id,
                timestamp_ms=ts,
                x=motion.x, y=motion.y,
                vx=motion.vx, vy=motion.vy,
                psi_rad=motion.psi_rad,
                length=track.length, width=track.width,
                agent_type=track.agent_type,
            ))
    return result


def _compute_pair_metrics(
    ego_states: List[VehicleState],
    agent_states: List[VehicleState],
    conflict_point: Optional[Tuple[float, float]] = None,
) -> dict:
    """Compute all metrics for a single ego-agent pair."""
    motion = trajectory_motion_stats(ego_states)
    risk = interaction_risk_stats(ego_states, agent_states, conflict_point)

    min_distance = math.inf
    min_ttc = math.inf
    collision = False
    for ego_s, agent_s in zip(ego_states, agent_states):
        d = euclidean_distance(ego_s, agent_s)
        min_distance = min(min_distance, d)
        ttc = time_to_collision(ego_s, agent_s, max_ttc=10.0)
        if math.isfinite(ttc):
            min_ttc = min(min_ttc, ttc)
        collision = collision or has_circle_collision(ego_s, agent_s)

    result = {
        "min_distance": min_distance,
        "min_ttc": min_ttc if math.isfinite(min_ttc) else math.inf,
        "collision": int(collision),
    }
    result.update(motion.as_dict())
    result.update(risk.as_dict())
    return result


def _mean(values: List[float]) -> float:
    return float(np.mean(values)) if values else math.nan


def compare(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load real data
    gen_rollouts, gen_meta = _load_generated_tracks(args.generated_tracks)

    rows = []
    for key, agent_tracks in gen_rollouts.items():
        meta = gen_meta[key]
        track_file = meta["source_track_file"]
        ego_id = int(meta["ego_id"])
        agent_ids = sorted(agent_tracks.keys())
        start_time_ms = min(s.timestamp_ms for states in agent_tracks.values() for s in states)
        end_time_ms = max(s.timestamp_ms for states in agent_tracks.values() for s in states)
        horizon_steps = int(round((end_time_ms - start_time_ms) / 1000.0 / 0.1))

        # Generated metrics
        ego_gen = agent_tracks.get(ego_id, agent_tracks[list(agent_tracks.keys())[0]])
        for agent_id in agent_ids:
            if agent_id == ego_id:
                continue
            agent_gen = agent_tracks[agent_id]
            min_len = min(len(ego_gen), len(agent_gen))
            if min_len < 2:
                continue
            gen_metrics = _compute_pair_metrics(ego_gen[:min_len], agent_gen[:min_len])

            # Real metrics
            try:
                real_traj = _extract_real_trajectory(track_file, ego_id, [agent_id], start_time_ms, horizon_steps)
                if ego_id in real_traj and agent_id in real_traj:
                    real_ego = real_traj[ego_id]
                    real_agent = real_traj[agent_id]
                    min_len_real = min(len(real_ego), len(real_agent))
                    real_metrics = _compute_pair_metrics(real_ego[:min_len_real], real_agent[:min_len_real])
                else:
                    real_metrics = {}
            except Exception:
                real_metrics = {}

            row = {
                "seed_index": key[0],
                "rollout_index": key[1],
                "method": args.method_name,
                "ego_id": ego_id,
                "agent_id": agent_id,
                "scenario": meta.get("scenario", ""),
            }
            row.update({f"gen_{k}": v for k, v in gen_metrics.items()})
            row.update({f"real_{k}": v for k, v in real_metrics.items()})
            rows.append(row)

    # Write per-pair metrics
    if rows:
        pair_path = output_dir / "pairwise_comparison.csv"
        with open(pair_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Summary table
    summary_path = output_dir / "comparison_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "generated_mean", "real_mean", "delta"])
        for metric in [
            "min_distance", "min_ttc", "collision",
            "speed_mean", "speed_max", "accel_mean", "accel_max",
            "jerk_mean", "yaw_rate_mean",
            "min_pet", "min_psd", "min_gttc", "max_delta_v",
        ]:
            gen_vals = [r[f"gen_{metric}"] for r in rows if f"gen_{metric}" in r and math.isfinite(r[f"gen_{metric}"])]
            real_vals = [r[f"real_{metric}"] for r in rows if f"real_{metric}" in r and math.isfinite(r[f"real_{metric}"])]
            gen_mean = _mean(gen_vals)
            real_mean = _mean(real_vals)
            delta = gen_mean - real_mean if math.isfinite(gen_mean) and math.isfinite(real_mean) else math.nan
            writer.writerow([metric, f"{gen_mean:.4f}", f"{real_mean:.4f}", f"{delta:.4f}"])

    print(f"compared {len(rows)} pairs")
    print(f"pairwise={output_dir / 'pairwise_comparison.csv'}")
    print(f"summary={summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare real vs generated trajectory metrics")
    parser.add_argument("--generated-tracks", required=True, help="Path to all_generated_tracks.csv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method-name", default="generated")
    args = parser.parse_args()
    compare(args)


if __name__ == "__main__":
    main()
