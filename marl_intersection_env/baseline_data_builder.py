"""
Build trajectory window datasets from maddpg_intersection_seeds.csv for
GAN/diffusion baselines (TimeGAN, TTS-GAN, DiffSCTG).

Outputs:
  - intersection_trajectory_windows_{window_size}x{seq_len}.npz
  - metadata.csv (scenario, track_file, ego_id, agent_id, start_time_ms)
"""

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

for candidate in [Path(__file__).resolve().parents[1] / "INTERACTION" / "INTERACTION", Path.cwd()]:
    if (candidate / "python" / "utils" / "dataset_reader.py").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
        break

from python.utils import dataset_reader

from .risk_metrics import VehicleState
from .seed_extractor import DangerSeed, load_seeds_csv

FEATURE_NAMES = [
    "ego_x", "ego_y", "ego_vx", "ego_vy", "ego_yaw",
    "agent_x", "agent_y", "agent_vx", "agent_vy", "agent_yaw",
    "rel_x", "rel_y", "rel_vx", "rel_vy",
]


def _recorded_state(track, timestamp_ms: int) -> VehicleState:
    if timestamp_ms not in track.motion_states:
        available = sorted(track.motion_states)
        timestamp_ms = min(available, key=lambda t: abs(t - timestamp_ms))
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


def _extract_window_cached(
    tracks: dict,
    ego_id: int,
    agent_id: int,
    start_time_ms: int,
    seq_len: int,
    dt: float = 0.1,
) -> Optional[np.ndarray]:
    """Extract a trajectory window from pre-loaded tracks."""
    features = []
    for step in range(seq_len):
        timestamp_ms = start_time_ms + int(round(step * dt * 1000.0))
        try:
            ego = _recorded_state(tracks[ego_id], timestamp_ms)
            agent = _recorded_state(tracks[agent_id], timestamp_ms)
        except Exception:
            return None

        rel_x = ego.x - agent.x
        rel_y = ego.y - agent.y
        rel_vx = ego.vx - agent.vx
        rel_vy = ego.vy - agent.vy

        features.append([
            ego.x, ego.y, ego.vx, ego.vy, ego.psi_rad,
            agent.x, agent.y, agent.vx, agent.vy, agent.psi_rad,
            rel_x, rel_y, rel_vx, rel_vy,
        ])

    return np.array(features, dtype=np.float32)


def build_dataset(
    seeds: List[DangerSeed],
    output_path: str,
    window_size: int = 50,
    seq_len: int = 40,
    dt: float = 0.1,
    stride_steps: int = 5,
    stride_count: int = 4,
) -> Tuple[np.ndarray, List[dict]]:
    """Build trajectory windows with time-offset augmentation and track-file caching."""
    windows = []
    metadata = []
    track_cache: Dict[str, dict] = {}
    total = len(seeds) * (2 * stride_count + 1)
    done = 0

    for seed in seeds:
        # Cache track files
        if seed.track_file not in track_cache:
            track_cache[seed.track_file] = dataset_reader.read_tracks(seed.track_file)
        tracks = track_cache[seed.track_file]

        if seed.ego_id not in tracks:
            continue
        for agent_id in seed.agent_ids:
            if agent_id not in tracks:
                continue
            for offset in range(-stride_count, stride_count + 1):
                offset_ms = offset * stride_steps * int(round(dt * 1000.0))
                start_ms = seed.start_time_ms + offset_ms
                window = _extract_window_cached(
                    tracks, seed.ego_id, agent_id,
                    start_ms, seq_len, dt,
                )
                if window is not None and window.shape[0] == seq_len:
                    windows.append(window)
                    metadata.append({
                        "scenario": seed.scenario,
                        "track_file": seed.track_file,
                        "ego_id": seed.ego_id,
                        "agent_id": agent_id,
                        "start_time_ms": start_ms,
                        "arrival_time_gap": seed.arrival_time_gap or "",
                        "intersection_conflict_score": seed.intersection_conflict_score or "",
                    })
                done += 1
        if done % 500 == 0:
            print(f"  progress: {done}/{total} ({len(windows)} windows collected)")

    if not windows:
        raise RuntimeError("no valid windows extracted")

    stacked = np.stack(windows, axis=0)  # (N, seq_len, feature_dim)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, windows=stacked, feature_names=FEATURE_NAMES)

    meta_path = Path(output_path).with_suffix(".csv")
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metadata[0].keys()))
        writer.writeheader()
        writer.writerows(metadata)

    return stacked, metadata


def main():
    parser = argparse.ArgumentParser(description="Build trajectory window datasets for baselines")
    parser.add_argument("--seed-file", default="maddpg_intersection_seeds.csv")
    parser.add_argument("--output", default="baseline_datasets/intersection_trajectory_windows_50x40.npz")
    parser.add_argument("--max-seeds", type=int, default=200)
    parser.add_argument("--seq-len", type=int, default=40)
    parser.add_argument("--dt", type=float, default=0.1)
    args = parser.parse_args()

    seeds = load_seeds_csv(args.seed_file, max_seeds=args.max_seeds)
    print(f"loaded {len(seeds)} seeds")

    windows, metadata = build_dataset(
        seeds=seeds,
        output_path=args.output,
        seq_len=args.seq_len,
        dt=args.dt,
    )
    print(f"built {len(windows)} windows ({windows.shape})")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
