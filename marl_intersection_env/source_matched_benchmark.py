"""Build source-matched benchmark inputs for Round-5 fairness checks.

The benchmark uses one shared list of INTERACTION source windows, then writes
the input formats consumed by the existing baseline adapters:

- a seed CSV for ICGDiffusion and MADDPG,
- 14-feature trajectory windows for TimeGAN / TTS-GAN,
- 4-feature displacement windows for DiffSCTG.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

for candidate in [Path(__file__).resolve().parents[1] / "INTERACTION" / "INTERACTION", Path.cwd()]:
    if (candidate / "python" / "utils" / "dataset_reader.py").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
        break

from python.utils import dataset_reader

from .risk_metrics import VehicleState

GAN_FEATURE_NAMES = [
    "ego_x", "ego_y", "ego_vx", "ego_vy", "ego_yaw",
    "agent_x", "agent_y", "agent_vx", "agent_vy", "agent_yaw",
    "rel_x", "rel_y", "rel_vx", "rel_vy",
]


def _read_csv(path: Path) -> List[dict]:
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _write_csv(path: Path, rows: List[dict], fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"cannot write empty CSV: {path}")
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames or list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _selector_indices(config_path: Path, top_k: int) -> List[int]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    ranking = config.get("selector", {}).get("ranking", [])
    indices = [int(row["seed_index"]) for row in ranking[:top_k]]
    if len(indices) < top_k:
        raise RuntimeError(f"selector ranking has only {len(indices)} rows, requested {top_k}")
    return indices


def _state_at(track, timestamp_ms: int) -> VehicleState:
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


def _extract_gan_window(tracks: dict, ego_id: int, agent_id: int, start_time_ms: int, seq_len: int, dt: float) -> np.ndarray:
    features = []
    for step in range(seq_len):
        timestamp_ms = start_time_ms + int(round(step * dt * 1000.0))
        ego = _state_at(tracks[ego_id], timestamp_ms)
        agent = _state_at(tracks[agent_id], timestamp_ms)
        features.append([
            ego.x, ego.y, ego.vx, ego.vy, ego.psi_rad,
            agent.x, agent.y, agent.vx, agent.vy, agent.psi_rad,
            ego.x - agent.x, ego.y - agent.y, ego.vx - agent.vx, ego.vy - agent.vy,
        ])
    return np.asarray(features, dtype=np.float32)


def _extract_disp_window(tracks: dict, ego_id: int, agent_id: int, start_time_ms: int, seq_len: int, dt: float) -> np.ndarray:
    states = []
    for step in range(seq_len + 1):
        timestamp_ms = start_time_ms + int(round(step * dt * 1000.0))
        states.append((_state_at(tracks[ego_id], timestamp_ms), _state_at(tracks[agent_id], timestamp_ms)))
    rows = []
    for prev, cur in zip(states[:-1], states[1:]):
        ego_prev, agent_prev = prev
        ego_cur, agent_cur = cur
        rows.append([
            ego_cur.x - ego_prev.x,
            ego_cur.y - ego_prev.y,
            agent_cur.x - agent_prev.x,
            agent_cur.y - agent_prev.y,
        ])
    return np.asarray(rows, dtype=np.float32)


def _repeat_rows(rows: Iterable[dict], repeats: int) -> List[dict]:
    repeated = []
    for row in rows:
        for rollout in range(repeats):
            out = dict(row)
            out["matched_rollout"] = rollout
            repeated.append(out)
    return repeated


def build(args) -> None:
    source_seed_file = Path(args.source_seed_file)
    seed_rows = _read_csv(source_seed_file)
    selected_indices = _selector_indices(Path(args.selector_config), args.top_k)
    selected_rows = []
    for seed_index in selected_indices:
        row = dict(seed_rows[seed_index])
        row["original_seed_index"] = seed_index
        selected_rows.append(row)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_fieldnames = list(seed_rows[0].keys()) + ["original_seed_index"]
    matched_seed_path = output_dir / "matched_source_seeds.csv"
    _write_csv(matched_seed_path, selected_rows, seed_fieldnames)

    repeated_rows = _repeat_rows(selected_rows, args.rollouts_per_source)
    track_cache: Dict[str, dict] = {}
    gan_windows = []
    disp_windows = []
    gan_meta = []
    disp_meta = []

    for matched_index, row in enumerate(repeated_rows):
        track_file = row["track_file"]
        if track_file not in track_cache:
            track_cache[track_file] = dataset_reader.read_tracks(track_file)
        tracks = track_cache[track_file]
        ego_id = int(float(row["ego_id"]))
        agent_id = int(str(row["agent_ids"]).split()[0])
        start_time_ms = int(float(row["start_time_ms"]))
        gan_windows.append(_extract_gan_window(tracks, ego_id, agent_id, start_time_ms, args.seq_len, args.dt))
        disp_windows.append(_extract_disp_window(tracks, ego_id, agent_id, start_time_ms, args.seq_len, args.dt))

        base_meta = {
            "scenario": row["scenario"],
            "track_file": track_file,
            "ego_id": ego_id,
            "agent_id": agent_id,
            "start_time_ms": start_time_ms,
            "arrival_time_gap": row.get("arrival_time_gap", ""),
            "intersection_conflict_score": row.get("intersection_conflict_score", ""),
            "original_seed_index": row["original_seed_index"],
            "matched_source_index": matched_index // args.rollouts_per_source,
            "matched_rollout": row["matched_rollout"],
        }
        gan_meta.append(base_meta)

        ego0 = _state_at(tracks[ego_id], start_time_ms)
        agent0 = _state_at(tracks[agent_id], start_time_ms)
        disp_row = dict(base_meta)
        disp_row.update({
            "ego_x0": f"{ego0.x:.6f}",
            "ego_y0": f"{ego0.y:.6f}",
            "agent_x0": f"{agent0.x:.6f}",
            "agent_y0": f"{agent0.y:.6f}",
        })
        disp_meta.append(disp_row)

    gan_path = output_dir / "matched_windows_14.npz"
    disp_path = output_dir / "matched_windows_disp40.npz"
    np.savez_compressed(gan_path, windows=np.stack(gan_windows, axis=0), feature_names=GAN_FEATURE_NAMES)
    np.savez_compressed(disp_path, windows=np.stack(disp_windows, axis=0))
    _write_csv(gan_path.with_suffix(".csv"), gan_meta)
    _write_csv(disp_path.with_suffix(".csv"), disp_meta)

    manifest = {
        "source_seed_file": str(source_seed_file.resolve()),
        "selector_config": str(Path(args.selector_config).resolve()),
        "top_k": args.top_k,
        "rollouts_per_source": args.rollouts_per_source,
        "num_rollouts": len(repeated_rows),
        "selected_original_seed_indices": selected_indices,
        "matched_seed_file": str(matched_seed_path.resolve()),
        "gan_data_path": str(gan_path.resolve()),
        "diffusion_data_path": str(disp_path.resolve()),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build source-matched Round-5 benchmark inputs.")
    parser.add_argument("--source-seed-file", required=True)
    parser.add_argument("--selector-config", required=True)
    parser.add_argument("--output-dir", default="baseline_datasets/source_matched_round5")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--rollouts-per-source", type=int, default=5)
    parser.add_argument("--seq-len", type=int, default=40)
    parser.add_argument("--dt", type=float, default=0.1)
    args = parser.parse_args()
    build(args)


if __name__ == "__main__":
    main()
