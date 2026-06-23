"""
TimeGAN baseline adapter for intersection trajectory generation.

Adapts TimeGAN-pytorch-main to the intersection baseline dataset.
Produces unified all_generated_tracks.csv format for downstream comparison.
"""

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# Add TimeGAN to path
_timegan_root = Path(__file__).resolve().parents[1] / "TimeGAN-pytorch-main" / "TimeGAN-pytorch-main"
if str(_timegan_root) not in sys.path:
    sys.path.insert(0, str(_timegan_root))

FEATURE_NAMES = [
    "ego_x", "ego_y", "ego_vx", "ego_vy", "ego_yaw",
    "agent_x", "agent_y", "agent_vx", "agent_vy", "agent_yaw",
    "rel_x", "rel_y", "rel_vx", "rel_vy",
]
FEATURE_DIM = len(FEATURE_NAMES)


def _load_windows(npz_path: str) -> np.ndarray:
    return np.load(npz_path)["windows"]


def _normalize_for_timegan(data: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Normalize and convert to TimeGAN format (list of [T, F] arrays)."""
    N, T, F = data.shape
    flat = data.reshape(-1, F)
    mins = flat.min(axis=0)
    maxs = flat.max(axis=0)
    denom = np.where(maxs - mins < 1e-8, 1.0, maxs - mins)
    normed = (data - mins) / denom
    return [normed[i] for i in range(N)], mins, maxs


def _denormalize_list(samples: List[np.ndarray], mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    return np.stack([s * (maxs - mins) + mins for s in samples], axis=0)


def _build_time(time_data: List[np.ndarray]) -> Tuple[List[int], int]:
    times = [len(seq) for seq in time_data]
    return times, max(times) if times else 0


def _broadcast_states(
    seed_index: int,
    rollout_index: int,
    ego_id: int,
    agent_id: int,
    trajectory: np.ndarray,
    scenario: str,
    track_file: str,
    start_time_ms: int,
    dt: float = 0.1,
) -> List[dict]:
    rows = []
    ego_length, ego_width = 4.8, 1.9
    agent_length, agent_width = 4.5, 1.8
    for step in range(trajectory.shape[0]):
        timestamp_ms = start_time_ms + int(round(step * dt * 1000.0))
        frame_id = max(0, timestamp_ms // 100)
        feat = trajectory[step]
        rows.append({
            "seed_index": seed_index, "rollout_index": rollout_index,
            "source_track_file": track_file, "ego_id": ego_id, "scenario": scenario,
            "track_id": ego_id, "timestamp_ms": timestamp_ms, "frame_id": frame_id,
            "x": feat[0], "y": feat[1], "vx": feat[2], "vy": feat[3],
            "psi_rad": feat[4], "length": ego_length, "width": ego_width,
            "agent_type": "car",
        })
        rows.append({
            "seed_index": seed_index, "rollout_index": rollout_index,
            "source_track_file": track_file, "ego_id": ego_id, "scenario": scenario,
            "track_id": agent_id, "timestamp_ms": timestamp_ms, "frame_id": frame_id,
            "x": feat[5], "y": feat[6], "vx": feat[7], "vy": feat[8],
            "psi_rad": feat[9], "length": agent_length, "width": agent_width,
            "agent_type": "car",
        })
    return rows


def train_timegan(args):
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    windows = _load_windows(args.data_path)  # (N, T, F)

    # Convert to TimeGAN format: list of (T, F) arrays, save raw mins/maxs for later denorm
    mins = windows.min(axis=(0, 1))
    maxs = windows.max(axis=(0, 1))
    max_seq_len = windows.shape[1]
    ori_data = [windows[i] for i in range(windows.shape[0])]

    from lib.timegan import TimeGAN

    # Build a simple options namespace (bypass Options().parse() which reads sys.argv)
    class TimeGANOpt:
        pass
    opt = TimeGANOpt()
    opt.data_name = "intersection"
    opt.seq_len = max_seq_len
    opt.z_dim = args.z_dim
    opt.hidden_dim = args.hidden_dim
    opt.num_layer = args.num_layer
    opt.module = args.module
    opt.iteration = args.iterations
    opt.batch_size = args.batch_size
    opt.lr = 0.001
    opt.beta1 = 0.9
    opt.w_gamma = 1.0
    opt.w_g = 100.0
    opt.w_es = 0.1
    opt.w_e0 = 10.0
    opt.metric_iteration = 10
    opt.manualseed = 42
    opt.device = device
    opt.isTrain = True
    opt.outf = str(Path(args.output_dir))
    opt.name = "timegan_intersection"
    opt.resume = ""

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = TimeGAN(opt, ori_data)
    model.train()

    # Save normalization params
    np.savez(output_dir / "timegan_norm.npz", mins=mins, maxs=maxs)
    print(f"training complete")


def generate_timegan(args):
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    metadata_path = Path(args.data_path).with_suffix(".csv")
    if metadata_path.exists():
        with open(metadata_path, newline="", encoding="utf-8") as f:
            metadata = list(csv.DictReader(f))
    else:
        metadata = []

    # Load data for TimeGAN initialization (it needs ori_data to compute normalization)
    windows = _load_windows(args.data_path)
    max_seq_len = windows.shape[1]
    ori_data = [windows[i] for i in range(windows.shape[0])]

    from lib.timegan import TimeGAN

    # Path to saved model weights from training
    weights_dir = Path(args.output_dir) / "timegan_intersection" / "train" / "weights"
    if not weights_dir.exists():
        raise FileNotFoundError(f"Model weights not found at {weights_dir}. Run train first.")

    class TimeGANOpt:
        pass
    opt = TimeGANOpt()
    opt.data_name = "intersection"
    opt.seq_len = max_seq_len
    opt.z_dim = args.z_dim
    opt.hidden_dim = args.hidden_dim
    opt.num_layer = args.num_layer
    opt.module = args.module
    opt.iteration = args.iterations
    opt.batch_size = args.batch_size
    opt.lr = 0.001
    opt.beta1 = 0.9
    opt.w_gamma = 1.0
    opt.w_g = 100.0
    opt.metric_iteration = 10
    opt.manualseed = 42
    opt.device = device
    opt.isTrain = False
    opt.outf = str(Path(args.output_dir))
    opt.name = "timegan_intersection"
    opt.resume = str(weights_dir)

    # Create model with resume path to load trained weights
    model = TimeGAN(opt, ori_data)
    generated_data = model.generation(args.num_samples)  # list of [T, F], already denormalized
    # Apply physics clamping (same as DiffSCTG for fair comparison)
    from .physics_clamp import clamp_trajectory_physics
    generated_data = [clamp_trajectory_physics(g) for g in generated_data]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_tracks_path = output_dir / "all_generated_tracks.csv"
    fieldnames = [
        "seed_index", "rollout_index", "source_track_file", "ego_id", "scenario",
        "track_id", "timestamp_ms", "frame_id", "x", "y", "vx", "vy",
        "psi_rad", "length", "width", "agent_type",
    ]

    with open(all_tracks_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for idx in range(min(args.num_samples, len(generated_data), len(metadata))):
            meta = metadata[idx]
            traj = generated_data[idx]
            if traj.shape[0] > args.max_output_len:
                traj = traj[:args.max_output_len]
            rows = _broadcast_states(
                seed_index=idx, rollout_index=0,
                ego_id=int(float(meta["ego_id"])),
                agent_id=int(float(meta["agent_id"])),
                trajectory=traj,
                scenario=meta.get("scenario", ""),
                track_file=meta.get("track_file", ""),
                start_time_ms=int(float(meta["start_time_ms"])),
            )
            for row in rows:
                writer.writerow(row)

    print(f"generated {min(args.num_samples, len(generated_data))} samples")
    print(f"tracks={all_tracks_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="TimeGAN baseline for intersection trajectories")
    sub = parser.add_subparsers(dest="mode")

    train_p = sub.add_parser("train")
    train_p.add_argument("--data-path", required=True)
    train_p.add_argument("--output-dir", default="generated_tracks/timegan_baseline")
    train_p.add_argument("--z-dim", type=int, default=14)
    train_p.add_argument("--hidden-dim", type=int, default=24)
    train_p.add_argument("--num-layer", type=int, default=3)
    train_p.add_argument("--module", default="gru")
    train_p.add_argument("--iterations", type=int, default=30000)
    train_p.add_argument("--batch-size", type=int, default=128)
    train_p.add_argument("--cuda", action="store_true")

    gen_p = sub.add_parser("generate")
    gen_p.add_argument("--data-path", required=True)
    gen_p.add_argument("--norm-path", help="path to timegan_norm.npz (ignored, weights auto-loaded)")
    gen_p.add_argument("--output-dir", default="generated_tracks/timegan_baseline")
    gen_p.add_argument("--num-samples", type=int, default=100)
    gen_p.add_argument("--max-output-len", type=int, default=40)
    gen_p.add_argument("--z-dim", type=int, default=14)
    gen_p.add_argument("--hidden-dim", type=int, default=24)
    gen_p.add_argument("--num-layer", type=int, default=3)
    gen_p.add_argument("--module", default="gru")
    gen_p.add_argument("--iterations", type=int, default=30000)
    gen_p.add_argument("--batch-size", type=int, default=128)
    gen_p.add_argument("--cuda", action="store_true")

    args = parser.parse_args()
    if args.mode == "train":
        train_timegan(args)
    elif args.mode == "generate":
        generate_timegan(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
