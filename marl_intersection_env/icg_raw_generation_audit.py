"""Audit raw ICGDiffusion samples before post-processing.

The project AV metrics are computed after sampling-time guidance, optional
risk refinement, and physical reconstruction clamps. This script separates
those layers so a checkpoint can be checked for trajectory quality directly:

- real future anchor windows from INTERACTION seeds;
- raw diffusion samples without guidance;
- raw diffusion samples with ICG guidance;
- optional exported CSV trajectories after reconstruction/refinement.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch

from .icg_diffusion_adapter import (
    DT,
    ICGDiffusion,
    ICGDenoiser,
    ICG_CONTROL_PROFILES,
    _apply_control_profile,
    _build_samples,
    _condition_dim,
    _denormalize,
    _feature_dim,
    _future_start_xy,
    _select_samples_by_profile,
)


PERCENTILES = [0, 1, 5, 50, 95, 99, 100]
PERCENTILE_NAMES = ["min", "p1", "p5", "p50", "p95", "p99", "max"]


def _stats(values: Iterable[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return {name: math.nan for name in PERCENTILE_NAMES}
    qs = np.percentile(arr, PERCENTILES)
    return {name: float(value) for name, value in zip(PERCENTILE_NAMES, qs)}


def _add_row(rows: List[dict], source: str, metric: str, values: Iterable[float]) -> None:
    row = {"source": source, "metric": metric}
    row.update(_stats(values))
    rows.append(row)


def _motion_stats(source: str, disp_windows: List[np.ndarray], feature_dim: int, agent_slots: int, rows: List[dict]) -> None:
    if not disp_windows:
        return

    disp_norms = []
    speeds = []
    accel_from_speed = []
    for window in disp_windows:
        flat = window.reshape(-1, 1 + agent_slots, 2)
        disp_norms.extend(np.linalg.norm(flat, axis=2).reshape(-1).tolist())
        for slot in range(1 + agent_slots):
            slot_disp = window[:, 2 * slot:2 * slot + 2]
            slot_speed = np.linalg.norm(slot_disp, axis=1) / DT
            speeds.extend(slot_speed.tolist())
            if len(slot_speed) > 1:
                accel_from_speed.extend((np.abs(np.diff(slot_speed)) / DT).tolist())

    _add_row(rows, source, "step_displacement_m", disp_norms)
    _add_row(rows, source, "speed_mps", speeds)
    _add_row(rows, source, "accel_from_speed_mps2", accel_from_speed)


def _load_checkpoint(path: Path, device: str):
    checkpoint = torch.load(path, map_location=device)
    agent_slots = int(checkpoint["agent_slots"])
    seq_len = int(checkpoint["seq_len"])
    history_len = int(checkpoint["history_len"])
    future_len = seq_len - history_len
    feature_dim = _feature_dim(agent_slots)
    condition_dim = _condition_dim(agent_slots)

    model = ICGDenoiser(
        feature_dim=feature_dim,
        condition_dim=condition_dim,
        future_len=future_len,
        history_len=history_len,
        d_model=int(checkpoint["d_model"]),
        nhead=int(checkpoint["nhead"]),
        num_layers=int(checkpoint["num_layers"]),
        dropout=float(checkpoint["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    diffusion = ICGDiffusion(
        model=model,
        num_steps=int(checkpoint["num_steps"]),
        t_trunc=int(checkpoint["t_trunc"]),
        future_len=future_len,
        feature_dim=feature_dim,
        device=device,
    )
    return checkpoint, diffusion


def _generation_args(args, checkpoint) -> SimpleNamespace:
    gen_args = SimpleNamespace(
        control_profile=args.control_profile,
        profile_selector=args.profile_selector,
        num_seeds=args.num_seeds,
        rollouts_per_seed=args.rollouts,
        selected_seed_indices=None,
        target_risk=args.target_risk,
        selector_target_risk=0.8,
        selector_gap_target=0.48,
        selector_distance_target=0.28,
        selector_extreme_quota=0,
        selector_extreme_gap_target=0.38,
        selector_extreme_distance_target=0.245,
        selector_risk_weight=0.45,
        selector_realism_weight=0.35,
        selector_control_weight=0.20,
        risk_guidance=0.25,
        conflict_guidance=0.20,
        support_guidance=0.08,
        realism_guidance=0.05,
        guidance_lr=0.03,
        no_guidance=False,
        no_risk_refine=False,
        risk_refine_offset=0.0,
        risk_refine_min_step=4,
        risk_refine_max_step=18,
        risk_refine_blend=0.92,
        risk_refine_max_speed=15.0,
        risk_refine_max_accel=3.0,
        risk_refine_max_decel=6.0,
        risk_refine_post_mode="track_ego",
    )
    _apply_control_profile(gen_args)
    return gen_args


def _select_audit_samples(args, checkpoint) -> tuple:
    agent_slots = int(checkpoint["agent_slots"])
    seq_len = int(checkpoint["seq_len"])
    history_len = int(checkpoint["history_len"])
    gen_args = _generation_args(args, checkpoint)
    samples = _build_samples(
        seed_file=args.seed_file,
        max_seeds=args.max_seeds,
        seq_len=seq_len,
        agent_slots=agent_slots,
        stride_count=0,
        target_risk=args.target_risk,
    )
    selector_ranking = []
    if gen_args.profile_selector == "auto" and gen_args.control_profile != "custom":
        samples, selector_ranking = _select_samples_by_profile(samples, gen_args, history_len)
    return samples[:args.num_seeds], selector_ranking, gen_args


def _audit_raw_samples(args, checkpoint, diffusion, device: str) -> tuple:
    agent_slots = int(checkpoint["agent_slots"])
    history_len = int(checkpoint["history_len"])
    feature_dim = _feature_dim(agent_slots)

    mins = checkpoint["mins"].astype(np.float32)
    maxs = checkpoint["maxs"].astype(np.float32)
    cond_mean = checkpoint["condition_mean"].astype(np.float32)
    cond_std = checkpoint["condition_std"].astype(np.float32)
    scale = np.where(maxs - mins < 1e-8, 1.0, maxs - mins).astype(np.float32)

    samples, selector_ranking, gen_args = _select_audit_samples(args, checkpoint)

    real_future = []
    raw_no_guidance = []
    raw_guided = []
    outside_no_guidance = []
    outside_guided = []
    mse_no_guidance = []
    mse_guided = []

    for sample in samples:
        window_norm = ((sample.window - mins) / scale).astype(np.float32)
        history_np = window_norm[:history_len]
        anchor_np = window_norm[history_len:]
        condition_np = ((sample.condition - cond_mean) / cond_std).astype(np.float32)

        hist_disp = _denormalize(history_np, mins, maxs)
        future_start_xy, _ = _future_start_xy(sample.start_xy, hist_disp, agent_slots)
        conflict = sample.conflict_point or (math.nan, math.nan)

        history = torch.tensor(history_np, dtype=torch.float32, device=device).unsqueeze(0)
        anchor = torch.tensor(anchor_np, dtype=torch.float32, device=device).unsqueeze(0)
        condition = torch.tensor(condition_np, dtype=torch.float32, device=device).unsqueeze(0)

        guidance = {
            "enabled": True,
            "risk_strength": gen_args.risk_guidance,
            "conflict_strength": gen_args.conflict_guidance,
            "support_strength": gen_args.support_guidance,
            "realism_strength": gen_args.realism_guidance,
            "lr": gen_args.guidance_lr,
            "mins": torch.tensor(mins, dtype=torch.float32, device=device),
            "maxs": torch.tensor(maxs, dtype=torch.float32, device=device),
            "starts": torch.tensor(future_start_xy, dtype=torch.float32, device=device).unsqueeze(0),
            "conflict": torch.tensor(conflict, dtype=torch.float32, device=device).unsqueeze(0),
            "agent_slots": agent_slots,
        }

        anchor_denorm = _denormalize(anchor_np, mins, maxs)
        real_future.append(anchor_denorm)
        for _ in range(args.rollouts):
            sampled_no = diffusion.sample(history, condition, anchor=anchor, guidance={"enabled": False}).squeeze(0).cpu().numpy()
            sampled_guided = diffusion.sample(history, condition, anchor=anchor, guidance=guidance).squeeze(0).cpu().numpy()

            outside_no_guidance.append(float(np.mean((sampled_no < 0.0) | (sampled_no > 1.0))))
            outside_guided.append(float(np.mean((sampled_guided < 0.0) | (sampled_guided > 1.0))))

            denorm_no = _denormalize(sampled_no, mins, maxs)
            denorm_guided = _denormalize(sampled_guided, mins, maxs)
            raw_no_guidance.append(denorm_no)
            raw_guided.append(denorm_guided)
            mse_no_guidance.append(float(np.mean((denorm_no - anchor_denorm) ** 2)))
            mse_guided.append(float(np.mean((denorm_guided - anchor_denorm) ** 2)))

    rows = []
    _motion_stats("real_future_anchor", real_future, feature_dim, agent_slots, rows)
    _motion_stats("raw_diffusion_no_guidance", raw_no_guidance, feature_dim, agent_slots, rows)
    _motion_stats("raw_diffusion_guided", raw_guided, feature_dim, agent_slots, rows)
    _add_row(rows, "raw_diffusion_no_guidance", "norm_fraction_outside_0_1", outside_no_guidance)
    _add_row(rows, "raw_diffusion_guided", "norm_fraction_outside_0_1", outside_guided)
    _add_row(rows, "raw_diffusion_no_guidance", "mse_to_real_future_m2", mse_no_guidance)
    _add_row(rows, "raw_diffusion_guided", "mse_to_real_future_m2", mse_guided)

    metadata = {
        "selected_seed_indices": [sample.seed_index for sample in samples],
        "selector_ranking_head": selector_ranking[: max(args.num_seeds, 10)],
        "guidance": {
            "risk_guidance": gen_args.risk_guidance,
            "conflict_guidance": gen_args.conflict_guidance,
            "support_guidance": gen_args.support_guidance,
            "realism_guidance": gen_args.realism_guidance,
            "guidance_lr": gen_args.guidance_lr,
        },
        "normalization": {
            "mins": mins.tolist(),
            "maxs": maxs.tolist(),
        },
    }
    return rows, metadata


def _audit_exported_csv(generated_dir: Optional[str]) -> List[dict]:
    if not generated_dir:
        return []
    path = Path(generated_dir) / "all_generated_tracks.csv"
    if not path.exists():
        raise FileNotFoundError(path)

    groups = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = (int(row["seed_index"]), int(row["rollout_index"]), int(row["track_id"]))
            groups[key].append(row)

    speeds = []
    accelerations = []
    jerks = []
    step_displacements = []
    for group in groups.values():
        group.sort(key=lambda row: int(float(row["timestamp_ms"])))
        xy = np.asarray([[float(row["x"]), float(row["y"])] for row in group], dtype=float)
        vv = np.asarray([[float(row["vx"]), float(row["vy"])] for row in group], dtype=float)
        speed = np.linalg.norm(vv, axis=1)
        speeds.extend(speed.tolist())
        if len(xy) > 1:
            step_displacements.extend(np.linalg.norm(np.diff(xy, axis=0), axis=1).tolist())
            accel = np.linalg.norm(np.diff(vv, axis=0), axis=1) / DT
            accelerations.extend(accel.tolist())
            if len(accel) > 1:
                jerks.extend((np.abs(np.diff(accel)) / DT).tolist())

    rows = []
    _add_row(rows, "exported_csv_after_reconstruction", "speed_mps", speeds)
    _add_row(rows, "exported_csv_after_reconstruction", "accel_vector_mps2", accelerations)
    _add_row(rows, "exported_csv_after_reconstruction", "jerk_from_accel_mps3", jerks)
    _add_row(rows, "exported_csv_after_reconstruction", "step_displacement_m", step_displacements)
    return rows


def audit(args) -> None:
    if args.random_seed is not None:
        torch.manual_seed(args.random_seed)
        np.random.seed(args.random_seed)
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"

    checkpoint_path = Path(args.load_model)
    checkpoint, diffusion = _load_checkpoint(checkpoint_path, device)
    rows, metadata = _audit_raw_samples(args, checkpoint, diffusion, device)
    rows.extend(_audit_exported_csv(args.generated_dir))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "icg_raw_generation_audit.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        fieldnames = ["source", "metric", *PERCENTILE_NAMES]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    model_card_path = checkpoint_path.parent / "model_card.json"
    model_card = None
    if model_card_path.exists():
        with open(model_card_path, encoding="utf-8") as file:
            model_card = json.load(file)

    json_path = output_dir / "icg_raw_generation_audit.json"
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump({
            "load_model": str(checkpoint_path),
            "generated_dir": args.generated_dir,
            "device": device,
            "control_profile": args.control_profile,
            "profile_selector": args.profile_selector,
            "num_audit_seeds": args.num_seeds,
            "rollouts_per_seed": args.rollouts,
            "checkpoint": {
                "agent_slots": int(checkpoint["agent_slots"]),
                "seq_len": int(checkpoint["seq_len"]),
                "history_len": int(checkpoint["history_len"]),
                "num_steps": int(checkpoint["num_steps"]),
                "t_trunc": int(checkpoint["t_trunc"]),
                "best_loss": float(checkpoint["best_loss"]),
            },
            "model_card": model_card,
            "metadata": metadata,
            "metrics": rows,
        }, file, indent=2)

    print(f"audit_csv={csv_path.resolve()}")
    print(f"audit_json={json_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit raw ICGDiffusion generation quality before post-processing.")
    parser.add_argument("--seed-file", default="maddpg_intersection_seeds.csv")
    parser.add_argument("--load-model", default="generated_tracks/icg_diffusion_tune/icg_diffusion_model.pt")
    parser.add_argument("--generated-dir", default=None,
                        help="Optional generated track directory to compare after reconstruction/refinement.")
    parser.add_argument("--output-dir", default="generated_tracks/icg_raw_generation_audit")
    parser.add_argument("--max-seeds", type=int, default=200)
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--rollouts", type=int, default=20)
    parser.add_argument("--control-profile", choices=["custom"] + sorted(ICG_CONTROL_PROFILES), default="balanced")
    parser.add_argument("--profile-selector", choices=["auto", "off"], default="auto")
    parser.add_argument("--target-risk", type=float, default=None)
    parser.add_argument("--random-seed", type=int, default=20260607)
    parser.add_argument("--cuda", action="store_true")
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
