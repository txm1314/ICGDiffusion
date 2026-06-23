"""
ICGDiffusion: Intersection Conflict-Graph Guided Diffusion.

This is the project-specific diffusion model, separate from the DiffSCTG
baseline adapter. The model is designed around unsignalized intersection
risk mechanisms:

  - real INTERACTION seeds anchor the generation process;
  - conflict point, arrival gap, and conflict score condition the denoiser;
  - fixed multi-vehicle slots model primary and supporting vehicles;
  - optional sampling-time guidance nudges generated agents toward risky
    conflict-point interactions while a realism term keeps them near the
    anchored real trajectory.

The output is compatible with existing downstream scripts:

  generated_tracks/icg_diffusion/all_generated_tracks.csv

By default only generated non-ego agents are exported. This matches the
counterfactual AV-test interpretation: ego is replayed or controlled by the
system under test, while generated agents are replayed as hazards.
"""

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

for candidate in [Path(__file__).resolve().parents[1] / "INTERACTION" / "INTERACTION", Path.cwd()]:
    if (candidate / "python" / "utils" / "dataset_reader.py").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
        break

from python.utils import dataset_reader

from .risk_metrics import VehicleState, euclidean_distance, relative_heading_cosine
from .seed_extractor import DangerSeed, load_seeds_csv


DT = 0.1
MAX_SPEED = 15.0
MAX_ACCEL = 3.0
MAX_DECEL = 6.0
MAX_DV_ACCEL = MAX_ACCEL * DT
MAX_DV_DECEL = MAX_DECEL * DT


ICG_CONTROL_PROFILES = {
    "realistic": {
        "description": "Favor real-seed anchoring and moderate risk for controllable naturalistic hazards.",
        "num_seeds": 4,
        "rollouts_per_seed": 25,
        "selector_target_risk": 0.62,
        "selector_gap_target": 0.55,
        "selector_distance_target": 0.30,
        "selector_extreme_quota": 0,
        "selector_extreme_gap_target": 0.38,
        "selector_extreme_distance_target": 0.245,
        "selector_risk_weight": 0.25,
        "selector_realism_weight": 0.35,
        "selector_control_weight": 0.40,
        "risk_guidance": 0.35,
        "conflict_guidance": 0.25,
        "support_guidance": 0.10,
        "realism_guidance": 0.10,
        "guidance_lr": 0.03,
        "risk_refine_offset": -0.25,
        "risk_refine_min_step": 3,
        "risk_refine_max_step": 12,
        "risk_refine_blend": 0.85,
        "risk_refine_max_speed": 12.0,
        "risk_refine_max_accel": 3.5,
        "risk_refine_max_decel": 6.0,
        "risk_refine_post_mode": "nominal",
    },
    "balanced": {
        "description": "High danger while preserving low final deviation in closed-loop validation.",
        "num_seeds": 5,
        "rollouts_per_seed": 20,
        "selector_target_risk": 0.68,
        "selector_gap_target": 0.48,
        "selector_distance_target": 0.29,
        "selector_extreme_quota": 1,
        "selector_extreme_gap_target": 0.38,
        "selector_extreme_distance_target": 0.245,
        "selector_risk_weight": 0.30,
        "selector_realism_weight": 0.25,
        "selector_control_weight": 0.45,
        "risk_guidance": 0.65,
        "conflict_guidance": 0.45,
        "support_guidance": 0.12,
        "realism_guidance": 0.01,
        "guidance_lr": 0.06,
        "risk_refine_offset": -0.40,
        "risk_refine_min_step": 1,
        "risk_refine_max_step": 5,
        "risk_refine_blend": 1.0,
        "risk_refine_max_speed": 18.0,
        "risk_refine_max_accel": 10.0,
        "risk_refine_max_decel": 8.0,
        "risk_refine_post_mode": "coast",
    },
    "attack": {
        "description": "Maximum AV-in-the-loop stress testing with aggressive early intercepts.",
        "num_seeds": 5,
        "rollouts_per_seed": 20,
        "selector_target_risk": 1.00,
        "selector_gap_target": 0.28,
        "selector_distance_target": 0.20,
        "selector_extreme_quota": 2,
        "selector_extreme_gap_target": 0.34,
        "selector_extreme_distance_target": 0.19,
        "selector_risk_weight": 0.75,
        "selector_realism_weight": 0.05,
        "selector_control_weight": 0.20,
        "risk_guidance": 0.70,
        "conflict_guidance": 0.50,
        "support_guidance": 0.12,
        "realism_guidance": 0.005,
        "guidance_lr": 0.06,
        "risk_refine_offset": -0.40,
        "risk_refine_min_step": 1,
        "risk_refine_max_step": 5,
        "risk_refine_blend": 1.0,
        "risk_refine_max_speed": 18.0,
        "risk_refine_max_accel": 10.0,
        "risk_refine_max_decel": 8.0,
        "risk_refine_post_mode": "coast",
    },
}


def _condition_dim(agent_slots: int) -> int:
    pair_count = max(0, agent_slots * (agent_slots - 1) // 2)
    return 4 + agent_slots * 6 + pair_count * 2


def _feature_dim(agent_slots: int) -> int:
    return (1 + agent_slots) * 2


@dataclass
class ICGSample:
    window: np.ndarray
    condition: np.ndarray
    slot_ids: List[int]
    slot_active: List[int]
    start_xy: np.ndarray
    start_time_ms: int
    scenario: str
    track_file: str
    ego_id: int
    conflict_point: Optional[Tuple[float, float]]
    seed_index: int


def _parse_int_list(value: Optional[str]) -> Optional[List[int]]:
    if value is None or str(value).strip() == "":
        return None
    result = []
    for item in str(value).replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        result.append(int(item))
    return result


def _apply_control_profile(args) -> None:
    profile_name = getattr(args, "control_profile", "custom")
    if profile_name in (None, "custom"):
        return
    profile = ICG_CONTROL_PROFILES[profile_name]
    for key, value in profile.items():
        if key == "description":
            continue
        setattr(args, key, value)


def _apply_ablation_mode(args) -> None:
    mode = getattr(args, "ablation_mode", "full")
    if mode == "full":
        return
    if mode == "no_guidance":
        args.no_guidance = True
    elif mode == "no_risk_refine":
        args.no_risk_refine = True
    elif mode == "no_support_guidance":
        args.support_guidance = 0.0
    elif mode == "no_conflict_graph":
        args.conflict_guidance = 0.0
        args.support_guidance = 0.0
    elif mode == "no_profile_selector":
        args.profile_selector = "off"
    else:
        raise ValueError(f"unsupported ablation mode: {mode}")


def _slot_feature_start(agent_slot: int) -> int:
    return 4 + agent_slot * 6


def _sample_motion_realism(sample: ICGSample, max_speed_hint: float = MAX_SPEED) -> float:
    speeds = []
    accels = []
    for slot, active in enumerate(sample.slot_active, start=1):
        if not active:
            continue
        disp = sample.window[:, 2 * slot:2 * slot + 2]
        slot_speeds = np.linalg.norm(disp / DT, axis=1)
        speeds.extend(slot_speeds.tolist())
        if len(slot_speeds) > 1:
            accels.extend((np.abs(np.diff(slot_speeds)) / DT).tolist())
    if not speeds:
        return 0.0
    speed_mean = float(np.mean(speeds))
    speed_max = float(np.max(speeds))
    accel_mean = float(np.mean(accels)) if accels else 0.0
    speed_score = 1.0 - min(speed_mean / max(max_speed_hint, 1e-6), 1.0)
    overspeed_score = 1.0 - min(max(0.0, speed_max - max_speed_hint) / max(max_speed_hint, 1e-6), 1.0)
    accel_score = 1.0 - min(accel_mean / 6.0, 1.0)
    return float(np.clip(0.45 * speed_score + 0.25 * overspeed_score + 0.30 * accel_score, 0.0, 1.0))


def _asymmetric_target_score(value: float, target: float, low_power: float = 2.0) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    target = float(np.clip(target, 1e-6, 1.0))
    if value < target:
        return float(np.clip((value / target) ** low_power, 0.0, 1.0))
    return float(np.clip(1.0 - (value - target) / max(1.0 - target, 1e-6), 0.0, 1.0))


def _refinement_proxy_scores(
    sample: ICGSample,
    args,
    history_len: int,
    track_cache: Dict[str, dict],
) -> dict:
    if args.no_risk_refine or not sample.slot_ids or sample.slot_ids[0] < 0:
        return {"refine_proxy_min_distance": math.inf, "refine_proxy_risk": 0.0}
    if sample.track_file not in track_cache:
        track_cache[sample.track_file] = dataset_reader.read_tracks(sample.track_file)
    tracks = track_cache[sample.track_file]
    ego_track = tracks.get(sample.ego_id)
    primary_track_id = sample.slot_ids[0]
    if ego_track is None or primary_track_id not in tracks:
        return {"refine_proxy_min_distance": math.inf, "refine_proxy_risk": 0.0}

    hist_disp = sample.window[:history_len]
    future_start_xy, previous_v = _future_start_xy(sample.start_xy, hist_disp, max(1, len(sample.slot_ids)))
    slot = 1
    slot_disp = sample.window[history_len:, 2 * slot:2 * slot + 2]
    first_timestamp_ms = sample.start_time_ms + int(round((history_len + 1) * DT * 1000.0))
    rows = _risk_refined_states(
        nominal_disp=slot_disp,
        start_xy=future_start_xy[slot],
        previous_v=previous_v[slot],
        slot_id=primary_track_id,
        slot_track=tracks.get(primary_track_id),
        first_timestamp_ms=first_timestamp_ms,
        ego_track=ego_track,
        lateral_offset=args.risk_refine_offset,
        min_step=args.risk_refine_min_step,
        max_step=args.risk_refine_max_step,
        blend=args.risk_refine_blend,
        max_speed=args.risk_refine_max_speed,
        max_accel=args.risk_refine_max_accel,
        max_decel=args.risk_refine_max_decel,
        post_mode=args.risk_refine_post_mode,
    )
    distances = []
    for row in rows:
        ego = _state_at(ego_track, int(row["timestamp_ms"]), max_error_ms=200)
        if ego is None:
            continue
        distances.append(math.hypot(float(row["x"]) - ego.x, float(row["y"]) - ego.y))
    min_distance = min(distances) if distances else math.inf
    proxy_risk = 1.0 - min(min_distance / 2.5, 1.0) if math.isfinite(min_distance) else 0.0
    return {
        "refine_proxy_min_distance": float(min_distance) if math.isfinite(min_distance) else math.inf,
        "refine_proxy_risk": float(np.clip(proxy_risk, 0.0, 1.0)),
    }


def _profile_selector_scores(
    sample: ICGSample,
    args,
    history_len: int,
    track_cache: Dict[str, dict],
) -> dict:
    condition = sample.condition
    score_norm = float(np.clip(condition[0], 0.0, 1.5))
    arrival_gap_norm = float(np.clip(condition[1], 0.0, 1.0))
    same_frame_norm = float(np.clip(condition[2], 0.0, 1.0))
    target_risk_norm = float(np.clip(condition[3], 0.0, 1.5))

    primary_start = _slot_feature_start(0)
    primary_active = float(condition[primary_start])
    primary_ego_dist = float(np.clip(condition[primary_start + 1], 0.0, 1.0))
    primary_conflict_dist = float(np.clip(condition[primary_start + 2], 0.0, 1.0))
    primary_eta = float(np.clip(condition[primary_start + 3], 0.0, 1.0))
    heading_conflict = 0.5 * (1.0 - float(np.clip(condition[primary_start + 4], -1.0, 1.0)))

    support_active = 0.0
    support_count = max(0, (len(condition) - 4) // 6 - 1)
    if support_count > 0:
        active_values = []
        for support_slot in range(1, support_count + 1):
            start = _slot_feature_start(support_slot)
            if start < len(condition):
                active_values.append(float(condition[start]))
        support_active = float(np.mean(active_values)) if active_values else 0.0

    base_risk_score = (
        0.24 * min(score_norm, 1.0)
        + 0.16 * (1.0 - arrival_gap_norm)
        + 0.16 * (1.0 - same_frame_norm)
        + 0.16 * (1.0 - primary_ego_dist)
        + 0.12 * (1.0 - primary_conflict_dist)
        + 0.08 * (1.0 - primary_eta)
        + 0.04 * heading_conflict
        + 0.04 * support_active
    )
    base_risk_score *= primary_active
    proxy = _refinement_proxy_scores(sample, args, history_len, track_cache)
    risk_score = 0.70 * base_risk_score + 0.30 * proxy["refine_proxy_risk"]
    realism_score = _sample_motion_realism(sample, max_speed_hint=float(args.risk_refine_max_speed))
    target = float(args.selector_target_risk)
    risk_control = 1.0 - min(abs(risk_score - target) / max(target, 1.0 - target, 1e-6), 1.0)
    gap_target = float(args.selector_gap_target)
    distance_target = float(args.selector_distance_target)
    gap_control = _asymmetric_target_score(arrival_gap_norm, gap_target, low_power=1.5)
    distance_control = _asymmetric_target_score(same_frame_norm, distance_target, low_power=2.5)
    control_score = 0.25 * risk_control + 0.35 * gap_control + 0.40 * distance_control
    extreme_gap = 1.0 - min(abs(arrival_gap_norm - float(args.selector_extreme_gap_target)) / 0.35, 1.0)
    extreme_distance = 1.0 - min(abs(same_frame_norm - float(args.selector_extreme_distance_target)) / 0.25, 1.0)
    extreme_score = (
        0.35 * base_risk_score
        + 0.30 * extreme_gap
        + 0.25 * extreme_distance
        + 0.10 * proxy["refine_proxy_risk"]
    )

    total = (
        float(args.selector_risk_weight) * risk_score
        + float(args.selector_realism_weight) * realism_score
        + float(args.selector_control_weight) * control_score
    )
    return {
        "seed_index": sample.seed_index,
        "risk_score": float(np.clip(risk_score, 0.0, 1.0)),
        "base_risk_score": float(np.clip(base_risk_score, 0.0, 1.0)),
        "realism_score": realism_score,
        "control_score": float(np.clip(control_score, 0.0, 1.0)),
        "total_score": float(total),
        "condition_risk": target_risk_norm,
        "gap_norm": arrival_gap_norm,
        "same_frame_distance_norm": same_frame_norm,
        "gap_control": gap_control,
        "distance_control": distance_control,
        "extreme_score": float(np.clip(extreme_score, 0.0, 1.0)),
        "extreme_gap_control": float(np.clip(extreme_gap, 0.0, 1.0)),
        "extreme_distance_control": float(np.clip(extreme_distance, 0.0, 1.0)),
        **proxy,
    }


def _select_samples_by_profile(samples: List[ICGSample], args, history_len: int) -> Tuple[List[ICGSample], List[dict]]:
    scored = []
    track_cache: Dict[str, dict] = {}
    for order, sample in enumerate(samples):
        row = _profile_selector_scores(sample, args, history_len, track_cache)
        row["source_order"] = order
        scored.append((row, sample))
    scored.sort(key=lambda item: (-item[0]["total_score"], item[0]["source_order"]))
    quota = max(0, min(int(args.selector_extreme_quota), int(args.num_seeds)))
    primary_count = max(0, int(args.num_seeds) - quota)
    selected_pairs = scored[:primary_count]
    selected_orders = {row["source_order"] for row, _ in selected_pairs}
    if quota > 0:
        extreme_candidates = [item for item in scored if item[0]["source_order"] not in selected_orders]
        extreme_candidates.sort(key=lambda item: (-item[0]["extreme_score"], item[0]["source_order"]))
        selected_pairs.extend(extreme_candidates[:quota])
    selected = [sample for _, sample in selected_pairs]
    selected_order_set = {row["source_order"] for row, _ in selected_pairs}
    ranking = [row for row, _ in scored[:max(args.num_seeds, min(len(scored), 20))]]
    for row in ranking:
        row["selected"] = int(row["source_order"] in selected_order_set)
    return selected, ranking


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=device) / max(half, 1))
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ICGDenoiser(nn.Module):
    """Transformer denoiser conditioned on an intersection conflict graph vector."""

    def __init__(
        self,
        feature_dim: int,
        condition_dim: int,
        future_len: int,
        history_len: int,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 3,
        time_emb_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.future_len = int(future_len)
        self.history_len = int(history_len)
        total_len = self.history_len + self.future_len

        self.time_emb = SinusoidalEmbedding(time_emb_dim)
        self.feature_proj = nn.Linear(feature_dim, d_model)
        self.time_proj = nn.Linear(time_emb_dim, d_model)
        self.condition_proj = nn.Sequential(
            nn.Linear(condition_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, total_len, d_model))
        self.segment_embed = nn.Parameter(torch.zeros(1, 2, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, feature_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, history: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        history_tokens = self.feature_proj(history)
        future_tokens = self.feature_proj(x_t)

        time_tokens = self.time_proj(self.time_emb(t)).unsqueeze(1)
        future_tokens = future_tokens + time_tokens

        tokens = torch.cat([history_tokens, future_tokens], dim=1)
        cond_tokens = self.condition_proj(condition).unsqueeze(1)
        tokens = tokens + cond_tokens
        tokens = tokens + self.pos_embed[:, :tokens.shape[1], :]
        tokens[:, :self.history_len, :] = tokens[:, :self.history_len, :] + self.segment_embed[:, 0:1, :]
        tokens[:, self.history_len:, :] = tokens[:, self.history_len:, :] + self.segment_embed[:, 1:2, :]

        encoded = self.encoder(tokens)
        return self.output_proj(encoded[:, self.history_len:, :])


class ICGDiffusion:
    def __init__(
        self,
        model: ICGDenoiser,
        num_steps: int,
        t_trunc: int,
        future_len: int,
        feature_dim: int,
        device: str = "cpu",
    ):
        self.model = model
        self.num_steps = int(num_steps)
        self.t_trunc = min(int(t_trunc), self.num_steps)
        self.future_len = int(future_len)
        self.feature_dim = int(feature_dim)
        self.device = device
        self.betas = torch.linspace(1e-4, 0.02, self.num_steps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    @staticmethod
    def _extract(arr: torch.Tensor, t: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
        out = arr[t]
        while out.dim() < len(shape):
            out = out.unsqueeze(-1)
        return out

    def training_loss(self, batch: torch.Tensor, condition: torch.Tensor, history_len: int) -> torch.Tensor:
        history = batch[:, :history_len, :]
        anchor = batch[:, history_len:, :]
        batch_size = anchor.shape[0]
        t = torch.randint(0, self.t_trunc, (batch_size,), device=self.device)
        noise = torch.randn_like(anchor)
        alpha_cum = self._extract(self.alphas_cumprod, t, anchor.shape)
        x_t = torch.sqrt(alpha_cum) * anchor + torch.sqrt(1.0 - alpha_cum) * noise
        noise_pred = self.model(x_t, t, history, condition)
        return F.mse_loss(noise_pred, noise)

    @torch.no_grad()
    def sample(
        self,
        history: torch.Tensor,
        condition: torch.Tensor,
        anchor: Optional[torch.Tensor] = None,
        guidance: Optional[dict] = None,
    ) -> torch.Tensor:
        self.model.eval()
        batch_size = history.shape[0]
        start_idx = self.t_trunc - 1
        if anchor is not None and self.t_trunc > 0:
            alpha_cum = self.alphas_cumprod[start_idx]
            noise = torch.randn(batch_size, self.future_len, self.feature_dim, device=self.device)
            x = torch.sqrt(alpha_cum) * anchor + torch.sqrt(1.0 - alpha_cum) * noise
        else:
            start_idx = self.num_steps - 1
            x = torch.randn(batch_size, self.future_len, self.feature_dim, device=self.device)

        for step in reversed(range(start_idx + 1)):
            t = torch.full((batch_size,), step, device=self.device, dtype=torch.long)
            beta = self._extract(self.betas, t, x.shape)
            alpha = self._extract(self.alphas, t, x.shape)
            alpha_cum = self._extract(self.alphas_cumprod, t, x.shape)
            noise_pred = self.model(x, t, history, condition)
            mean = (x - beta / torch.sqrt(1.0 - alpha_cum) * noise_pred) / torch.sqrt(alpha)
            if step > 0:
                x = mean + torch.sqrt(beta) * torch.randn_like(x)
            else:
                x = mean
            if guidance and guidance.get("enabled", False):
                x = self._guided_step(x, anchor, guidance)
        return x

    def _guided_step(self, x: torch.Tensor, anchor: Optional[torch.Tensor], guidance: dict) -> torch.Tensor:
        risk_strength = float(guidance.get("risk_strength", 0.0))
        conflict_strength = float(guidance.get("conflict_strength", 0.0))
        support_strength = float(guidance.get("support_strength", 0.0))
        realism_strength = float(guidance.get("realism_strength", 0.0))
        lr = float(guidance.get("lr", 0.03))
        if risk_strength <= 0.0 and conflict_strength <= 0.0 and support_strength <= 0.0:
            return x

        with torch.enable_grad():
            x_var = x.detach().requires_grad_(True)
            mins = guidance["mins"]
            maxs = guidance["maxs"]
            starts = guidance["starts"]
            conflict = guidance["conflict"]
            agent_slots = int(guidance["agent_slots"])
            scale = torch.clamp(maxs - mins, min=1e-6)
            disp = x_var * scale + mins

            slot_positions = []
            for slot in range(1 + agent_slots):
                dxdy = disp[:, :, 2 * slot:2 * slot + 2]
                pos = starts[:, slot:slot + 1, :] + torch.cumsum(dxdy, dim=1)
                slot_positions.append(pos)
            ego_pos = slot_positions[0]

            primary_pos = slot_positions[1]
            ego_primary_dist = torch.linalg.norm(primary_pos - ego_pos, dim=-1)
            risk_loss = torch.min(ego_primary_dist, dim=1).values.mean()

            conflict_loss = torch.tensor(0.0, device=x.device)
            if torch.isfinite(conflict).all():
                primary_conflict_dist = torch.linalg.norm(primary_pos - conflict[:, None, :], dim=-1)
                ego_conflict_dist = torch.linalg.norm(ego_pos - conflict[:, None, :], dim=-1)
                conflict_loss = (
                    torch.min(primary_conflict_dist, dim=1).values.mean()
                    + 0.35 * torch.min(ego_conflict_dist, dim=1).values.mean()
                )

            support_loss = torch.tensor(0.0, device=x.device)
            if agent_slots > 1 and support_strength > 0.0:
                support_terms = []
                for slot in range(2, 1 + agent_slots):
                    support_pos = slot_positions[slot]
                    d_to_ego = torch.linalg.norm(support_pos - ego_pos, dim=-1)
                    d_to_primary = torch.linalg.norm(support_pos - primary_pos, dim=-1)
                    support_terms.append(0.5 * torch.min(d_to_ego, dim=1).values + 0.5 * torch.min(d_to_primary, dim=1).values)
                if support_terms:
                    support_loss = torch.stack(support_terms, dim=0).mean()

            realism_loss = torch.tensor(0.0, device=x.device)
            if anchor is not None and realism_strength > 0.0:
                realism_loss = F.mse_loss(x_var, anchor)

            loss = (
                risk_strength * risk_loss
                + conflict_strength * conflict_loss
                + support_strength * support_loss
                + realism_strength * realism_loss
            )
            grad = torch.autograd.grad(loss, x_var)[0]
            guided = x - lr * grad
        return torch.clamp(guided.detach(), -0.25, 1.25)


def _safe_float(value, default: float = math.nan) -> float:
    if value is None or value == "":
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _state_at(track, timestamp_ms: int, max_error_ms: int = 100) -> Optional[VehicleState]:
    if timestamp_ms in track.motion_states:
        actual_time = timestamp_ms
    else:
        if not track.motion_states:
            return None
        actual_time = min(track.motion_states, key=lambda t: abs(t - timestamp_ms))
        if abs(actual_time - timestamp_ms) > max_error_ms:
            return None
    motion = track.motion_states[actual_time]
    return VehicleState(
        track_id=track.track_id,
        timestamp_ms=actual_time,
        x=motion.x,
        y=motion.y,
        vx=motion.vx,
        vy=motion.vy,
        psi_rad=motion.psi_rad,
        length=track.length,
        width=track.width,
        agent_type=track.agent_type,
    )


def _slot_available(tracks: dict, track_id: int, start_time_ms: int, seq_len: int, dt: float = DT) -> bool:
    if track_id not in tracks:
        return False
    first = _state_at(tracks[track_id], start_time_ms)
    last = _state_at(tracks[track_id], start_time_ms + int(round(seq_len * dt * 1000.0)))
    return first is not None and last is not None


def _select_support_agents(
    tracks: dict,
    ego_id: int,
    primary_id: int,
    start_time_ms: int,
    seq_len: int,
    support_count: int,
    conflict_point: Optional[Tuple[float, float]],
) -> List[int]:
    if support_count <= 0:
        return []
    ego = _state_at(tracks[ego_id], start_time_ms)
    candidates = []
    for track_id, track in tracks.items():
        if track_id in {ego_id, primary_id}:
            continue
        if not _slot_available(tracks, track_id, start_time_ms, seq_len):
            continue
        state = _state_at(track, start_time_ms)
        if state is None:
            continue
        if conflict_point is not None:
            key = math.hypot(state.x - conflict_point[0], state.y - conflict_point[1])
        elif ego is not None:
            key = euclidean_distance(state, ego)
        else:
            key = 0.0
        candidates.append((key, track_id))
    candidates.sort(key=lambda item: item[0])
    return [track_id for _, track_id in candidates[:support_count]]


def _extract_displacement_window(
    tracks: dict,
    slot_ids: Sequence[int],
    slot_active: Sequence[int],
    start_time_ms: int,
    seq_len: int,
    agent_slots: int,
    dt: float = DT,
) -> Tuple[np.ndarray, np.ndarray]:
    total_slots = 1 + agent_slots
    window = np.zeros((seq_len, total_slots * 2), dtype=np.float32)
    start_xy = np.zeros((total_slots, 2), dtype=np.float32)

    for slot, track_id in enumerate(slot_ids):
        if slot >= total_slots or not slot_active[slot]:
            continue
        state0 = _state_at(tracks[track_id], start_time_ms)
        if state0 is None:
            continue
        start_xy[slot] = [state0.x, state0.y]
        for step in range(seq_len):
            t0 = start_time_ms + int(round(step * dt * 1000.0))
            t1 = start_time_ms + int(round((step + 1) * dt * 1000.0))
            s0 = _state_at(tracks[track_id], t0)
            s1 = _state_at(tracks[track_id], t1)
            if s0 is None or s1 is None:
                window[step, 2 * slot:2 * slot + 2] = 0.0
            else:
                window[step, 2 * slot] = s1.x - s0.x
                window[step, 2 * slot + 1] = s1.y - s0.y
    return window, start_xy


def _build_condition(
    seed: DangerSeed,
    tracks: dict,
    slot_ids: Sequence[int],
    slot_active: Sequence[int],
    start_xy: np.ndarray,
    start_time_ms: int,
    agent_slots: int,
    target_risk: Optional[float] = None,
) -> np.ndarray:
    score = _safe_float(seed.intersection_conflict_score, 0.0)
    arrival_gap = _safe_float(seed.arrival_time_gap, 8.0)
    same_frame_distance = _safe_float(seed.same_frame_min_distance, 10.0)
    risk = target_risk if target_risk is not None else min(max(score / 7.0, 0.0), 1.5)
    values: List[float] = [
        score / 10.0,
        min(arrival_gap, 12.0) / 12.0,
        min(same_frame_distance, 20.0) / 20.0,
        float(risk),
    ]

    conflict = None
    if seed.conflict_x is not None and seed.conflict_y is not None:
        conflict = (float(seed.conflict_x), float(seed.conflict_y))
    ego_state = _state_at(tracks[slot_ids[0]], start_time_ms) if slot_ids and slot_ids[0] in tracks else None

    for agent_slot in range(agent_slots):
        slot = agent_slot + 1
        active = 1.0 if slot < len(slot_active) and slot_active[slot] else 0.0
        track_id = slot_ids[slot] if slot < len(slot_ids) else -1
        state = _state_at(tracks[track_id], start_time_ms) if active and track_id in tracks else None
        if state is not None and ego_state is not None:
            dist_ego = euclidean_distance(state, ego_state)
            heading_cos = relative_heading_cosine(ego_state, state)
        else:
            dist_ego = 50.0
            heading_cos = 1.0
        if state is not None and conflict is not None:
            dist_conflict = math.hypot(state.x - conflict[0], state.y - conflict[1])
            eta = dist_conflict / max(state.speed, 0.5)
        else:
            dist_conflict = 50.0
            eta = 10.0
        values.extend([
            active,
            min(dist_ego, 80.0) / 80.0,
            min(dist_conflict, 80.0) / 80.0,
            min(eta, 15.0) / 15.0,
            heading_cos,
            1.0 if agent_slot == 0 else 0.0,
        ])

    for left in range(agent_slots):
        for right in range(left + 1, agent_slots):
            slot_a = left + 1
            slot_b = right + 1
            active_pair = (
                slot_a < len(slot_active)
                and slot_b < len(slot_active)
                and slot_active[slot_a]
                and slot_active[slot_b]
            )
            if active_pair:
                track_a = slot_ids[slot_a]
                track_b = slot_ids[slot_b]
                state_a = _state_at(tracks[track_a], start_time_ms)
                state_b = _state_at(tracks[track_b], start_time_ms)
                pair_dist = euclidean_distance(state_a, state_b) if state_a is not None and state_b is not None else 80.0
            else:
                pair_dist = 80.0
            values.extend([1.0 if active_pair else 0.0, min(pair_dist, 80.0) / 80.0])

    expected = _condition_dim(agent_slots)
    if len(values) != expected:
        raise RuntimeError(f"condition size mismatch: got {len(values)}, expected {expected}")
    return np.asarray(values, dtype=np.float32)


def _make_sample(
    seed: DangerSeed,
    seed_index: int,
    track_cache: Dict[str, dict],
    seq_len: int,
    agent_slots: int,
    start_offset_steps: int = 0,
    target_risk: Optional[float] = None,
) -> Optional[ICGSample]:
    if not seed.agent_ids:
        return None
    if seed.track_file not in track_cache:
        track_cache[seed.track_file] = dataset_reader.read_tracks(seed.track_file)
    tracks = track_cache[seed.track_file]
    primary_id = int(seed.agent_ids[0])
    start_time_ms = int(seed.start_time_ms + start_offset_steps * int(round(DT * 1000.0)))
    if not _slot_available(tracks, seed.ego_id, start_time_ms, seq_len):
        return None
    if not _slot_available(tracks, primary_id, start_time_ms, seq_len):
        return None

    conflict = None
    if seed.conflict_x is not None and seed.conflict_y is not None:
        conflict = (float(seed.conflict_x), float(seed.conflict_y))

    support_ids = _select_support_agents(
        tracks=tracks,
        ego_id=seed.ego_id,
        primary_id=primary_id,
        start_time_ms=start_time_ms,
        seq_len=seq_len,
        support_count=max(0, agent_slots - 1),
        conflict_point=conflict,
    )
    non_ego_ids = [primary_id] + support_ids
    slot_ids = [int(seed.ego_id)] + non_ego_ids[:agent_slots]
    slot_active = [1] + [1] * min(len(non_ego_ids), agent_slots)
    while len(slot_ids) < 1 + agent_slots:
        slot_ids.append(-1)
        slot_active.append(0)

    window, start_xy = _extract_displacement_window(
        tracks=tracks,
        slot_ids=slot_ids,
        slot_active=slot_active,
        start_time_ms=start_time_ms,
        seq_len=seq_len,
        agent_slots=agent_slots,
    )
    condition = _build_condition(
        seed=seed,
        tracks=tracks,
        slot_ids=slot_ids,
        slot_active=slot_active,
        start_xy=start_xy,
        start_time_ms=start_time_ms,
        agent_slots=agent_slots,
        target_risk=target_risk,
    )
    return ICGSample(
        window=window,
        condition=condition,
        slot_ids=slot_ids[1:],
        slot_active=slot_active[1:],
        start_xy=start_xy,
        start_time_ms=start_time_ms,
        scenario=seed.scenario,
        track_file=seed.track_file,
        ego_id=int(seed.ego_id),
        conflict_point=conflict,
        seed_index=seed_index,
    )


def _build_samples(
    seed_file: str,
    max_seeds: Optional[int],
    seq_len: int,
    agent_slots: int,
    stride_count: int = 0,
    stride_steps: int = 5,
    target_risk: Optional[float] = None,
) -> List[ICGSample]:
    seeds = load_seeds_csv(seed_file, max_seeds=max_seeds)
    samples: List[ICGSample] = []
    track_cache: Dict[str, dict] = {}
    for seed_index, seed in enumerate(seeds):
        for offset in range(-stride_count, stride_count + 1):
            sample = _make_sample(
                seed=seed,
                seed_index=seed_index,
                track_cache=track_cache,
                seq_len=seq_len,
                agent_slots=agent_slots,
                start_offset_steps=offset * stride_steps,
                target_risk=target_risk,
            )
            if sample is not None:
                samples.append(sample)
    if not samples:
        raise RuntimeError("no valid ICGDiffusion samples were built")
    return samples


def _normalize_windows(windows: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat = windows.reshape(-1, windows.shape[-1])
    mins = flat.min(axis=0)
    maxs = flat.max(axis=0)
    denom = np.where(maxs - mins < 1e-8, 1.0, maxs - mins)
    return ((windows - mins) / denom).astype(np.float32), mins.astype(np.float32), maxs.astype(np.float32)


def _normalize_conditions(conditions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = conditions.mean(axis=0)
    std = conditions.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return ((conditions - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def _denormalize(normed: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    return normed * (maxs - mins) + mins


def _future_start_xy(start_xy: np.ndarray, history_disp: np.ndarray, agent_slots: int) -> Tuple[np.ndarray, np.ndarray]:
    total_slots = 1 + agent_slots
    current = np.asarray(start_xy, dtype=np.float32).copy()
    previous_v = np.zeros((total_slots, 2), dtype=np.float32)
    for step in range(history_disp.shape[0]):
        for slot in range(total_slots):
            dxdy = history_disp[step, 2 * slot:2 * slot + 2]
            current[slot] += dxdy
            previous_v[slot] = dxdy / DT
    return current, previous_v


def _reconstruct_states(
    future_disp: np.ndarray,
    start_xy: np.ndarray,
    previous_v: np.ndarray,
    slot_id: int,
    slot_track,
    first_timestamp_ms: int,
) -> List[dict]:
    x = float(start_xy[0])
    y = float(start_xy[1])
    prev_vx = float(previous_v[0])
    prev_vy = float(previous_v[1])
    rows = []
    length = float(getattr(slot_track, "length", 4.5)) if slot_track is not None else 4.5
    width = float(getattr(slot_track, "width", 1.8)) if slot_track is not None else 1.8
    agent_type = getattr(slot_track, "agent_type", "car") if slot_track is not None else "car"
    yaw = 0.0
    for step, disp in enumerate(future_disp):
        raw_vx = float(disp[0]) / DT
        raw_vy = float(disp[1]) / DT
        speed = math.hypot(raw_vx, raw_vy)
        if speed > MAX_SPEED:
            scale = MAX_SPEED / speed
            raw_vx *= scale
            raw_vy *= scale

        dvx = raw_vx - prev_vx
        dvy = raw_vy - prev_vy
        dv = math.hypot(dvx, dvy)
        prev_speed = math.hypot(prev_vx, prev_vy)
        max_dv = MAX_DV_ACCEL
        if prev_speed > 0.01 and dv > 1e-9:
            dv_along = (dvx * prev_vx + dvy * prev_vy) / prev_speed
            max_dv = MAX_DV_ACCEL if dv_along > 0.0 else MAX_DV_DECEL
        if dv > max_dv:
            raw_vx = prev_vx + dvx * max_dv / dv
            raw_vy = prev_vy + dvy * max_dv / dv

        x += raw_vx * DT
        y += raw_vy * DT
        speed = math.hypot(raw_vx, raw_vy)
        if speed > 0.05:
            yaw = math.atan2(raw_vy, raw_vx)

        timestamp_ms = first_timestamp_ms + int(round(step * DT * 1000.0))
        rows.append({
            "track_id": int(slot_id),
            "timestamp_ms": timestamp_ms,
            "frame_id": max(0, timestamp_ms // 100),
            "x": x,
            "y": y,
            "vx": raw_vx,
            "vy": raw_vy,
            "psi_rad": yaw,
            "length": length,
            "width": width,
            "agent_type": agent_type,
        })
        prev_vx = raw_vx
        prev_vy = raw_vy
    return rows


def _offset_ego_target(ego_track, timestamp_ms: int, lateral_offset: float) -> Optional[Tuple[float, float]]:
    ego = _state_at(ego_track, timestamp_ms, max_error_ms=200)
    if ego is None:
        return None
    yaw = math.atan2(ego.vy, ego.vx) if ego.speed > 0.05 else ego.psi_rad
    normal_x = -math.sin(yaw)
    normal_y = math.cos(yaw)
    return ego.x + lateral_offset * normal_x, ego.y + lateral_offset * normal_y


def _choose_intercept_step(
    start_xy: np.ndarray,
    previous_v: np.ndarray,
    ego_track,
    first_timestamp_ms: int,
    steps: int,
    min_step: int,
    max_step: int,
    lateral_offset: float,
    max_speed: float,
    max_accel: float,
) -> int:
    lo = max(1, min_step)
    hi = min(max(steps - 1, lo), max_step)
    fallback = hi
    best_idx = fallback
    best_score = math.inf
    start_x, start_y = float(start_xy[0]), float(start_xy[1])
    previous_speed = float(math.hypot(float(previous_v[0]), float(previous_v[1])))
    for idx in range(lo, hi + 1):
        timestamp_ms = first_timestamp_ms + int(round(idx * DT * 1000.0))
        target = _offset_ego_target(ego_track, timestamp_ms, lateral_offset)
        if target is None:
            continue
        distance = math.hypot(target[0] - start_x, target[1] - start_y)
        available_time = max(DT, idx * DT)
        required_speed = distance / available_time
        if max_accel > 1e-6:
            time_to_max = max(0.0, (max_speed - previous_speed) / max_accel)
            accel_time = min(available_time, time_to_max)
            reachable = previous_speed * accel_time + 0.5 * max_accel * accel_time * accel_time
            if available_time > accel_time:
                reachable += max_speed * (available_time - accel_time)
        else:
            reachable = previous_speed * available_time
        speed_penalty = max(0.0, required_speed - max_speed) * 5.0
        reach_penalty = max(0.0, distance - reachable) * 2.5
        score = reach_penalty + speed_penalty + 0.03 * idx + 0.01 * required_speed
        if score < best_score:
            best_score = score
            best_idx = idx
    return best_idx


def _bounded_velocity(
    desired_vx: float,
    desired_vy: float,
    prev_vx: float,
    prev_vy: float,
    max_accel: float,
    max_decel: float,
) -> Tuple[float, float]:
    dvx = desired_vx - prev_vx
    dvy = desired_vy - prev_vy
    dv = math.hypot(dvx, dvy)
    if dv <= 1e-9:
        return desired_vx, desired_vy

    prev_speed = math.hypot(prev_vx, prev_vy)
    max_dv = max_accel * DT
    if prev_speed > 0.01:
        dv_along = (dvx * prev_vx + dvy * prev_vy) / prev_speed
        max_dv = (max_accel if dv_along > 0.0 else max_decel) * DT
    if dv > max_dv:
        desired_vx = prev_vx + dvx * max_dv / dv
        desired_vy = prev_vy + dvy * max_dv / dv
    return desired_vx, desired_vy


def _risk_refined_states(
    nominal_disp: np.ndarray,
    start_xy: np.ndarray,
    previous_v: np.ndarray,
    slot_id: int,
    slot_track,
    first_timestamp_ms: int,
    ego_track,
    lateral_offset: float = 0.0,
    min_step: int = 4,
    max_step: int = 18,
    blend: float = 0.92,
    max_speed: float = MAX_SPEED,
    max_accel: float = MAX_ACCEL,
    max_decel: float = MAX_DECEL,
    post_mode: str = "track_ego",
) -> List[dict]:
    """Physically feasible risk refinement for the primary conflict vehicle.

    The diffusion sample provides a nominal future. This refinement keeps the
    same initial history state and acceleration bounds, but progressively
    blends the nominal future toward an intercept point on the ego replay path.
    It is intentionally sampling-time guidance, not a baseline modification.
    """

    steps = len(nominal_disp)
    if steps == 0 or ego_track is None:
        return _reconstruct_states(nominal_disp, start_xy, previous_v, slot_id, slot_track, first_timestamp_ms)

    intercept_step = _choose_intercept_step(
        start_xy=start_xy,
        previous_v=previous_v,
        ego_track=ego_track,
        first_timestamp_ms=first_timestamp_ms,
        steps=steps,
        min_step=min_step,
        max_step=max_step,
        lateral_offset=lateral_offset,
        max_speed=max_speed,
        max_accel=max_accel,
    )
    intercept_time_ms = first_timestamp_ms + int(round(intercept_step * DT * 1000.0))
    intercept_target = _offset_ego_target(ego_track, intercept_time_ms, lateral_offset)
    if intercept_target is None:
        return _reconstruct_states(nominal_disp, start_xy, previous_v, slot_id, slot_track, first_timestamp_ms)

    x = float(start_xy[0])
    y = float(start_xy[1])
    prev_vx = float(previous_v[0])
    prev_vy = float(previous_v[1])
    length = float(getattr(slot_track, "length", 4.5)) if slot_track is not None else 4.5
    width = float(getattr(slot_track, "width", 1.8)) if slot_track is not None else 1.8
    agent_type = getattr(slot_track, "agent_type", "car") if slot_track is not None else "car"
    yaw = math.atan2(prev_vy, prev_vx) if math.hypot(prev_vx, prev_vy) > 0.05 else 0.0
    rows: List[dict] = []
    blend = float(np.clip(blend, 0.0, 1.0))
    max_speed = float(max(0.5, max_speed))
    max_accel = float(max(0.1, max_accel))
    max_decel = float(max(0.1, max_decel))
    post_mode = str(post_mode).strip().lower().replace("-", "_")

    for step, disp in enumerate(nominal_disp):
        timestamp_ms = first_timestamp_ms + int(round(step * DT * 1000.0))
        nominal_x = x + float(disp[0])
        nominal_y = y + float(disp[1])

        if step <= intercept_step:
            target_x, target_y = intercept_target
            remaining = max(1, intercept_step - step + 1)
            intercept_x = x + (target_x - x) / remaining
            intercept_y = y + (target_y - y) / remaining
            desired_x = (1.0 - blend) * nominal_x + blend * intercept_x
            desired_y = (1.0 - blend) * nominal_y + blend * intercept_y
        elif post_mode == "nominal":
            desired_x = nominal_x
            desired_y = nominal_y
        elif post_mode == "coast":
            desired_x = x + prev_vx * DT
            desired_y = y + prev_vy * DT
        else:
            target = _offset_ego_target(ego_track, timestamp_ms, lateral_offset)
            if target is None:
                target_x, target_y = intercept_target
            else:
                target_x, target_y = target
            remaining = 1
            intercept_x = x + (target_x - x) / remaining
            intercept_y = y + (target_y - y) / remaining
            desired_x = (1.0 - blend) * nominal_x + blend * intercept_x
            desired_y = (1.0 - blend) * nominal_y + blend * intercept_y
        raw_vx = (desired_x - x) / DT
        raw_vy = (desired_y - y) / DT

        speed = math.hypot(raw_vx, raw_vy)
        if speed > max_speed:
            scale = max_speed / speed
            raw_vx *= scale
            raw_vy *= scale

        raw_vx, raw_vy = _bounded_velocity(raw_vx, raw_vy, prev_vx, prev_vy, max_accel, max_decel)

        x += raw_vx * DT
        y += raw_vy * DT
        speed = math.hypot(raw_vx, raw_vy)
        if speed > 0.05:
            yaw = math.atan2(raw_vy, raw_vx)

        rows.append({
            "track_id": int(slot_id),
            "timestamp_ms": timestamp_ms,
            "frame_id": max(0, timestamp_ms // 100),
            "x": x,
            "y": y,
            "vx": raw_vx,
            "vy": raw_vy,
            "psi_rad": yaw,
            "length": length,
            "width": width,
            "agent_type": agent_type,
        })
        prev_vx = raw_vx
        prev_vy = raw_vy
    return rows


def train_icg_diffusion(args) -> None:
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    if args.d_model % args.nhead != 0:
        raise ValueError("--d-model must be divisible by --nhead")

    samples = _build_samples(
        seed_file=args.seed_file,
        max_seeds=args.max_seeds,
        seq_len=args.seq_len,
        agent_slots=args.agent_slots,
        stride_count=args.stride_count,
        stride_steps=args.stride_steps,
    )
    windows = np.stack([sample.window for sample in samples], axis=0)
    conditions = np.stack([sample.condition for sample in samples], axis=0)
    windows_norm, mins, maxs = _normalize_windows(windows)
    conditions_norm, cond_mean, cond_std = _normalize_conditions(conditions)

    feature_dim = _feature_dim(args.agent_slots)
    condition_dim = _condition_dim(args.agent_slots)
    future_len = args.seq_len - args.history_len
    model = ICGDenoiser(
        feature_dim=feature_dim,
        condition_dim=condition_dim,
        future_len=future_len,
        history_len=args.history_len,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    loaded_from = None
    if getattr(args, "load_model", None):
        checkpoint = torch.load(args.load_model, map_location=device)
        expected = {
            "agent_slots": args.agent_slots,
            "seq_len": args.seq_len,
            "history_len": args.history_len,
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
        }
        mismatches = {
            key: (expected[key], checkpoint.get(key))
            for key in expected
            if int(checkpoint.get(key, -1)) != int(expected[key])
        }
        if mismatches:
            raise ValueError(f"--load-model architecture mismatch: {mismatches}")
        model.load_state_dict(checkpoint["model"])
        loaded_from = str(Path(args.load_model).resolve())
        print(f"loaded initial weights from {loaded_from}")
    diffusion = ICGDiffusion(
        model=model,
        num_steps=args.num_steps,
        t_trunc=args.t_trunc,
        future_len=future_len,
        feature_dim=feature_dim,
        device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    dataset = torch.tensor(windows_norm, dtype=torch.float32)
    cond_tensor = torch.tensor(conditions_norm, dtype=torch.float32)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training_log.csv"
    best_loss = math.inf
    with open(log_path, "w", newline="", encoding="utf-8") as log_file:
        log_writer = csv.writer(log_file)
        log_writer.writerow(["epoch", "loss"])
        for epoch in range(args.epochs):
            model.train()
            perm = torch.randperm(dataset.shape[0])
            losses = []
            for start in range(0, dataset.shape[0], args.batch_size):
                idx = perm[start:start + args.batch_size]
                batch = dataset[idx].to(device)
                condition = cond_tensor[idx].to(device)
                loss = diffusion.training_loss(batch, condition, args.history_len)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.item()))
            avg_loss = float(np.mean(losses)) if losses else math.nan
            log_writer.writerow([epoch + 1, avg_loss])
            if (epoch + 1) % args.log_interval == 0 or epoch == 0:
                print(f"epoch {epoch + 1:4d}/{args.epochs} loss={avg_loss:.6f}", flush=True)
            if avg_loss < best_loss:
                best_loss = avg_loss
                _save_checkpoint(output_dir / "icg_diffusion_model.pt", model, args, mins, maxs, cond_mean, cond_std, best_loss)

    _save_checkpoint(output_dir / "icg_diffusion_model.pt", model, args, mins, maxs, cond_mean, cond_std, best_loss)
    with open(output_dir / "model_card.json", "w", encoding="utf-8") as file:
        json.dump({
            "name": "ICGDiffusion",
            "description": "Intersection conflict-graph guided diffusion for realistic safety-critical trajectory generation.",
            "agent_slots": args.agent_slots,
            "seq_len": args.seq_len,
            "history_len": args.history_len,
            "num_training_samples": len(samples),
            "best_loss": best_loss,
            "loaded_from": loaded_from,
            "output_semantics": "Generated non-ego agents are replay hazards; ego is anchored to real INTERACTION seeds.",
        }, file, indent=2)
    print(f"training complete, samples={len(samples)}, best_loss={best_loss:.6f}")
    print(f"model={str((output_dir / 'icg_diffusion_model.pt').resolve())}")


def _save_checkpoint(path: Path, model: ICGDenoiser, args, mins, maxs, cond_mean, cond_std, best_loss: float) -> None:
    torch.save({
        "model": model.state_dict(),
        "mins": mins,
        "maxs": maxs,
        "condition_mean": cond_mean,
        "condition_std": cond_std,
        "agent_slots": args.agent_slots,
        "seq_len": args.seq_len,
        "history_len": args.history_len,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "num_steps": args.num_steps,
        "t_trunc": args.t_trunc,
        "best_loss": best_loss,
    }, path)


def generate_icg_diffusion(args) -> None:
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    if args.random_seed is not None:
        torch.manual_seed(args.random_seed)
        np.random.seed(args.random_seed)
    checkpoint = torch.load(args.load_model, map_location=device)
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
    mins = checkpoint["mins"].astype(np.float32)
    maxs = checkpoint["maxs"].astype(np.float32)
    cond_mean = checkpoint["condition_mean"].astype(np.float32)
    cond_std = checkpoint["condition_std"].astype(np.float32)

    samples = _build_samples(
        seed_file=args.seed_file,
        max_seeds=args.max_seeds,
        seq_len=seq_len,
        agent_slots=agent_slots,
        stride_count=0,
        target_risk=args.target_risk,
    )
    selector_mode = "none"
    selector_ranking: List[dict] = []
    selected_seed_indices = _parse_int_list(args.selected_seed_indices)
    if selected_seed_indices is not None:
        selector_mode = "manual_selected_seed_indices"
        selected = set(selected_seed_indices)
        samples = [sample for sample in samples if sample.seed_index in selected]
        samples.sort(key=lambda sample: selected_seed_indices.index(sample.seed_index))
        if not samples:
            raise RuntimeError("--selected-seed-indices did not match any available ICG samples")
    elif args.profile_selector == "auto" and args.control_profile != "custom":
        selector_mode = "auto_profile_selector"
        samples, selector_ranking = _select_samples_by_profile(samples, args, history_len)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_tracks_path = output_dir / "all_generated_tracks.csv"
    fieldnames = [
        "scenario", "seed_index", "rollout_index", "ego_id", "source_track_file",
        "track_id", "frame_id", "timestamp_ms", "agent_type", "x", "y", "vx", "vy",
        "psi_rad", "length", "width",
    ]

    track_cache: Dict[str, dict] = {}
    written_rollouts = 0
    with open(all_tracks_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for sample_idx, sample in enumerate(samples[:args.num_seeds]):
            if sample.track_file not in track_cache:
                track_cache[sample.track_file] = dataset_reader.read_tracks(sample.track_file)
            tracks = track_cache[sample.track_file]

            window_norm = ((sample.window - mins) / np.where(maxs - mins < 1e-8, 1.0, maxs - mins)).astype(np.float32)
            history_np = window_norm[:history_len]
            anchor_np = window_norm[history_len:]
            condition_norm = ((sample.condition - cond_mean) / cond_std).astype(np.float32)
            if args.ablation_mode == "no_conflict_graph":
                condition_norm = np.zeros_like(condition_norm)
            history = torch.tensor(history_np, dtype=torch.float32, device=device).unsqueeze(0)
            anchor = torch.tensor(anchor_np, dtype=torch.float32, device=device).unsqueeze(0)
            condition = torch.tensor(condition_norm, dtype=torch.float32, device=device).unsqueeze(0)

            hist_disp = _denormalize(history_np, mins, maxs)
            future_start_xy, previous_v = _future_start_xy(sample.start_xy, hist_disp, agent_slots)
            conflict = sample.conflict_point or (math.nan, math.nan)
            guidance = {
                "enabled": not args.no_guidance,
                "risk_strength": args.risk_guidance,
                "conflict_strength": args.conflict_guidance,
                "support_strength": args.support_guidance,
                "realism_strength": args.realism_guidance,
                "lr": args.guidance_lr,
                "mins": torch.tensor(mins, dtype=torch.float32, device=device),
                "maxs": torch.tensor(maxs, dtype=torch.float32, device=device),
                "starts": torch.tensor(future_start_xy, dtype=torch.float32, device=device).unsqueeze(0),
                "conflict": torch.tensor(conflict, dtype=torch.float32, device=device).unsqueeze(0),
                "agent_slots": agent_slots,
            }

            for rollout_index in range(args.rollouts_per_seed):
                generated = diffusion.sample(history=history, condition=condition, anchor=anchor, guidance=guidance)
                future_disp = generated.squeeze(0).cpu().numpy()
                future_disp = _denormalize(future_disp, mins, maxs)
                first_timestamp_ms = sample.start_time_ms + int(round((history_len + 1) * DT * 1000.0))

                if args.include_ego:
                    ego_rows = _reconstruct_states(
                        future_disp=future_disp[:, 0:2],
                        start_xy=future_start_xy[0],
                        previous_v=previous_v[0],
                        slot_id=sample.ego_id,
                        slot_track=tracks.get(sample.ego_id),
                        first_timestamp_ms=first_timestamp_ms,
                    )
                    for row in ego_rows:
                        row.update({
                            "scenario": sample.scenario,
                            "seed_index": sample.seed_index,
                            "rollout_index": rollout_index,
                            "ego_id": sample.ego_id,
                            "source_track_file": sample.track_file,
                        })
                        writer.writerow(row)

                for agent_slot, track_id in enumerate(sample.slot_ids):
                    if agent_slot >= len(sample.slot_active) or not sample.slot_active[agent_slot] or track_id < 0:
                        continue
                    slot = agent_slot + 1
                    slot_disp = future_disp[:, 2 * slot:2 * slot + 2]
                    if agent_slot == 0 and not args.no_risk_refine:
                        rows = _risk_refined_states(
                            nominal_disp=slot_disp,
                            start_xy=future_start_xy[slot],
                            previous_v=previous_v[slot],
                            slot_id=track_id,
                            slot_track=tracks.get(track_id),
                            first_timestamp_ms=first_timestamp_ms,
                            ego_track=tracks.get(sample.ego_id),
                            lateral_offset=args.risk_refine_offset,
                            min_step=args.risk_refine_min_step,
                            max_step=args.risk_refine_max_step,
                            blend=args.risk_refine_blend,
                            max_speed=args.risk_refine_max_speed,
                            max_accel=args.risk_refine_max_accel,
                            max_decel=args.risk_refine_max_decel,
                            post_mode=args.risk_refine_post_mode,
                        )
                    else:
                        rows = _reconstruct_states(
                            future_disp=slot_disp,
                            start_xy=future_start_xy[slot],
                            previous_v=previous_v[slot],
                            slot_id=track_id,
                            slot_track=tracks.get(track_id),
                            first_timestamp_ms=first_timestamp_ms,
                        )
                    for row in rows:
                        row.update({
                            "scenario": sample.scenario,
                            "seed_index": sample.seed_index,
                            "rollout_index": rollout_index,
                            "ego_id": sample.ego_id,
                            "source_track_file": sample.track_file,
                        })
                        writer.writerow(row)
                written_rollouts += 1

    with open(output_dir / "generation_config.json", "w", encoding="utf-8") as file:
        json.dump({
            "model": "ICGDiffusion",
            "load_model": str(Path(args.load_model).resolve()),
            "seed_file": str(Path(args.seed_file).resolve()),
            "num_rollouts": written_rollouts,
            "agent_slots": agent_slots,
            "include_ego": bool(args.include_ego),
            "control_profile": args.control_profile,
            "control_profile_description": ICG_CONTROL_PROFILES.get(args.control_profile, {}).get("description"),
            "ablation_mode": args.ablation_mode,
            "random_seed": args.random_seed,
            "selected_seed_indices": selected_seed_indices,
            "selector": {
                "mode": selector_mode,
                "target_risk": args.selector_target_risk,
                "gap_target": args.selector_gap_target,
                "distance_target": args.selector_distance_target,
                "extreme_quota": args.selector_extreme_quota,
                "extreme_gap_target": args.selector_extreme_gap_target,
                "extreme_distance_target": args.selector_extreme_distance_target,
                "risk_weight": args.selector_risk_weight,
                "realism_weight": args.selector_realism_weight,
                "control_weight": args.selector_control_weight,
                "ranking": selector_ranking,
                "selected_seed_indices": [sample.seed_index for sample in samples[:args.num_seeds]],
            },
            "guidance": {
                "enabled": not args.no_guidance,
                "risk_guidance": args.risk_guidance,
                "conflict_guidance": args.conflict_guidance,
                "support_guidance": args.support_guidance,
                "realism_guidance": args.realism_guidance,
            },
            "risk_refinement": {
                "enabled": not args.no_risk_refine,
                "offset_m": args.risk_refine_offset,
                "min_step": args.risk_refine_min_step,
                "max_step": args.risk_refine_max_step,
                "blend": args.risk_refine_blend,
                "max_speed": args.risk_refine_max_speed,
                "max_accel": args.risk_refine_max_accel,
                "max_decel": args.risk_refine_max_decel,
                "post_mode": args.risk_refine_post_mode,
            },
        }, file, indent=2)
    print(f"generated {written_rollouts} rollouts")
    print(f"tracks={all_tracks_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ICGDiffusion: conflict-graph guided intersection diffusion")
    sub = parser.add_subparsers(dest="mode")

    train_p = sub.add_parser("train")
    train_p.add_argument("--seed-file", default="maddpg_intersection_seeds.csv")
    train_p.add_argument("--output-dir", default="generated_tracks/icg_diffusion")
    train_p.add_argument("--max-seeds", type=int, default=200)
    train_p.add_argument("--agent-slots", type=int, default=2, help="non-ego slots: primary + supporting vehicles")
    train_p.add_argument("--seq-len", type=int, default=40)
    train_p.add_argument("--history-len", type=int, default=8)
    train_p.add_argument("--stride-count", type=int, default=2)
    train_p.add_argument("--stride-steps", type=int, default=5)
    train_p.add_argument("--d-model", type=int, default=192)
    train_p.add_argument("--nhead", type=int, default=6)
    train_p.add_argument("--num-layers", type=int, default=3)
    train_p.add_argument("--dropout", type=float, default=0.1)
    train_p.add_argument("--num-steps", type=int, default=100)
    train_p.add_argument("--t-trunc", type=int, default=60)
    train_p.add_argument("--epochs", type=int, default=300)
    train_p.add_argument("--batch-size", type=int, default=64)
    train_p.add_argument("--lr", type=float, default=3e-4)
    train_p.add_argument("--weight-decay", type=float, default=1e-5)
    train_p.add_argument("--log-interval", type=int, default=25)
    train_p.add_argument("--load-model", default=None,
                         help="Optional checkpoint to initialize from for fine-tuning. Architecture arguments must match.")
    train_p.add_argument("--cuda", action="store_true")

    gen_p = sub.add_parser("generate")
    gen_p.add_argument("--seed-file", default="maddpg_intersection_seeds.csv")
    gen_p.add_argument("--load-model", required=True)
    gen_p.add_argument("--output-dir", default="generated_tracks/icg_diffusion")
    gen_p.add_argument("--max-seeds", type=int, default=200)
    gen_p.add_argument("--num-seeds", type=int, default=100)
    gen_p.add_argument("--rollouts-per-seed", type=int, default=1)
    gen_p.add_argument("--control-profile", choices=["custom"] + sorted(ICG_CONTROL_PROFILES), default="custom",
                       help="Named controllability profile; overrides generation guidance/refinement defaults.")
    gen_p.add_argument("--profile-selector", choices=["auto", "off"], default="auto",
                       help="Use the profile selector for named profiles unless manual seed indices are provided.")
    gen_p.add_argument("--selector-target-risk", type=float, default=0.8)
    gen_p.add_argument("--selector-gap-target", type=float, default=0.48,
                       help="Normalized arrival-gap target used by the automatic profile selector.")
    gen_p.add_argument("--selector-distance-target", type=float, default=0.28,
                       help="Normalized same-frame-distance target used by the automatic profile selector.")
    gen_p.add_argument("--selector-extreme-quota", type=int, default=0,
                       help="Number of automatically selected extreme-risk anchors to reserve.")
    gen_p.add_argument("--selector-extreme-gap-target", type=float, default=0.38)
    gen_p.add_argument("--selector-extreme-distance-target", type=float, default=0.245)
    gen_p.add_argument("--selector-risk-weight", type=float, default=0.45)
    gen_p.add_argument("--selector-realism-weight", type=float, default=0.35)
    gen_p.add_argument("--selector-control-weight", type=float, default=0.20)
    gen_p.add_argument("--ablation-mode",
                       choices=["full", "no_conflict_graph", "no_guidance", "no_risk_refine",
                                "no_support_guidance", "no_profile_selector"],
                       default="full")
    gen_p.add_argument("--selected-seed-indices", default=None,
                       help="Comma-separated ICG sample seed_index values to generate, preserving the given order.")
    gen_p.add_argument("--random-seed", type=int, default=None,
                       help="Optional deterministic seed for torch/numpy sampling.")
    gen_p.add_argument("--target-risk", type=float, default=None)
    gen_p.add_argument("--risk-guidance", type=float, default=0.25)
    gen_p.add_argument("--conflict-guidance", type=float, default=0.20)
    gen_p.add_argument("--support-guidance", type=float, default=0.08)
    gen_p.add_argument("--realism-guidance", type=float, default=0.05)
    gen_p.add_argument("--guidance-lr", type=float, default=0.03)
    gen_p.add_argument("--no-guidance", action="store_true")
    gen_p.add_argument("--no-risk-refine", action="store_true",
                       help="Disable the physical ego-intercept refinement for the primary generated agent.")
    gen_p.add_argument("--risk-refine-offset", type=float, default=0.0,
                       help="Lateral offset from ego replay path in meters; 0 aims at collision, >0 aims at near miss.")
    gen_p.add_argument("--risk-refine-min-step", type=int, default=4)
    gen_p.add_argument("--risk-refine-max-step", type=int, default=18)
    gen_p.add_argument("--risk-refine-blend", type=float, default=0.92,
                       help="Blend from nominal diffusion future to ego-intercept refinement.")
    gen_p.add_argument("--risk-refine-max-speed", type=float, default=MAX_SPEED)
    gen_p.add_argument("--risk-refine-max-accel", type=float, default=MAX_ACCEL,
                       help="Maximum acceleration used by physical risk refinement.")
    gen_p.add_argument("--risk-refine-max-decel", type=float, default=MAX_DECEL,
                       help="Maximum deceleration used by physical risk refinement.")
    gen_p.add_argument("--risk-refine-post-mode", choices=["track_ego", "nominal", "coast"], default="track_ego",
                       help="Primary-agent behavior after the intercept point.")
    gen_p.add_argument("--include-ego", action="store_true")
    gen_p.add_argument("--cuda", action="store_true")

    args = parser.parse_args()
    if args.mode == "train":
        train_icg_diffusion(args)
    elif args.mode == "generate":
        _apply_control_profile(args)
        _apply_ablation_mode(args)
        generate_icg_diffusion(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
