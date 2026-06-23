"""
DiffSCTG: Diffusion-based Safety-Critical Trajectory Generation.

Reference: Zhao & Zhan (2025), IEEE CISCE.
Predicts (x, y) waypoints for ego and adversarial agent, matching the paper's
formulation where each waypoint is a 2D position. Physics (speed, accel, yaw)
are derived from position deltas and clamped to realistic bounds post-hoc.

Key equations from the paper:
  Forward (truncated):  x_t = √(ᾱ_t)·τ + √(1-ᾱ_t)·z,   t ∈ [1, T_trunc]
  Training:             min E[||z - F_φ(x_t, t, H)||²]
  Reverse (sampling):   x_{t-1} = (1/√α_t)(x_t - β_t/√(1-ᾱ_t)·F_φ(x_t,t,H)) + σ_t·z

Output features (paper-style):
  [ego_x, ego_y, agent_x, agent_y]  — 2D positions only
Physics are enforced via post-processing (speed/accel clamping).
"""

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Feature layout — paper-style: per-step displacements (dx, dy)
# ---------------------------------------------------------------------------
FEATURE_NAMES_DISP = ["ego_dx", "ego_dy", "agent_dx", "agent_dy"]
FEATURE_DIM = len(FEATURE_NAMES_DISP)

# Physics bounds for displacement clamping
PHYSICS_BOUNDS = {
    "max_speed": 15.0,        # m/s
    "max_accel": 3.0,         # m/s²
    "max_decel": 6.0,         # m/s²
    "dt": 0.1,                # timestep
}
# Max displacement per step = max_speed * dt
MAX_DISP = PHYSICS_BOUNDS["max_speed"] * PHYSICS_BOUNDS["dt"]  # 1.5m

# ---------------------------------------------------------------------------
# Sinusoidal embeddings  (paper: 256-dim for diffusion step)
# ---------------------------------------------------------------------------
class SinusoidalEmbedding(nn.Module):
    """Sinusoidal position / time embedding (paper Sec. III.D)."""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=device) / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


# ---------------------------------------------------------------------------
# Transformer denoiser  F_φ(x_t, t, H)   (paper Fig. 2)
# ---------------------------------------------------------------------------
class DiffSCTGDenoiser(nn.Module):
    """Transformer-based noise predictor.

    Takes noisy future waypoints x_t, diffusion step t, and history H.
    Returns predicted noise ẑ of same shape as x_t.
    """

    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        future_len: int = 32,
        history_len: int = 8,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        time_emb_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.future_len = future_len
        self.history_len = history_len
        total_len = future_len + history_len
        self.total_len = total_len

        self.time_emb = SinusoidalEmbedding(time_emb_dim)

        # Project features + time embedding into d_model
        self.feat_proj = nn.Linear(feature_dim, d_model)
        self.time_proj = nn.Linear(time_emb_dim, d_model)

        # Learnable positional encoding for trajectory steps (paper Sec. III.D)
        self.pos_embed = nn.Parameter(torch.zeros(1, total_len, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output projection: predict noise on future waypoints only
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, feature_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        """Predict noise on the future segment.

        Args:
            x_t: noisy future waypoints  (B, future_len, F)
            t:   diffusion step indices  (B,)
            history: clean history H     (B, history_len, F)

        Returns:
            predicted noise ẑ           (B, future_len, F)
        """
        B = x_t.shape[0]

        # Time embedding → broadcast over future segment
        t_emb = self.time_emb(t)                            # (B, time_emb_dim)
        t_feat = self.time_proj(t_emb).unsqueeze(1)         # (B, 1, d_model)
        t_feat = t_feat.expand(-1, self.future_len, -1)     # (B, future_len, d_model)

        # Project features
        x_proj = self.feat_proj(x_t)                        # (B, future_len, d_model)
        h_proj = self.feat_proj(history)                    # (B, history_len, d_model)

        # Add time embedding only to future tokens
        x_proj = x_proj + t_feat

        # Concatenate [history | future] and add positional encoding
        seq = torch.cat([h_proj, x_proj], dim=1)           # (B, total_len, d_model)
        seq = seq + self.pos_embed[:, :seq.shape[1], :]

        # Transformer
        out = self.encoder(seq)

        # Extract future segment and project to noise
        future_out = out[:, self.history_len:, :]           # (B, future_len, d_model)
        return self.output_proj(future_out)


# ---------------------------------------------------------------------------
# Truncated diffusion wrapper  (paper Sec. III.D, Algorithms 2 & 3)
# ---------------------------------------------------------------------------
class TruncatedDiffusion:
    """DDPM with truncated forward/reverse process anchored on real trajectories."""

    def __init__(
        self,
        model: DiffSCTGDenoiser,
        num_steps: int = 100,
        T_trunc: int = 60,
        future_len: int = 32,
        history_len: int = 8,
        feature_dim: int = FEATURE_DIM,
        device: str = "cpu",
    ):
        self.model = model
        self.num_steps = num_steps
        self.T_trunc = T_trunc         # paper: T_trunc << T_original
        self.future_len = future_len
        self.history_len = history_len
        self.feature_dim = feature_dim
        self.device = device

        # Linear noise schedule (paper: "A common linear schedule is employed")
        self.betas = self._linear_beta_schedule(num_steps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def _linear_beta_schedule(self, steps: int) -> torch.Tensor:
        """Linear schedule from β_start to β_end (paper Sec. III.D)."""
        beta_start = 1e-4
        beta_end = 0.02
        return torch.linspace(beta_start, beta_end, steps)

    def _extract(self, arr: torch.Tensor, t: torch.Tensor, shape: tuple) -> torch.Tensor:
        """Extract values at indices t and reshape for broadcasting."""
        out = arr.to(self.device)[t]
        while out.dim() < len(shape):
            out = out.unsqueeze(-1)
        return out

    def training_loss(self, batch: torch.Tensor) -> torch.Tensor:
        """Paper Eq.10 / Algorithm 2.

        Each trajectory = [history H | future waypoints τ].
        Anchor τ = future waypoints (the part to be noised and predicted).
        """
        history = batch[:, :self.history_len, :]            # H
        anchor  = batch[:, self.history_len:, :]            # τ (future waypoints)

        B = anchor.shape[0]

        # Sample t ∈ [1, T_trunc]  (paper Algorithm 2 line 3)
        t = torch.randint(1, self.T_trunc + 1, (B,), device=self.device)
        z = torch.randn_like(anchor)

        # Eq.8:  x_t = √(ᾱ_t)·τ + √(1-ᾱ_t)·z
        alpha_cum = self._extract(self.alphas_cumprod, t, anchor.shape)
        x_t = torch.sqrt(alpha_cum) * anchor + torch.sqrt(1.0 - alpha_cum) * z

        # Predict noise  F_φ(x_t, t, H)
        z_pred = self.model(x_t, t, history)

        # Eq.10: min E[||z - F_φ(·)||²]
        return F.mse_loss(z_pred, z)

    @torch.no_grad()
    def sample(
        self,
        history: torch.Tensor,
        anchor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Paper Algorithm 3: truncated reverse sampling.

        Args:
            history: clean history H for conditioning  (B, history_len, F)
            anchor:  real future waypoints τ, used as anchor if provided.
                     If None, samples from pure noise (full diffusion fallback).

        Returns:
            denoised future waypoints x_0  (B, future_len, F)
        """
        model = self.model
        model.eval()
        B = history.shape[0]

        if self.T_trunc > 0 and anchor is not None:
            # Eq.8 at t = T_trunc: start from anchor + partial noise
            alpha_cum_T = self.alphas_cumprod[self.T_trunc - 1].to(self.device)
            z_T = torch.randn(B, self.future_len, self.feature_dim, device=self.device)
            x = (torch.sqrt(alpha_cum_T) * anchor.to(self.device) +
                 torch.sqrt(1.0 - alpha_cum_T) * z_T)
            start_step = self.T_trunc
        else:
            # Full diffusion from pure Gaussian
            x = torch.randn(B, self.future_len, self.feature_dim, device=self.device)
            start_step = self.num_steps

        # Algorithm 3:  for t = T_trunc, ..., 1
        for step in reversed(range(1, start_step + 1)):
            t = torch.full((B,), step, device=self.device, dtype=torch.long)

            beta = self._extract(self.betas, t, x.shape)
            alpha = self._extract(self.alphas, t, x.shape)
            alpha_cum = self._extract(self.alphas_cumprod, t, x.shape)

            noise_pred = model(x, t, history)

            # Eq.9: x_{t-1} = (1/√α_t)(x_t - β_t/√(1-ᾱ_t)·F_φ(x_t,t,H)) + σ_t·z
            coef = beta / torch.sqrt(1.0 - alpha_cum)
            mean = (x - coef * noise_pred) / torch.sqrt(alpha)

            if step > 1:
                z = torch.randn_like(x)
                sigma = torch.sqrt(beta)
                x = mean + sigma * z
            else:
                x = mean

        return x


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def _load_windows(npz_path: str) -> np.ndarray:
    return np.load(npz_path)["windows"]


def _normalize_windows(windows: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    N, T, F = windows.shape
    flat = windows.reshape(-1, F)
    mins = flat.min(axis=0)
    maxs = flat.max(axis=0)
    denom = np.where(maxs - mins < 1e-8, 1.0, maxs - mins)
    return (windows - mins) / denom, mins, maxs


def _denormalize(normed: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    return normed * (maxs - mins) + mins


# ---------------------------------------------------------------------------
# Displacement → full state reconstruction with physics clamping
# ---------------------------------------------------------------------------
def _reconstruct_from_displacements(
    disp: np.ndarray,         # (T, 4) [ego_dx, ego_dy, agent_dx, agent_dy]
    ref_ego_xy: np.ndarray,   # (H, 2) history ego positions for initial anchor
    ref_agent_xy: np.ndarray, # (H, 2) history agent positions
) -> Tuple[np.ndarray, np.ndarray]:
    """Clamp displacements to physics bounds, reconstruct full states.

    Returns:
        ego_full: (T, 5) [x, y, vx, vy, yaw]
        agent_full: (T, 5)
    """
    dt = PHYSICS_BOUNDS["dt"]
    max_speed = PHYSICS_BOUNDS["max_speed"]
    max_accel = PHYSICS_BOUNDS["max_accel"]
    max_decel = PHYSICS_BOUNDS["max_decel"]
    max_dv_accel = max_accel * dt   # 0.3 m/s vel change per step
    max_dv_decel = max_decel * dt   # 0.6 m/s vel change per step

    def reconstruct(dx_dy: np.ndarray, ref_xy: np.ndarray) -> np.ndarray:
        T = len(dx_dy)
        result = np.zeros((T, 5), dtype=np.float32)
        cur_x, cur_y = ref_xy[-1, 0], ref_xy[-1, 1]

        # Initialize velocity from last history step
        if len(ref_xy) >= 2:
            prev_vx = (ref_xy[-1, 0] - ref_xy[-2, 0]) / dt
            prev_vy = (ref_xy[-1, 1] - ref_xy[-2, 1]) / dt
        else:
            prev_vx = prev_vy = 0.0

        for i in range(T):
            # Raw velocity from model displacement
            raw_vx = float(dx_dy[i, 0]) / dt
            raw_vy = float(dx_dy[i, 1]) / dt

            # 1. Hard speed cap
            speed = math.sqrt(raw_vx * raw_vx + raw_vy * raw_vy)
            if speed > max_speed:
                scale = max_speed / speed
                raw_vx *= scale
                raw_vy *= scale

            # 2. Clamp velocity vector change (handles speed AND direction)
            dvx = raw_vx - prev_vx
            dvy = raw_vy - prev_vy
            dv = math.sqrt(dvx * dvx + dvy * dvy)

            prev_speed = math.sqrt(prev_vx * prev_vx + prev_vy * prev_vy)
            if prev_speed > 0.01 and dv > 1e-9:
                dv_along = (dvx * prev_vx + dvy * prev_vy) / prev_speed
                max_dv = max_dv_accel if dv_along > 0 else max_dv_decel
            else:
                max_dv = max_dv_accel

            if dv > max_dv:
                raw_vx = prev_vx + dvx * max_dv / dv
                raw_vy = prev_vy + dvy * max_dv / dv

            # Final displacement from clamped velocity
            final_dx = raw_vx * dt
            final_dy = raw_vy * dt

            cur_x += final_dx
            cur_y += final_dy

            result[i, 0] = cur_x
            result[i, 1] = cur_y
            result[i, 2] = raw_vx
            result[i, 3] = raw_vy
            speed = math.sqrt(raw_vx * raw_vx + raw_vy * raw_vy)
            result[i, 4] = math.atan2(raw_vy, raw_vx) if speed > 0.05 else (result[i - 1, 4] if i > 0 else 0.0)

            prev_vx = raw_vx
            prev_vy = raw_vy

        return result

    ego_full = reconstruct(disp[:, 0:2], ref_ego_xy)
    agent_full = reconstruct(disp[:, 2:4], ref_agent_xy)
    return ego_full, agent_full


def _broadcast_states(
    seed_index: int,
    rollout_index: int,
    ego_id: int,
    agent_id: int,
    ego_full: np.ndarray,    # (T, 5) [x, y, vx, vy, yaw]
    agent_full: np.ndarray,  # (T, 5)
    scenario: str,
    track_file: str,
    start_time_ms: int,
    dt: float = 0.1,
) -> List[dict]:
    """Convert physics-constrained states into CSV rows."""
    rows = []
    ego_length, ego_width = 4.8, 1.9
    agent_length, agent_width = 4.5, 1.8
    T = min(len(ego_full), len(agent_full))

    for step in range(T):
        timestamp_ms = start_time_ms + int(round(step * dt * 1000.0))
        frame_id = max(0, timestamp_ms // 100)
        rows.append({
            "seed_index": seed_index, "rollout_index": rollout_index,
            "source_track_file": track_file, "ego_id": ego_id, "scenario": scenario,
            "track_id": ego_id, "timestamp_ms": timestamp_ms, "frame_id": frame_id,
            "x": ego_full[step, 0], "y": ego_full[step, 1],
            "vx": ego_full[step, 2], "vy": ego_full[step, 3],
            "psi_rad": ego_full[step, 4],
            "length": ego_length, "width": ego_width, "agent_type": "car",
        })
        rows.append({
            "seed_index": seed_index, "rollout_index": rollout_index,
            "source_track_file": track_file, "ego_id": ego_id, "scenario": scenario,
            "track_id": agent_id, "timestamp_ms": timestamp_ms, "frame_id": frame_id,
            "x": agent_full[step, 0], "y": agent_full[step, 1],
            "vx": agent_full[step, 2], "vy": agent_full[step, 3],
            "psi_rad": agent_full[step, 4],
            "length": agent_length, "width": agent_width, "agent_type": "car",
        })
    return rows


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_diffusion(args):
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    windows = _load_windows(args.data_path)
    normed, mins, maxs = _normalize_windows(windows)
    normed = normed.astype(np.float32)

    model = DiffSCTGDenoiser(
        feature_dim=FEATURE_DIM,
        future_len=args.seq_len - args.history_len,
        history_len=args.history_len,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        time_emb_dim=256,
        dropout=args.dropout,
    ).to(device)

    diffusion = TruncatedDiffusion(
        model=model,
        num_steps=args.num_steps,
        T_trunc=args.T_trunc,
        future_len=args.seq_len - args.history_len,
        history_len=args.history_len,
        feature_dim=FEATURE_DIM,
        device=device,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    dataset = torch.tensor(normed, dtype=torch.float32)
    n_samples = dataset.shape[0]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_loss = math.inf

    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n_samples)
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, n_samples, args.batch_size):
            idx = perm[i:i + args.batch_size]
            batch = dataset[idx].to(device)
            loss = diffusion.training_loss(batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(1, n_batches)
        if (epoch + 1) % args.log_interval == 0:
            print(f"epoch {epoch + 1:4d}/{args.epochs}  loss={avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "model": model.state_dict(),
                "mins": mins,
                "maxs": maxs,
                "epoch": epoch + 1,
            }, output_dir / "diffusion_model.pt")

    print(f"training complete, best_loss={best_loss:.6f}")
    torch.save({
        "model": model.state_dict(),
        "mins": mins,
        "maxs": maxs,
        "epoch": args.epochs,
    }, output_dir / "diffusion_model.pt")


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def generate_diffusion(args):
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    # Compatibility for checkpoints serialized with newer NumPy module names.
    import numpy.core as _numpy_core
    import numpy.core.fromnumeric as _numpy_fromnumeric
    import numpy.core.multiarray as _numpy_multiarray
    import numpy.core.numeric as _numpy_numeric
    sys.modules.setdefault("numpy._core", _numpy_core)
    sys.modules.setdefault("numpy._core.fromnumeric", _numpy_fromnumeric)
    sys.modules.setdefault("numpy._core.multiarray", _numpy_multiarray)
    sys.modules.setdefault("numpy._core.numeric", _numpy_numeric)
    checkpoint = torch.load(args.load_model, map_location=device)
    mins = checkpoint["mins"]
    maxs = checkpoint["maxs"]

    future_len = args.seq_len - args.history_len

    model = DiffSCTGDenoiser(
        feature_dim=FEATURE_DIM,
        future_len=future_len,
        history_len=args.history_len,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        time_emb_dim=256,
        dropout=args.dropout,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    diffusion = TruncatedDiffusion(
        model=model,
        num_steps=args.num_steps,
        T_trunc=args.T_trunc,
        future_len=future_len,
        history_len=args.history_len,
        feature_dim=FEATURE_DIM,
        device=device,
    )

    metadata_path = Path(args.data_path).with_suffix(".csv")
    if metadata_path.exists():
        with open(metadata_path, newline="", encoding="utf-8") as f:
            metadata = list(csv.DictReader(f))
    else:
        metadata = []

    windows = _load_windows(args.data_path)  # (N, seq_len, 4): ego_x,ego_y,agent_x,agent_y
    normed, _, _ = _normalize_windows(windows)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_tracks_path = output_dir / "all_generated_tracks.csv"
    fieldnames = [
        "seed_index", "rollout_index", "source_track_file", "ego_id", "scenario",
        "track_id", "timestamp_ms", "frame_id", "x", "y", "vx", "vy",
        "psi_rad", "length", "width", "agent_type",
    ]

    num_generated = 0
    with open(all_tracks_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for idx in range(min(args.num_samples, len(metadata), len(normed))):
            meta = metadata[idx]
            ego_id = int(float(meta["ego_id"]))
            agent_id = int(float(meta["agent_id"]))
            start_time_ms = int(float(meta["start_time_ms"]))
            scenario = meta.get("scenario", "")
            track_file = meta.get("track_file", "")

            # Initial absolute positions from metadata
            ego_x0 = float(meta.get("ego_x0", "0"))
            ego_y0 = float(meta.get("ego_y0", "0"))
            agent_x0 = float(meta.get("agent_x0", "0"))
            agent_y0 = float(meta.get("agent_y0", "0"))

            full_norm = normed[idx]                              # (40, 4): [ego_dx, ego_dy, agent_dx, agent_dy]
            history_np = full_norm[:args.history_len]            # (8, 4)
            anchor_np = full_norm[args.history_len:]             # (32, 4)

            history = torch.tensor(history_np, dtype=torch.float32).unsqueeze(0).to(device)
            anchor = torch.tensor(anchor_np, dtype=torch.float32).unsqueeze(0).to(device)

            # Generate future displacements via truncated diffusion
            future_disp = diffusion.sample(history=history, anchor=anchor)
            future_disp = future_disp.squeeze(0).cpu().numpy()
            future_disp = _denormalize(future_disp, mins, maxs)  # (32, 4)

            # Build reference: history displacement → absolute positions
            hist_disp = _denormalize(history_np, mins, maxs)    # (8, 4)
            ref_ego_xy = np.zeros((args.history_len + 1, 2), dtype=np.float32)
            ref_agent_xy = np.zeros((args.history_len + 1, 2), dtype=np.float32)
            ref_ego_xy[0] = [ego_x0, ego_y0]
            ref_agent_xy[0] = [agent_x0, agent_y0]
            for t in range(args.history_len):
                ref_ego_xy[t + 1, 0] = ref_ego_xy[t, 0] + hist_disp[t, 0]
                ref_ego_xy[t + 1, 1] = ref_ego_xy[t, 1] + hist_disp[t, 1]
                ref_agent_xy[t + 1, 0] = ref_agent_xy[t, 0] + hist_disp[t, 2]
                ref_agent_xy[t + 1, 1] = ref_agent_xy[t, 1] + hist_disp[t, 3]

            # Reconstruct full states from displacements with physics clamping
            ego_full, agent_full = _reconstruct_from_displacements(
                future_disp, ref_ego_xy, ref_agent_xy,
            )

            rows = _broadcast_states(
                seed_index=idx, rollout_index=0,
                ego_id=ego_id, agent_id=agent_id,
                ego_full=ego_full, agent_full=agent_full,
                scenario=scenario, track_file=track_file,
                start_time_ms=start_time_ms,
            )
            for row in rows:
                writer.writerow(row)
            num_generated += 1

    print(f"generated {num_generated} samples")
    print(f"tracks={all_tracks_path.resolve()}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="DiffSCTG: Diffusion-based Safety-Critical Trajectory Generation (Zhao & Zhan 2025)")
    sub = parser.add_subparsers(dest="mode")

    # ---- train ----
    tp = sub.add_parser("train")
    tp.add_argument("--data-path", required=True)
    tp.add_argument("--output-dir", default="generated_tracks/diffusion_baseline")
    tp.add_argument("--seq-len", type=int, default=40)
    tp.add_argument("--history-len", type=int, default=8,
                    help="length of history H used for conditioning")
    tp.add_argument("--d-model", type=int, default=256)
    tp.add_argument("--nhead", type=int, default=8)
    tp.add_argument("--num-layers", type=int, default=4)
    tp.add_argument("--dropout", type=float, default=0.1)
    tp.add_argument("--num-steps", type=int, default=100)
    tp.add_argument("--T-trunc", type=int, default=60,
                    help="truncated diffusion steps (paper: T_trunc << T_original)")
    tp.add_argument("--epochs", type=int, default=500)
    tp.add_argument("--batch-size", type=int, default=64)
    tp.add_argument("--lr", type=float, default=3e-4)
    tp.add_argument("--weight-decay", type=float, default=1e-5)
    tp.add_argument("--log-interval", type=int, default=50)
    tp.add_argument("--cuda", action="store_true")

    # ---- generate ----
    gp = sub.add_parser("generate")
    gp.add_argument("--data-path", required=True)
    gp.add_argument("--load-model", required=True)
    gp.add_argument("--output-dir", default="generated_tracks/diffusion_baseline")
    gp.add_argument("--num-samples", type=int, default=100)
    gp.add_argument("--seq-len", type=int, default=40)
    gp.add_argument("--history-len", type=int, default=8)
    gp.add_argument("--d-model", type=int, default=256)
    gp.add_argument("--nhead", type=int, default=8)
    gp.add_argument("--num-layers", type=int, default=4)
    gp.add_argument("--dropout", type=float, default=0.1)
    gp.add_argument("--num-steps", type=int, default=100)
    gp.add_argument("--T-trunc", type=int, default=60)
    gp.add_argument("--cuda", action="store_true")

    args = parser.parse_args()
    if args.mode == "train":
        train_diffusion(args)
    elif args.mode == "generate":
        generate_diffusion(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
