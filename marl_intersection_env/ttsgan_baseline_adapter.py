"""
TTS-GAN baseline adapter for intersection trajectory generation.

Liu (2025) style: Transformer encoder GAN for pre-crash intersection trajectories.
Input format: (Batch, FeatureDim, 1, Length) — treats time as width dimension.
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

# Add tts-gan to path
_ttsgan_root = Path(__file__).resolve().parents[1] / "tts-gan-main" / "tts-gan-main"
if str(_ttsgan_root) not in sys.path:
    sys.path.insert(0, str(_ttsgan_root))

FEATURE_NAMES = [
    "ego_x", "ego_y", "ego_vx", "ego_vy", "ego_yaw",
    "agent_x", "agent_y", "agent_vx", "agent_vy", "agent_yaw",
    "rel_x", "rel_y", "rel_vx", "rel_vy",
]
FEATURE_DIM = len(FEATURE_NAMES)


def _install_einops_fallback() -> None:
    """Install a tiny fallback for the few einops patterns used by GANModels."""
    try:
        import einops  # noqa: F401
        import einops.layers.torch  # noqa: F401
        return
    except ImportError:
        pass

    import types

    def rearrange(x, pattern, **axes_lengths):
        if pattern == "b n (h d) -> b h n d":
            h = int(axes_lengths["h"])
            b, n, hd = x.shape
            return x.reshape(b, n, h, hd // h).permute(0, 2, 1, 3)
        if pattern == "b h n d -> b n (h d)":
            b, h, n, d = x.shape
            return x.permute(0, 2, 1, 3).reshape(b, n, h * d)
        raise NotImplementedError(f"einops fallback does not support pattern: {pattern}")

    def repeat(x, pattern, **axes_lengths):
        if pattern == "() n e -> b n e":
            b = int(axes_lengths["b"])
            return x.expand(b, -1, -1)
        raise NotImplementedError(f"einops fallback does not support pattern: {pattern}")

    def reduce(x, pattern, reduction):
        if pattern == "b n e -> b e" and reduction == "mean":
            return x.mean(dim=1)
        raise NotImplementedError(f"einops fallback does not support pattern: {pattern}")

    class Rearrange(nn.Module):
        def __init__(self, pattern, **axes_lengths):
            super().__init__()
            self.pattern = pattern
            self.axes_lengths = axes_lengths

        def forward(self, x):
            if self.pattern == "b c (h s1) (w s2) -> b (h w) (s1 s2 c)":
                s1 = int(self.axes_lengths["s1"])
                s2 = int(self.axes_lengths["s2"])
                b, c, hs1, ws2 = x.shape
                h = hs1 // s1
                w = ws2 // s2
                return x.reshape(b, c, h, s1, w, s2).permute(0, 2, 4, 3, 5, 1).reshape(b, h * w, s1 * s2 * c)
            return rearrange(x, self.pattern, **self.axes_lengths)

    class Reduce(nn.Module):
        def __init__(self, pattern, reduction):
            super().__init__()
            self.pattern = pattern
            self.reduction = reduction

        def forward(self, x):
            return reduce(x, self.pattern, self.reduction)

    einops_module = types.ModuleType("einops")
    einops_module.rearrange = rearrange
    einops_module.repeat = repeat
    einops_module.reduce = reduce
    layers_module = types.ModuleType("einops.layers")
    torch_layers_module = types.ModuleType("einops.layers.torch")
    torch_layers_module.Rearrange = Rearrange
    torch_layers_module.Reduce = Reduce
    sys.modules.setdefault("einops", einops_module)
    sys.modules.setdefault("einops.layers", layers_module)
    sys.modules.setdefault("einops.layers.torch", torch_layers_module)


def _load_windows(npz_path: str) -> np.ndarray:
    return np.load(npz_path)["windows"]


def _normalize_3d(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Min-max normalize across samples. data: (N, T, F)."""
    N, T, F = data.shape
    flat = data.reshape(-1, F)
    mins = flat.min(axis=0)
    maxs = flat.max(axis=0)
    denom = np.where(maxs - mins < 1e-8, 1.0, maxs - mins)
    return (data - mins) / denom, mins, maxs


def _denormalize(normed: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    return normed * (maxs - mins) + mins


class TTSGANAdapter:
    """Wrapper around TTS-GAN Generator for intersection trajectories."""

    def __init__(
        self,
        seq_len: int = 40,
        feature_dim: int = FEATURE_DIM,
        latent_dim: int = 100,
        embed_dim: int = 20,
        depth: int = 3,
        num_heads: int = 4,
        device: str = "cpu",
    ):
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.latent_dim = latent_dim
        self.device = device

        _install_einops_fallback()
        from GANModels import Generator
        self.generator = Generator(
            seq_len=seq_len,
            patch_size=1,
            channels=feature_dim,
            num_classes=1,
            latent_dim=latent_dim,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            forward_drop_rate=0.3,
            attn_drop_rate=0.3,
        ).to(device)

    def generate(self, batch_size: int) -> np.ndarray:
        self.generator.eval()
        with torch.no_grad():
            z = torch.randn(batch_size, self.latent_dim, device=self.device)
            out = self.generator(z)  # (B, C, 1, L)
            out = out.squeeze(2).permute(0, 2, 1)  # (B, L, C)
        return out.cpu().numpy()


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


def train_ttsgan(args):
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    windows = _load_windows(args.data_path)
    normed, mins, maxs = _normalize_3d(windows)
    normed = normed.astype(np.float32)

    adapter = TTSGANAdapter(
        seq_len=args.seq_len,
        feature_dim=FEATURE_DIM,
        latent_dim=args.latent_dim,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        device=device,
    )

    from GANModels import Discriminator
    discriminator = Discriminator(
        in_channels=FEATURE_DIM,
        patch_size=1,
        emb_size=50,
        seq_length=args.seq_len,
        depth=3,
        n_classes=1,
    ).to(device)

    gen_optim = torch.optim.AdamW(adapter.generator.parameters(), lr=args.lr, betas=(0.5, 0.9))
    disc_optim = torch.optim.AdamW(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.9))
    bce = nn.BCEWithLogitsLoss()

    dataset = torch.tensor(normed, dtype=torch.float32)
    n_samples = dataset.shape[0]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        gen_losses, disc_losses = [], []
        perm = torch.randperm(n_samples)
        for i in range(0, n_samples, args.batch_size):
            idx = perm[i:i + args.batch_size]
            real = dataset[idx].to(device)  # (B, T, F)
            batch_cur = real.shape[0]
            real_img = real.permute(0, 2, 1).unsqueeze(2)  # (B, C, 1, L)

            # Train discriminator
            z = torch.randn(batch_cur, args.latent_dim, device=device)
            with torch.no_grad():
                fake_img = adapter.generator(z)
            real_logits = discriminator(real_img)
            fake_logits = discriminator(fake_img.detach())
            real_labels = torch.ones(batch_cur, 1, device=device) * 0.9  # soft label
            fake_labels = torch.zeros(batch_cur, 1, device=device)
            disc_loss = bce(real_logits, real_labels) + bce(fake_logits, fake_labels)
            disc_optim.zero_grad()
            disc_loss.backward()
            disc_optim.step()
            disc_losses.append(disc_loss.item())

            # Train generator
            z = torch.randn(batch_cur, args.latent_dim, device=device)
            fake_img = adapter.generator(z)
            fake_logits = discriminator(fake_img)
            gen_loss = bce(fake_logits, torch.ones(batch_cur, 1, device=device))
            gen_optim.zero_grad()
            gen_loss.backward()
            gen_optim.step()
            gen_losses.append(gen_loss.item())

        if (epoch + 1) % args.log_interval == 0:
            print(f"epoch {epoch + 1:4d}/{args.epochs}  "
                  f"G={np.mean(gen_losses):.4f}  D={np.mean(disc_losses):.4f}", flush=True)

    torch.save({
        "generator": adapter.generator.state_dict(),
        "mins": mins,
        "maxs": maxs,
    }, output_dir / "ttsgan_model.pt")
    print(f"training complete, model saved to {output_dir / 'ttsgan_model.pt'}")


def generate_ttsgan(args):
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

    adapter = TTSGANAdapter(
        seq_len=args.seq_len,
        feature_dim=FEATURE_DIM,
        latent_dim=args.latent_dim,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        device=device,
    )
    adapter.generator.load_state_dict(checkpoint["generator"])
    adapter.generator.eval()

    metadata_path = Path(args.data_path).with_suffix(".csv")
    if metadata_path.exists():
        with open(metadata_path, newline="", encoding="utf-8") as f:
            metadata = list(csv.DictReader(f))
    else:
        metadata = []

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
        generated = adapter.generate(batch_size=min(args.num_samples, len(metadata) or args.num_samples))
        generated = _denormalize(generated, mins, maxs)
        # Apply physics clamping (same as DiffSCTG for fair comparison)
        from .physics_clamp import clamp_trajectory_physics
        generated = np.array([clamp_trajectory_physics(g) for g in generated])

        for idx in range(min(args.num_samples, len(metadata))):
            meta = metadata[idx]
            rows = _broadcast_states(
                seed_index=idx, rollout_index=0,
                ego_id=int(float(meta["ego_id"])),
                agent_id=int(float(meta["agent_id"])),
                trajectory=generated[idx],
                scenario=meta.get("scenario", ""),
                track_file=meta.get("track_file", ""),
                start_time_ms=int(float(meta["start_time_ms"])),
            )
            for row in rows:
                writer.writerow(row)

    print(f"generated {min(args.num_samples, len(metadata))} samples")
    print(f"tracks={all_tracks_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="TTS-GAN baseline for intersection trajectories")
    sub = parser.add_subparsers(dest="mode")

    train_p = sub.add_parser("train")
    train_p.add_argument("--data-path", required=True)
    train_p.add_argument("--output-dir", default="generated_tracks/ttsgan_baseline")
    train_p.add_argument("--seq-len", type=int, default=40)
    train_p.add_argument("--latent-dim", type=int, default=100)
    train_p.add_argument("--embed-dim", type=int, default=20)
    train_p.add_argument("--depth", type=int, default=3)
    train_p.add_argument("--num-heads", type=int, default=4)
    train_p.add_argument("--epochs", type=int, default=300)
    train_p.add_argument("--batch-size", type=int, default=64)
    train_p.add_argument("--lr", type=float, default=1e-4)
    train_p.add_argument("--log-interval", type=int, default=25)
    train_p.add_argument("--cuda", action="store_true")

    gen_p = sub.add_parser("generate")
    gen_p.add_argument("--data-path", required=True)
    gen_p.add_argument("--load-model", required=True)
    gen_p.add_argument("--output-dir", default="generated_tracks/ttsgan_baseline")
    gen_p.add_argument("--num-samples", type=int, default=100)
    gen_p.add_argument("--seq-len", type=int, default=40)
    gen_p.add_argument("--latent-dim", type=int, default=100)
    gen_p.add_argument("--embed-dim", type=int, default=20)
    gen_p.add_argument("--depth", type=int, default=3)
    gen_p.add_argument("--num-heads", type=int, default=4)
    gen_p.add_argument("--cuda", action="store_true")

    args = parser.parse_args()
    if args.mode == "train":
        train_ttsgan(args)
    elif args.mode == "generate":
        generate_ttsgan(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
