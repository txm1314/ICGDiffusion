"""
Publication-quality figures for intersection high-risk trajectory generation.
Redesigned with clean, professional styling.
"""
import csv
import math
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Font setup ────────────────────────────────────────────────────
_CN_FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
fm.fontManager.addfont(_CN_FONT_PATH)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "axes.linewidth": 0.8,
})

# ── Color palette ──────────────────────────────────────────────────
# Muted, professional palette
C_METHOD = {
    "DiffSCTG": "#2E86AB",
    "MADDPG":   "#A23B72",
    "TimeGAN":  "#F18F01",
    "TTS-GAN":  "#C73E1D",
}
METHODS = ["DiffSCTG", "MADDPG", "TimeGAN", "TTS-GAN"]

OUTPUT_DIR = Path("generated_tracks/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    path = Path("paper_comparison_final.json")
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return _csv_fallback()


def _csv_fallback():
    result = {"av_validation": {}, "offline_stats": {}}
    csv_path = Path("paper_comparison_final")
    if not csv_path.exists():
        csv_path = Path("paper_comparison_final.csv")
    if not csv_path.exists():
        return result
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        section = None
        methods = []
        for row in reader:
            if not row or not any(row):
                continue
            if row[0].startswith(("Safety", "Ego", "Distance", "Comfort")):
                section = "av"
            elif row[0].startswith("Offline"):
                section = "offline"
            elif row[0] == "Metric" and len(row) > 1:
                methods = row[1:]
            elif len(row) >= 2 and methods:
                metric = row[0]
                for ci, m in enumerate(methods):
                    if ci + 1 < len(row):
                        try:
                            val = float(row[ci + 1])
                        except ValueError:
                            val = row[ci + 1]
                        if section == "offline":
                            result["offline_stats"].setdefault(m, {})[metric] = val
                        else:
                            result["av_validation"].setdefault(m, {})[metric] = val
    return result


def _save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(OUTPUT_DIR / f"{name}.{ext}", facecolor="white", edgecolor="none")
    plt.close(fig)


def _get_colors(methods):
    return [C_METHOD[m] for m in methods if m in C_METHOD]


# ══════════════════════════════════════════════════════════════════
# FIG 1 — Safety metrics: horizontal grouped bars (clean, compact)
# ══════════════════════════════════════════════════════════════════
def fig1_safety(data):
    av = data["av_validation"]
    available = [m for m in METHODS if m in av]
    colors = _get_colors(available)

    metrics = [
        ("Danger\nExposure", "danger_exposure_rate"),
        ("Collision", "collision_rate"),
        ("Near Miss", "near_miss_rate"),
        ("Low TTC", "low_ttc_rate"),
        ("Hard Brake", "hard_brake_rate"),
    ]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(len(metrics))
    h = 0.18
    n = len(available)

    for i, method in enumerate(available):
        vals = [av[method].get(k, 0) for _, k in metrics]
        offset = (i - (n - 1) / 2) * h
        bars = ax.barh(y + offset, vals, h * 0.9, label=method,
                       color=colors[i], edgecolor="white", linewidth=0.4, zorder=3)
        for bar, val in zip(bars, vals):
            if val > 0.02:
                ax.text(min(val + 0.03, 1.02), bar.get_y() + bar.get_height() / 2,
                        f"{val:.2f}", va="center", fontsize=8, fontweight="bold", color=colors[i])

    ax.set_yticks(y)
    ax.set_yticklabels([m[0] for m in metrics], fontsize=10)
    ax.set_xlim(0, 1.15)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("Rate", fontsize=10)
    ax.legend(frameon=True, fontsize=9, loc="lower right", ncol=2)
    ax.set_title("AV-in-the-Loop Safety Metrics", fontsize=13, fontweight="bold", pad=10)
    _save(fig, "fig1_safety")
    print("  fig1 — safety horizontal bars")


# ══════════════════════════════════════════════════════════════════
# FIG 2 — Ego AV performance + distance/TTC (2-panel horizontal)
# ══════════════════════════════════════════════════════════════════
def fig2_performance(data):
    av = data["av_validation"]
    available = [m for m in METHODS if m in av]
    colors = _get_colors(available)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))

    # Panel A: Success & Failure rates
    ax = axes[0]
    metrics = ["ego_failure_rate", "route_failure_rate", "success_rate"]
    labels = ["Ego Failure", "Route Failure", "Success"]
    x = np.arange(len(metrics))
    w = 0.18
    for i, method in enumerate(available):
        vals = [av[method].get(k, 0) for k in metrics]
        offset = (i - (len(available) - 1) / 2) * w
        ax.bar(x + offset, vals, w * 0.9, label=method, color=colors[i], edgecolor="white", linewidth=0.4, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_title("AV Performance", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7, ncol=2)

    # Panel B: Distance metrics
    ax = axes[1]
    metrics = ["min_distance_mean", "min_distance_min"]
    labels = ["Min Distance\nMean (m)", "Min Distance\nMin (m)"]
    x = np.arange(len(metrics))
    for i, method in enumerate(available):
        vals = [av[method].get(k, 0) for k in metrics]
        offset = (i - (len(available) - 1) / 2) * w
        ax.bar(x + offset, vals, w * 0.9, label=method, color=colors[i], edgecolor="white", linewidth=0.4, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("Distance Metrics", fontsize=11, fontweight="bold")

    # Panel C: TTC & Deviation
    ax = axes[2]
    metrics = ["min_ttc_mean_finite", "final_deviation_mean"]
    labels = ["Min TTC\nMean (s)", "Final Deviation\nMean (m)"]
    x = np.arange(len(metrics))
    for i, method in enumerate(available):
        vals = [av[method].get(k, 0) for k in metrics]
        offset = (i - (len(available) - 1) / 2) * w
        ax.bar(x + offset, vals, w * 0.9, label=method, color=colors[i], edgecolor="white", linewidth=0.4, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("TTC & Deviation", fontsize=11, fontweight="bold")

    fig.suptitle("Ego AV Performance & Trajectory Quality", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig2_performance")
    print("  fig2 — performance 3-panel")


# ══════════════════════════════════════════════════════════════════
# FIG 3 — Physics realism (accel / jerk / speed + bound lines)
# ══════════════════════════════════════════════════════════════════
def fig3_physics(data):
    offline = data["offline_stats"]
    available = [m for m in METHODS if m in offline]
    colors = _get_colors(available)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))

    # Panel A: Max acceleration
    ax = axes[0]
    vals = [min(offline[m].get("accel_max", 0), 120) for m in available]
    bars = ax.bar(available, vals, color=colors, edgecolor="white", linewidth=0.5, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02,
                f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")
    ax.axhline(y=6.0, color="gray", linestyle="--", linewidth=1.5, alpha=0.8)
    ax.text(len(available) - 0.5, 7.0, "Physics limit: 6.0 m/s²", fontsize=8, color="gray", ha="right")
    ax.set_title("Max Acceleration (m/s²)", fontsize=11, fontweight="bold")
    ax.set_ylabel("lower = more realistic", fontsize=8, color="gray")

    # Panel B: Jerk
    ax = axes[1]
    vals = [min(offline[m].get("jerk_mean", 0), 400) for m in available]
    bars = ax.bar(available, vals, color=colors, edgecolor="white", linewidth=0.5, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02,
                f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_title("Mean Jerk (m/s³)", fontsize=11, fontweight="bold")
    ax.set_ylabel("lower = more comfortable", fontsize=8, color="gray")

    # Panel C: Max speed
    ax = axes[2]
    vals = [offline[m].get("speed_max", 0) for m in available]
    bars = ax.bar(available, vals, color=colors, edgecolor="white", linewidth=0.5, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02,
                f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")
    ax.axhline(y=15.0, color="gray", linestyle="--", linewidth=1.5, alpha=0.8)
    ax.text(len(available) - 0.5, 16.0, "Physics limit: 15.0 m/s", fontsize=8, color="gray", ha="right")
    ax.set_title("Max Speed (m/s)", fontsize=11, fontweight="bold")

    fig.suptitle("Offline Trajectory Physics Realism", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig3_physics")
    print("  fig3 — physics realism")


# ══════════════════════════════════════════════════════════════════
# FIG 4 — Training loss curve
# ══════════════════════════════════════════════════════════════════
def fig4_training():
    log_path = Path("generated_tracks/diffusion_baseline/training_log.txt")
    if not log_path.exists():
        print("  fig4 skipped (no log)")
        return

    epochs, losses = [], []
    with open(log_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3 and "epoch" in parts[0] and "loss=" in parts[2]:
                try:
                    epochs.append(int(parts[1].split("/")[0]))
                    losses.append(float(parts[2].split("=")[1]))
                except (ValueError, IndexError):
                    pass

    if not epochs:
        print("  fig4 skipped (parse fail)")
        return

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(epochs, losses, color=C_METHOD["DiffSCTG"], linewidth=2.2, zorder=3)
    ax.scatter(epochs[::10], losses[::10], color=C_METHOD["DiffSCTG"], s=12, zorder=4, alpha=0.7)

    best_idx = np.argmin(losses)
    ax.annotate(f"Best loss = {losses[best_idx]:.4f}",
                xy=(epochs[best_idx], losses[best_idx]),
                xytext=(epochs[best_idx] + 35, losses[best_idx] + 0.004),
                arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2),
                fontsize=10, fontweight="bold", color="#333333",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.8))

    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("MSE Loss", fontsize=11)
    ax.set_title("DiffSCTG Training Convergence (Truncated Diffusion, T_trunc=30)", fontsize=13, fontweight="bold")
    _save(fig, "fig4_training")
    print("  fig4 — training curve")


# ══════════════════════════════════════════════════════════════════
# FIG 5 — Trajectory overhead samples (2×2 grid, clean)
# ══════════════════════════════════════════════════════════════════
def fig5_trajectories():
    method_dirs = {
        "DiffSCTG": "generated_tracks/diffusion_baseline/all_generated_tracks.csv",
        "MADDPG": "generated_tracks/batch_maddpg_v5/all_generated_tracks.csv",
        "TimeGAN": "generated_tracks/timegan_baseline/all_generated_tracks.csv",
        "TTS-GAN": "generated_tracks/ttsgan_baseline/all_generated_tracks.csv",
    }
    seed = 0

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for ax, (name, path) in zip(axes.flat, method_dirs.items()):
        csv_path = Path(path)
        if not csv_path.exists():
            ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes, fontsize=14, color="gray")
            ax.set_title(name, fontsize=12, fontweight="bold")
            continue

        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        seed_rows = [r for r in rows if int(r["seed_index"]) == seed]
        if not seed_rows:
            seed_rows = [r for r in rows if int(r["seed_index"]) == int(rows[0]["seed_index"])]

        # Separate ego / agent by track_id
        ids = sorted(set(int(r["track_id"]) for r in seed_rows))
        if len(ids) < 2:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
            continue

        ego_id, agent_id = ids[0], ids[1]
        ego_pts = sorted([r for r in seed_rows if int(r["track_id"]) == ego_id],
                         key=lambda r: int(r["timestamp_ms"]))
        agent_pts = sorted([r for r in seed_rows if int(r["track_id"]) == agent_id],
                           key=lambda r: int(r["timestamp_ms"]))

        # Plot trajectory lines with time-based color gradient
        for pts, label, cmap_name in [(ego_pts, "Ego", "Blues"), (agent_pts, "Agent", "Reds")]:
            if not pts:
                continue
            xs = [float(r["x"]) for r in pts]
            ys = [float(r["y"]) for r in pts]
            n = len(xs)
            for i in range(n - 1):
                alpha_val = 0.35 + 0.65 * i / n
                color = C_METHOD["DiffSCTG"] if label == "Ego" else C_METHOD["TTS-GAN"]
                ax.plot(xs[i:i+2], ys[i:i+2], linewidth=2.5, alpha=alpha_val, color=color)

            # Start = circle, End = square
            ax.scatter(xs[0], ys[0], s=80, marker="o", color="white",
                       edgecolor=color, linewidth=1.5, zorder=10)
            ax.scatter(xs[-1], ys[-1], s=80, marker="s", color="white",
                       edgecolor=color, linewidth=1.5, zorder=10)

        # Draw a few car rectangles
        for pts, color in [(ego_pts, C_METHOD["DiffSCTG"]), (agent_pts, C_METHOD["TTS-GAN"])]:
            for frac in [0.0, 0.5, 1.0]:
                idx = min(int(frac * (len(pts) - 1)), len(pts) - 1)
                r = pts[idx]
                psi = float(r.get("psi_rad", 0))
                half_l = float(r.get("length", 4.5)) / 2
                half_w = float(r.get("width", 1.8)) / 2
                corners = np.array([[-half_l, -half_w], [half_l, -half_w],
                                    [half_l, half_w], [-half_l, half_w]])
                rot = np.array([[np.cos(psi), -np.sin(psi)],
                                [np.sin(psi), np.cos(psi)]])
                corners = corners @ rot.T + np.array([[float(r["x"]), float(r["y"])]])
                ax.fill(corners[:, 0], corners[:, 1], color=color, alpha=0.12, edgecolor=color, linewidth=0.6)

        ax.set_aspect("equal")
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("X (m)", fontsize=9)
        ax.set_ylabel("Y (m)", fontsize=9)
        ax.tick_params(labelsize=7)
        # legend with proxy artists
        from matplotlib.lines import Line2D
        handles = [
            Line2D([0], [0], color=C_METHOD["DiffSCTG"], lw=2.5, label="Ego"),
            Line2D([0], [0], color=C_METHOD["TTS-GAN"], lw=2.5, label="Agent"),
        ]
        ax.legend(handles=handles, fontsize=8, loc="upper right", framealpha=0.9)

    fig.suptitle("Generated Trajectory Samples — Intersection Overhead View", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig5_trajectories")
    print("  fig5 — trajectory 2x2")


# ══════════════════════════════════════════════════════════════════
# FIG 6 — DiffSCTG before/after improvement
# ══════════════════════════════════════════════════════════════════
def fig6_improvement():
    """Show the 3-iteration improvement path for DiffSCTG."""
    versions = ["v1\n(14-dim)", "v2\n(displacement)", "v3\n(+vector clamp)"]
    metrics = {
        "Collision Rate ↓": [1.00, 0.54, 0.46],
        "Danger Exposure ↓": [1.00, 0.60, 0.59],
        "Success Rate ↑": [0.00, 0.11, 0.20],
        "Min Distance (m) ↑": [0.08, 3.57, 3.84],
        "Max Accel (m/s²) ↓": [60.0, 60.0, 6.0],
        "Route Failure ↓": [0.84, 0.70, 0.58],
    }

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    colors_v = ["#D3D3D3", "#87CEEB", "#2E86AB"]

    for ax, (title, values) in zip(axes.flat, metrics.items()):
        x = np.arange(len(versions))
        bars = ax.bar(x, values, color=colors_v, edgecolor="white", linewidth=0.6, width=0.55, zorder=3)
        for bar, val in zip(bars, values):
            y_pos = bar.get_height() + max(values) * 0.03
            ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                    f"{val:.2f}" if val < 10 else f"{val:.1f}",
                    ha="center", fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(versions, fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")

        # Add improvement arrow from v1 to v3
        pct = (values[0] - values[-1]) / max(abs(values[0]), 1e-6) * 100
        if pct > 0:
            ax.annotate(f"↓{pct:.0f}%", xy=(1.5, max(values) * 0.5),
                        fontsize=10, fontweight="bold", color="green", ha="center")

    fig.suptitle("DiffSCTG Iterative Improvement: Physics Constraints Fix", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig6_improvement")
    print("  fig6 — improvement 2x3")


# ══════════════════════════════════════════════════════════════════
# FIG 7 — Radar chart (spider)
# ══════════════════════════════════════════════════════════════════
def fig7_radar(data):
    av = data["av_validation"]
    available = [m for m in METHODS if m in av]
    colors = _get_colors(available)

    # Metrics: (label, key, direction: 'max' = higher better, 'min' = lower better)
    config = [
        ("Success\nRate", "success_rate", "max"),
        ("Min\nDistance", "min_distance_mean", "max"),
        ("Low\nDanger", "danger_exposure_rate", "min"),
        ("Low\nCollision", "collision_rate", "min"),
        ("Low Route\nFailure", "route_failure_rate", "min"),
        ("Low\nHard Brake", "hard_brake_count_mean", "min"),
    ]

    labels = [c[0] for c in config]
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    for mi, method in enumerate(available):
        raw = [av[method].get(key, 0) for _, key, _ in config]
        # Normalize to [0,1] within each metric
        all_vals = [[av[m].get(key, 0) for m in available] for _, key, _ in config]
        normed = []
        for vi, (val, all_v) in enumerate(zip(raw, all_vals)):
            _, _, direction = config[vi]
            lo, hi = min(all_v), max(all_v)
            if hi == lo:
                normed.append(0.5)
            elif direction == "max":
                normed.append((val - lo) / (hi - lo))
            else:
                normed.append((hi - val) / (hi - lo))
        normed += normed[:1]

        ax.fill(angles, normed, alpha=0.06, color=colors[mi])
        ax.plot(angles, normed, "o-", linewidth=2.2, label=method, color=colors[mi], markersize=6)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.25, 0.5, 0.75])
    ax.set_yticklabels(["0.25", "0.50", "0.75"], fontsize=7, color="gray")
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=10, frameon=True)
    ax.set_title("Multi-Dimensional Comparison (normalized, higher = better)", fontsize=13, fontweight="bold", pad=22)
    _save(fig, "fig7_radar")
    print("  fig7 — radar")


# ══════════════════════════════════════════════════════════════════
# FIG 8 — Summary table as styled figure
# ══════════════════════════════════════════════════════════════════
def fig8_table(data):
    av = data["av_validation"]
    available = [m for m in METHODS if m in av]
    if not available:
        return

    rows = [
        ("Danger Exposure ↓", "danger_exposure_rate", "min"),
        ("Collision Rate ↓", "collision_rate", "min"),
        ("Near Miss Rate ↓", "near_miss_rate", "min"),
        ("Low TTC Rate ↓", "low_ttc_rate", "min"),
        ("Hard Brake Rate ↓", "hard_brake_rate", "min"),
        ("Success Rate ↑", "success_rate", "max"),
        ("Route Failure ↓", "route_failure_rate", "min"),
        ("Min Distance Mean ↑", "min_distance_mean", "max"),
        ("Min TTC Mean ↑", "min_ttc_mean_finite", "max"),
        ("Final Deviation ↓", "final_deviation_mean", "min"),
        ("Max Decel ↓", "max_deceleration_mean", "min"),
        ("Hard Brake Count ↓", "hard_brake_count_mean", "min"),
    ]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.axis("off")

    col_labels = ["Metric"] + available
    n_rows = len(rows) + 1
    n_cols = len(col_labels)

    table_data = [col_labels]
    for label, key, direction in rows:
        row_data = [label]
        vals = [av[m].get(key, 0) for m in available]
        best_idx = vals.index(max(vals)) if direction == "max" else vals.index(min(vals))
        for vi, v in enumerate(vals):
            s = f"{v:.3f}"
            if vi == best_idx:
                pass  # bold applied via cell styling below
            row_data.append(s)
        table_data.append(row_data)

    tbl = ax.table(cellText=table_data, cellLoc="center", loc="center",
                   colWidths=[0.24] + [0.17] * len(available))
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.4)

    # Header
    for ci in range(n_cols):
        cell = tbl[0, ci]
        cell.set_facecolor("#2E86AB")
        cell.set_text_props(color="white", fontweight="bold")

    # Highlight best per row
    for ri in range(1, n_rows):
        _, key, direction = rows[ri - 1]
        vals = [av[m].get(key, 0) for m in available]
        best_idx = vals.index(max(vals)) if direction == "max" else vals.index(min(vals))
        tbl[ri, best_idx + 1].set_facecolor("#D6EEF5")
        tbl[ri, best_idx + 1].set_text_props(fontweight="bold")
        # Alternate row shading
        for ci in range(1, n_cols):
            if ci != best_idx + 1:
                tbl[ri, ci].set_facecolor("#FAFAFA" if ri % 2 == 0 else "#F0F0F0")

    ax.set_title("Complete Benchmark Results", fontsize=14, fontweight="bold", y=1.03)
    _save(fig, "fig8_table")
    print("  fig8 — summary table")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    print("Generating publication-quality figures...")
    data = load_data()
    available = [m for m in METHODS if m in data.get("av_validation", {})]
    print(f"  Methods available: {available}")

    fig1_safety(data)
    fig2_performance(data)
    fig3_physics(data)
    fig4_training()
    fig5_trajectories()
    fig6_improvement()
    fig7_radar(data)
    fig8_table(data)

    print(f"\nDone → {OUTPUT_DIR.resolve()}")
    for f in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
