import argparse
import csv
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _read_csv_dicts(path: Path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _to_float(rows, key):
    values = []
    for row in rows:
        value = row.get(key, "nan")
        try:
            values.append(float(value))
        except ValueError:
            values.append(np.nan)
    return np.asarray(values, dtype=float)


def _moving_average(values, window: int = 25):
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    valid = np.isfinite(values)
    filled = np.where(valid, values, np.nanmean(values[valid]) if valid.any() else 0.0)
    return np.convolve(filled, kernel, mode="same")


def plot_training_curves(log_path: Path, output_path: Path) -> None:
    rows = _read_csv_dicts(log_path)
    episodes = _to_float(rows, "episode")
    reward = _to_float(rows, "reward_mean")
    actor_loss = _to_float(rows, "actor_loss")
    critic_loss = _to_float(rows, "critic_loss")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(episodes, reward, color="#1f77b4", alpha=0.35, label="reward_mean")
    axes[0].plot(episodes, _moving_average(reward), color="#1f77b4", linewidth=2.5, label="moving avg")
    axes[0].set_ylabel("Reward")
    axes[0].set_title("MADDPG Training Reward")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(episodes, actor_loss, color="#d62728", alpha=0.8, label="actor_loss")
    axes[1].plot(episodes, critic_loss, color="#2ca02c", alpha=0.8, label="critic_loss")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Actor/Critic Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_risk_curves(log_path: Path, output_path: Path) -> None:
    rows = _read_csv_dicts(log_path)
    episodes = _to_float(rows, "episode")
    min_distance = _to_float(rows, "min_distance")
    min_ttc = _to_float(rows, "min_ttc")
    collision = _to_float(rows, "collision")
    finite_ttc = np.where(np.isfinite(min_ttc), min_ttc, np.nan)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(episodes, min_distance, color="#ff7f0e", alpha=0.35, label="min_distance")
    axes[0].plot(episodes, _moving_average(min_distance), color="#ff7f0e", linewidth=2.5, label="moving avg")
    axes[0].set_ylabel("Distance / m")
    axes[0].set_title("Minimum Distance During Training")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(episodes, finite_ttc, color="#9467bd", alpha=0.35, label="finite min_ttc")
    axes[1].plot(episodes, _moving_average(finite_ttc), color="#9467bd", linewidth=2.5, label="moving avg")
    axes[1].set_ylabel("TTC / s")
    axes[1].set_title("Minimum TTC During Training")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    window = 50
    collision_rate = _moving_average(collision, window=window)
    axes[2].plot(episodes, collision_rate, color="#d62728", linewidth=2.3, label=f"collision rate MA-{window}")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Rate")
    axes[2].set_ylim(-0.02, 1.02)
    axes[2].set_title("Collision Frequency Trend")
    axes[2].grid(alpha=0.3)
    axes[2].legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_summary_bar(summary_path: Path, output_path: Path) -> None:
    rows = _read_csv_dicts(summary_path)
    summary = {row["metric"]: float(row["value"]) for row in rows}
    labels = ["Collision\nRate", "Off-road\nRate", "Mean Min\nDistance", "Min\nDistance", "Mean Min\nTTC", "Min\nTTC"]
    values = [
        summary.get("collision_rate", 0.0),
        summary.get("offroad_rate", 0.0),
        summary.get("min_distance_mean", 0.0),
        summary.get("min_distance_min", 0.0),
        summary.get("min_ttc_mean_finite", 0.0),
        summary.get("min_ttc_min_finite", 0.0),
    ]
    colors = ["#d62728", "#7f7f7f", "#1f77b4", "#1f77b4", "#9467bd", "#9467bd"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(labels, values, color=colors, alpha=0.88)
    ax.set_title("Batch Generation Risk Statistics")
    ax.set_ylabel("Value")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f"{value:.2f}", ha="center", va="bottom", fontsize=10)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def copy_if_exists(source: Path, destination: Path) -> None:
    if source.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect PPT-ready figures and result files in one folder.")
    parser.add_argument("--output-dir", default="ppt_assets")
    parser.add_argument("--training-log", default="runs/maddpg_intersection/training_log.csv")
    parser.add_argument("--batch-dir", default="generated_tracks/batch_maddpg_intersection_1k")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.training_log)
    batch_dir = Path(args.batch_dir)
    summary_path = batch_dir / "summary.csv"

    if log_path.exists():
        plot_training_curves(log_path, output_dir / "03_training_curves.png")
        plot_risk_curves(log_path, output_dir / "04_risk_curves.png")
        copy_if_exists(log_path, output_dir / "data" / "training_log.csv")
    if summary_path.exists():
        plot_summary_bar(summary_path, output_dir / "05_batch_summary_bar.png")
        copy_if_exists(summary_path, output_dir / "data" / "summary.csv")
    copy_if_exists(batch_dir / "metrics.csv", output_dir / "data" / "metrics.csv")
    copy_if_exists(batch_dir / "all_generated_tracks.csv", output_dir / "data" / "all_generated_tracks.csv")

    copy_if_exists(Path("generated_tracks/paper_style_intersection_full_map.png"), output_dir / "01_full_intersection_map.png")
    copy_if_exists(Path("generated_tracks/paper_style_intersection.png"), output_dir / "02_local_risk_interaction.png")
    copy_if_exists(Path("generated_tracks/maddpg_intersection_1k_eval.png"), output_dir / "06_single_eval_basic.png")

    readme = output_dir / "README.txt"
    readme.write_text(
        "PPT assets for MARL-based high-risk intersection trajectory generation.\n\n"
        "Recommended order:\n"
        "01_full_intersection_map.png - full map view.\n"
        "02_local_risk_interaction.png - local high-risk generated trajectory.\n"
        "03_training_curves.png - reward and losses.\n"
        "04_risk_curves.png - min distance, TTC, collision trend.\n"
        "05_batch_summary_bar.png - batch risk statistics.\n"
        "data/ - raw CSV logs and metrics.\n",
        encoding="utf-8",
    )
    print(f"PPT assets written to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
