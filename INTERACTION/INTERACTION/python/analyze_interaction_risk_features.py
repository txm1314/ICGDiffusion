#!/usr/bin/env python
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA_ROOT = Path(__file__).resolve().parents[1]
FEATURE_PATH = DATA_ROOT / "interaction_trajectory_risk_features.csv"
TRACK_ROOT = DATA_ROOT / "recorded_trackfiles"
OUTPUT_DIR = DATA_ROOT / "risk_analysis_outputs"


def load_features():
    if not FEATURE_PATH.exists():
        raise FileNotFoundError(f"Feature file not found: {FEATURE_PATH}")
    return pd.read_csv(FEATURE_PATH)


def save_tables(df):
    top_cols = [
        "scenario_name", "scenario_type", "source_file", "track_id", "agent_type",
        "risk_score", "min_ttc", "min_distance", "min_bbox_distance", "max_drac",
        "min_thw", "speed_max", "acc_min", "jerk_abs_max", "close_neighbors_max",
        "high_risk_frames", "nearest_agent_type",
    ]
    top20 = df.sort_values(["risk_score", "max_drac", "min_ttc"], ascending=[False, False, True]).head(20)
    top20[top_cols].to_csv(OUTPUT_DIR / "top20_high_risk_trajectories.csv", index=False, encoding="utf-8-sig")

    scene_summary = df.groupby("scenario_type").agg(
        trajectory_count=("track_id", "count"),
        risk_score_mean=("risk_score", "mean"),
        risk_score_max=("risk_score", "max"),
        min_ttc_median=("min_ttc", "median"),
        min_bbox_distance_median=("min_bbox_distance", "median"),
        max_drac_median=("max_drac", "median"),
        high_risk_frames_mean=("high_risk_frames", "mean"),
    ).reset_index().sort_values("risk_score_mean", ascending=False)
    scene_summary.to_csv(OUTPUT_DIR / "scenario_type_risk_summary.csv", index=False, encoding="utf-8-sig")

    file_summary = df.groupby(["scenario_name", "source_file"]).agg(
        trajectory_count=("track_id", "count"),
        risk_score_mean=("risk_score", "mean"),
        risk_score_max=("risk_score", "max"),
        high_risk_trajectories=("risk_score", lambda s: int((s >= 8).sum())),
    ).reset_index().sort_values(["risk_score_mean", "risk_score_max"], ascending=[False, False])
    file_summary.to_csv(OUTPUT_DIR / "file_level_risk_summary.csv", index=False, encoding="utf-8-sig")

    return top20, scene_summary, file_summary


def save_plots(df, top20):
    plt.figure(figsize=(8, 5))
    df["risk_score"].hist(bins=range(int(df["risk_score"].max()) + 2), edgecolor="black")
    plt.xlabel("Risk score")
    plt.ylabel("Trajectory count")
    plt.title("Distribution of trajectory risk scores")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "risk_score_distribution.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    df.boxplot(column="risk_score", by="scenario_type")
    plt.suptitle("")
    plt.title("Risk score by scenario type")
    plt.xlabel("Scenario type")
    plt.ylabel("Risk score")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "risk_score_by_scenario_type.png", dpi=200)
    plt.close()

    finite_ttc = df["min_ttc"].dropna()
    finite_ttc = finite_ttc[finite_ttc <= finite_ttc.quantile(0.95)]
    plt.figure(figsize=(8, 5))
    finite_ttc.hist(bins=40, edgecolor="black")
    plt.xlabel("Min TTC (s)")
    plt.ylabel("Trajectory count")
    plt.title("Distribution of minimum TTC")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "min_ttc_distribution.png", dpi=200)
    plt.close()

    first = top20.iloc[0]
    track_path = TRACK_ROOT / first["scenario_name"] / first["source_file"]
    tracks = pd.read_csv(track_path)
    high_track = tracks[tracks["track_id"] == first["track_id"]]
    same_frames = tracks[tracks["frame_id"].isin(high_track["frame_id"])]
    neighbor_ids = same_frames[same_frames["track_id"] != first["track_id"]].copy()
    neighbor_ids["dist_to_high_track"] = neighbor_ids.apply(
        lambda row: ((high_track.loc[high_track["frame_id"] == row["frame_id"], "x"].iloc[0] - row["x"]) ** 2 +
                     (high_track.loc[high_track["frame_id"] == row["frame_id"], "y"].iloc[0] - row["y"]) ** 2) ** 0.5
        if row["frame_id"] in set(high_track["frame_id"]) else float("inf"),
        axis=1,
    )
    nearest_ids = neighbor_ids.groupby("track_id")["dist_to_high_track"].min().sort_values().head(5).index

    plt.figure(figsize=(7, 7))
    for track_id in nearest_ids:
        t = tracks[tracks["track_id"] == track_id]
        plt.plot(t["x"], t["y"], color="gray", alpha=0.5, linewidth=1)
    plt.plot(high_track["x"], high_track["y"], color="red", linewidth=2.5, label=f"High-risk track {int(first['track_id'])}")
    plt.scatter(high_track["x"].iloc[0], high_track["y"].iloc[0], color="green", s=40, label="start")
    plt.scatter(high_track["x"].iloc[-1], high_track["y"].iloc[-1], color="black", s=40, label="end")
    plt.axis("equal")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Top high-risk trajectory: {first['scenario_name']} / {first['source_file']}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top1_high_risk_trajectory.png", dpi=200)
    plt.close()


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = load_features()
    top20, scene_summary, file_summary = save_tables(df)
    save_plots(df, top20)
    print(f"Saved analysis outputs to {OUTPUT_DIR}")
    print("Top 10 high-risk trajectories:")
    print(top20[["scenario_name", "source_file", "track_id", "risk_score", "min_ttc", "min_bbox_distance", "max_drac", "high_risk_frames"]].head(10).to_string(index=False))
    print("\nScenario summary:")
    print(scene_summary.to_string(index=False))


if __name__ == "__main__":
    main()
