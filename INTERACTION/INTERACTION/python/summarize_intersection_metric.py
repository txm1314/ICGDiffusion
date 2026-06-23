#!/usr/bin/env python
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA_ROOT = Path(__file__).resolve().parents[1]
TRACK_ROOT = DATA_ROOT / "recorded_trackfiles"
OUTPUT_DIR = DATA_ROOT / "intersection_metric_outputs"
PAIR_PATH = OUTPUT_DIR / "intersection_conflict_pairs.csv"
TRACK_PATH = OUTPUT_DIR / "intersection_track_scores.csv"


def plot_pair(row, rank):
    path = TRACK_ROOT / row["scenario_name"] / row["source_file"]
    df = pd.read_csv(path)
    a = df[df["track_id"] == row["track_id_a"]]
    b = df[df["track_id"] == row["track_id_b"]]

    plt.figure(figsize=(7, 7))
    plt.plot(a["x"], a["y"], color="red", linewidth=2.5, label=f"track {int(row['track_id_a'])}")
    plt.plot(b["x"], b["y"], color="blue", linewidth=2.5, label=f"track {int(row['track_id_b'])}")
    plt.scatter(a["x"].iloc[0], a["y"].iloc[0], color="red", marker="o", s=35)
    plt.scatter(b["x"].iloc[0], b["y"].iloc[0], color="blue", marker="o", s=35)
    if pd.notna(row["conflict_x"]):
        plt.scatter([row["conflict_x"]], [row["conflict_y"]], color="black", s=70, label="conflict point")
    plt.axis("equal")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(
        f"Rank {rank}: score={row['intersection_conflict_score']:.1f}, "
        f"gap={row['arrival_time_gap']:.2f}s, dist={row['same_frame_min_distance']:.2f}m"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"top_pair_{rank:02d}.png", dpi=200)
    plt.close()


def main():
    pairs = pd.read_csv(PAIR_PATH)
    tracks = pd.read_csv(TRACK_PATH)
    pairs = pairs.sort_values(
        ["intersection_conflict_score", "path_crossing", "same_frame_min_distance", "arrival_time_gap"],
        ascending=[False, False, True, True],
    )

    top10 = pairs.head(10).copy()
    top10.to_csv(OUTPUT_DIR / "top10_intersection_conflict_pairs.csv", index=False, encoding="utf-8-sig")
    for rank, (_, row) in enumerate(top10.iterrows(), start=1):
        plot_pair(row, rank)

    low = pairs[pairs["intersection_conflict_score"] <= 2].head(30)
    high = pairs[pairs["intersection_conflict_score"] >= 5]
    comparison = pd.DataFrame([
        {
            "group": "high_score_ge_5",
            "count": len(high),
            "path_crossing_ratio": high["path_crossing"].mean(),
            "arrival_time_gap_median": high["arrival_time_gap"].median(),
            "same_frame_min_distance_median": high["same_frame_min_distance"].median(),
            "future_min_acc_min": min(high["future_min_acc_a_2s"].min(), high["future_min_acc_b_2s"].min()),
            "future_jerk_max": max(high["future_max_jerk_a_2s"].max(), high["future_max_jerk_b_2s"].max()),
        },
        {
            "group": "low_score_le_2",
            "count": len(low),
            "path_crossing_ratio": low["path_crossing"].mean(),
            "arrival_time_gap_median": low["arrival_time_gap"].median(),
            "same_frame_min_distance_median": low["same_frame_min_distance"].median(),
            "future_min_acc_min": min(low["future_min_acc_a_2s"].min(), low["future_min_acc_b_2s"].min()),
            "future_jerk_max": max(low["future_max_jerk_a_2s"].max(), low["future_max_jerk_b_2s"].max()),
        },
    ])
    comparison.to_csv(OUTPUT_DIR / "high_low_score_comparison.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(8, 5))
    pairs["intersection_conflict_score"].value_counts().sort_index().plot(kind="bar", edgecolor="black")
    plt.xlabel("Intersection conflict score")
    plt.ylabel("Conflict pair count")
    plt.title("Intersection conflict score counts")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "intersection_conflict_score_counts.png", dpi=200)
    plt.close()

    summary = {
        "pair_count": len(pairs),
        "track_count": len(tracks),
        "high_score_ge_5_count": int((pairs["intersection_conflict_score"] >= 5).sum()),
        "max_score": float(pairs["intersection_conflict_score"].max()),
        "top_pair_scenario": top10.iloc[0]["scenario_name"],
        "top_pair_file": top10.iloc[0]["source_file"],
        "top_pair_track_a": int(top10.iloc[0]["track_id_a"]),
        "top_pair_track_b": int(top10.iloc[0]["track_id_b"]),
        "top_pair_score": float(top10.iloc[0]["intersection_conflict_score"]),
    }
    pd.DataFrame([summary]).to_csv(OUTPUT_DIR / "intersection_metric_summary.csv", index=False, encoding="utf-8-sig")
    print("Saved Top-10 plots and summary outputs.")
    print(pd.DataFrame([summary]).to_string(index=False))
    print("\nHigh/low comparison:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
