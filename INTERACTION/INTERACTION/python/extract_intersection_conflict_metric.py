#!/usr/bin/env python
import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_ROOT = Path(__file__).resolve().parents[1]
TRACK_ROOT = DATA_ROOT / "recorded_trackfiles"
OUTPUT_DIR = DATA_ROOT / "intersection_metric_outputs"
PAIR_OUTPUT = OUTPUT_DIR / "intersection_conflict_pairs.csv"
TRACK_OUTPUT = OUTPUT_DIR / "intersection_track_scores.csv"
DT = 0.1
EPS = 1e-6


def segment_intersection(p1, p2, q1, q2):
    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    r = (p2[0] - p1[0], p2[1] - p1[1])
    s = (q2[0] - q1[0], q2[1] - q1[1])
    denom = cross(r, s)
    if abs(denom) < EPS:
        return None
    qp = (q1[0] - p1[0], q1[1] - p1[1])
    t = cross(qp, s) / denom
    u = cross(qp, r) / denom
    if 0 <= t <= 1 and 0 <= u <= 1:
        return p1[0] + t * r[0], p1[1] + t * r[1], t, u
    return None


def point_to_polyline_arrival(track, point):
    x = track["x"].to_numpy(float)
    y = track["y"].to_numpy(float)
    ts = track["timestamp_ms"].to_numpy(float) / 1000.0
    best_distance = np.inf
    best_time = np.nan
    best_index = -1

    for i in range(len(track) - 1):
        p1 = np.array([x[i], y[i]])
        p2 = np.array([x[i + 1], y[i + 1]])
        seg = p2 - p1
        denom = float(np.dot(seg, seg))
        if denom < EPS:
            continue
        alpha = float(np.clip(np.dot(np.array(point) - p1, seg) / denom, 0.0, 1.0))
        proj = p1 + alpha * seg
        dist = float(np.linalg.norm(np.array(point) - proj))
        if dist < best_distance:
            best_distance = dist
            best_time = ts[i] + alpha * (ts[i + 1] - ts[i])
            best_index = i

    return best_time, best_distance, best_index


def first_path_crossing(track_a, track_b, stride=10):
    a = track_a.iloc[::stride].reset_index(drop=True)
    b = track_b.iloc[::stride].reset_index(drop=True)
    best = None

    for i in range(len(a) - 1):
        p1 = (a.loc[i, "x"], a.loc[i, "y"])
        p2 = (a.loc[i + 1, "x"], a.loc[i + 1, "y"])
        for j in range(len(b) - 1):
            q1 = (b.loc[j, "x"], b.loc[j, "y"])
            q2 = (b.loc[j + 1, "x"], b.loc[j + 1, "y"])
            hit = segment_intersection(p1, p2, q1, q2)
            if hit is not None:
                x, y, _, _ = hit
                time_a, dist_a, _ = point_to_polyline_arrival(track_a, (x, y))
                time_b, dist_b, _ = point_to_polyline_arrival(track_b, (x, y))
                time_gap = abs(time_a - time_b)
                candidate = {
                    "conflict_x": x,
                    "conflict_y": y,
                    "arrival_time_a": time_a,
                    "arrival_time_b": time_b,
                    "arrival_time_gap": time_gap,
                    "conflict_point_fit_error": max(dist_a, dist_b),
                }
                if best is None or candidate["arrival_time_gap"] < best["arrival_time_gap"]:
                    best = candidate
    return best


def compute_motion_context(track, event_time):
    t = track.sort_values("timestamp_ms").copy()
    t["time_s"] = t["timestamp_ms"] / 1000.0
    t["speed"] = np.hypot(t["vx"], t["vy"])
    t["acc"] = t["speed"].diff() / DT
    t["jerk"] = t["acc"].diff() / DT
    yaw_diff = np.arctan2(np.sin(t["psi_rad"].diff()), np.cos(t["psi_rad"].diff()))
    t["yaw_rate"] = yaw_diff / DT

    window = t[(t["time_s"] >= event_time) & (t["time_s"] <= event_time + 2.0)]
    if window.empty:
        window = t
    return {
        "future_min_acc_2s": float(window["acc"].min()) if window["acc"].notna().any() else np.nan,
        "future_max_jerk_2s": float(window["jerk"].abs().max()) if window["jerk"].notna().any() else np.nan,
        "future_max_yaw_rate_2s": float(window["yaw_rate"].abs().max()) if window["yaw_rate"].notna().any() else np.nan,
    }


def pair_min_distance(track_a, track_b):
    merged = track_a[["frame_id", "x", "y"]].merge(
        track_b[["frame_id", "x", "y"]], on="frame_id", suffixes=("_a", "_b")
    )
    if merged.empty:
        return np.nan, np.nan
    dist = np.hypot(merged["x_a"] - merged["x_b"], merged["y_a"] - merged["y_b"])
    idx = int(dist.idxmin())
    return float(dist.loc[idx]), float(merged.loc[idx, "frame_id"])


def score_pair(row):
    score = 0.0
    if row["path_crossing"]:
        score += 3.0
    if pd.notna(row["arrival_time_gap"]):
        if row["arrival_time_gap"] < 1.0:
            score += 3.0
        elif row["arrival_time_gap"] < 2.0:
            score += 2.0
        elif row["arrival_time_gap"] < 3.0:
            score += 1.0
    if pd.notna(row["same_frame_min_distance"]):
        if row["same_frame_min_distance"] < 3.0:
            score += 3.0
        elif row["same_frame_min_distance"] < 6.0:
            score += 2.0
        elif row["same_frame_min_distance"] < 10.0:
            score += 1.0
    avoidance = max(abs(row.get("future_min_acc_a_2s", 0) or 0), abs(row.get("future_min_acc_b_2s", 0) or 0))
    yaw = max(row.get("future_max_yaw_rate_a_2s", 0) or 0, row.get("future_max_yaw_rate_b_2s", 0) or 0)
    jerk = max(row.get("future_max_jerk_a_2s", 0) or 0, row.get("future_max_jerk_b_2s", 0) or 0)
    if avoidance > 3.0:
        score += 1.0
    if yaw > 0.5:
        score += 1.0
    if jerk > 10.0:
        score += 1.0
    return score


def progress(current, total, label):
    pct = current / total * 100 if total else 100
    print(f"[{current}/{total}] {pct:5.1f}% {label}", flush=True)


def analyze_file(path, max_pairs_per_file):
    scenario = path.parent.name
    df = pd.read_csv(path).sort_values(["track_id", "timestamp_ms"])
    tracks = {int(k): g.reset_index(drop=True) for k, g in df.groupby("track_id") if len(g) >= 10}
    centers = []
    for track_id, track in tracks.items():
        centers.append({
            "track_id": track_id,
            "x_mean": track["x"].mean(),
            "y_mean": track["y"].mean(),
            "x_span": track["x"].max() - track["x"].min(),
            "y_span": track["y"].max() - track["y"].min(),
            "duration_s": len(track) * DT,
        })
    meta = pd.DataFrame(centers)
    if meta.empty:
        return []

    center_x = float(df["x"].median())
    center_y = float(df["y"].median())
    meta["center_distance"] = np.hypot(meta["x_mean"] - center_x, meta["y_mean"] - center_y)
    candidate_ids = meta.sort_values("center_distance").head(min(35, len(meta)))["track_id"].tolist()
    total_pairs = len(candidate_ids) * (len(candidate_ids) - 1) // 2
    progress(0, total_pairs, f"candidate pairs in {path.name}")

    rows = []
    checked = 0
    seen_pairs = 0
    for i, id_a in enumerate(candidate_ids):
        track_a = tracks[id_a]
        heading_a = math.atan2(track_a["vy"].mean(), track_a["vx"].mean())
        for id_b in candidate_ids[i + 1:]:
            seen_pairs += 1
            if seen_pairs == 1 or seen_pairs % 50 == 0 or seen_pairs == total_pairs:
                progress(seen_pairs, total_pairs, f"checked pairs in {path.name}, kept={checked}")
            track_b = tracks[id_b]
            heading_b = math.atan2(track_b["vy"].mean(), track_b["vx"].mean())
            heading_gap = abs(math.atan2(math.sin(heading_b - heading_a), math.cos(heading_b - heading_a)))
            if heading_gap < math.radians(25):
                continue
            same_frame_distance, same_frame_distance_frame = pair_min_distance(track_a, track_b)
            if pd.notna(same_frame_distance) and same_frame_distance > 25:
                continue
            crossing = first_path_crossing(track_a, track_b)
            if crossing is None and (pd.isna(same_frame_distance) or same_frame_distance > 12):
                continue

            if crossing is None:
                event_time = float(track_a["timestamp_ms"].median() / 1000.0)
                crossing = {
                    "conflict_x": np.nan,
                    "conflict_y": np.nan,
                    "arrival_time_a": np.nan,
                    "arrival_time_b": np.nan,
                    "arrival_time_gap": np.nan,
                    "conflict_point_fit_error": np.nan,
                }
                path_crossing = False
            else:
                event_time = min(crossing["arrival_time_a"], crossing["arrival_time_b"])
                path_crossing = True

            motion_a = compute_motion_context(track_a, event_time)
            motion_b = compute_motion_context(track_b, event_time)
            row = {
                "scenario_name": scenario,
                "source_file": path.name,
                "track_id_a": id_a,
                "track_id_b": id_b,
                "path_crossing": path_crossing,
                "heading_gap_rad": heading_gap,
                "same_frame_min_distance": same_frame_distance,
                "same_frame_distance_frame": same_frame_distance_frame,
                **crossing,
                "future_min_acc_a_2s": motion_a["future_min_acc_2s"],
                "future_min_acc_b_2s": motion_b["future_min_acc_2s"],
                "future_max_jerk_a_2s": motion_a["future_max_jerk_2s"],
                "future_max_jerk_b_2s": motion_b["future_max_jerk_2s"],
                "future_max_yaw_rate_a_2s": motion_a["future_max_yaw_rate_2s"],
                "future_max_yaw_rate_b_2s": motion_b["future_max_yaw_rate_2s"],
            }
            row["intersection_conflict_score"] = score_pair(row)
            rows.append(row)
            checked += 1
            if checked >= max_pairs_per_file:
                return rows
    return rows


def aggregate_track_scores(pair_df):
    rows = []
    for side in ("a", "b"):
        cols = {
            f"track_id_{side}": "track_id",
            "scenario_name": "scenario_name",
            "source_file": "source_file",
            "intersection_conflict_score": "intersection_conflict_score",
            "arrival_time_gap": "arrival_time_gap",
            "same_frame_min_distance": "same_frame_min_distance",
        }
        part = pair_df[list(cols.keys())].rename(columns=cols)
        rows.append(part)
    long_df = pd.concat(rows, ignore_index=True)
    return long_df.groupby(["scenario_name", "source_file", "track_id"]).agg(
        intersection_conflict_score_max=("intersection_conflict_score", "max"),
        conflict_pair_count=("intersection_conflict_score", "count"),
        min_arrival_time_gap=("arrival_time_gap", "min"),
        min_same_frame_distance=("same_frame_min_distance", "min"),
    ).reset_index().sort_values("intersection_conflict_score_max", ascending=False)


def plot_top_pair(pair_df):
    if pair_df.empty:
        return
    top = pair_df.sort_values("intersection_conflict_score", ascending=False).iloc[0]
    path = TRACK_ROOT / top["scenario_name"] / top["source_file"]
    df = pd.read_csv(path)
    a = df[df["track_id"] == top["track_id_a"]]
    b = df[df["track_id"] == top["track_id_b"]]
    plt.figure(figsize=(7, 7))
    plt.plot(a["x"], a["y"], color="red", linewidth=2.5, label=f"track {int(top['track_id_a'])}")
    plt.plot(b["x"], b["y"], color="blue", linewidth=2.5, label=f"track {int(top['track_id_b'])}")
    if pd.notna(top["conflict_x"]):
        plt.scatter([top["conflict_x"]], [top["conflict_y"]], color="black", s=60, label="conflict point")
    plt.axis("equal")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Top intersection conflict pair, score={top['intersection_conflict_score']:.1f}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_intersection_conflict_pair.png", dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-files", type=int, default=5)
    parser.add_argument("--max-pairs-per-file", type=int, default=120)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    files = []
    for scenario_dir in sorted(TRACK_ROOT.iterdir()):
        if scenario_dir.is_dir() and "Intersection" in scenario_dir.name:
            files.extend(sorted(scenario_dir.glob("vehicle_tracks_*.csv")))
    files = files[:args.max_files]
    if not files:
        raise FileNotFoundError("No intersection vehicle track files found.")

    all_rows = []
    for index, path in enumerate(files, start=1):
        print(f"[{index}/{len(files)}] {path.parent.name}/{path.name}", flush=True)
        all_rows.extend(analyze_file(path, args.max_pairs_per_file))

    pair_df = pd.DataFrame(all_rows)
    pair_df = pair_df.sort_values("intersection_conflict_score", ascending=False)
    pair_df.to_csv(PAIR_OUTPUT, index=False, encoding="utf-8-sig")
    track_df = aggregate_track_scores(pair_df)
    track_df.to_csv(TRACK_OUTPUT, index=False, encoding="utf-8-sig")

    plt.figure(figsize=(8, 5))
    pair_df["intersection_conflict_score"].hist(bins=range(int(pair_df["intersection_conflict_score"].max()) + 2), edgecolor="black")
    plt.xlabel("Intersection conflict score")
    plt.ylabel("Conflict pair count")
    plt.title("Intersection conflict score distribution")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "intersection_conflict_score_distribution.png", dpi=200)
    plt.close()

    plot_top_pair(pair_df)
    print(f"Saved pair-level results: {PAIR_OUTPUT}")
    print(f"Saved track-level results: {TRACK_OUTPUT}")
    print(pair_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
