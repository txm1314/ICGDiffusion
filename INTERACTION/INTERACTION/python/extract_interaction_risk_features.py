#!/usr/bin/env python
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = Path(__file__).resolve().parents[1]
TRACK_ROOT = DATA_ROOT / "recorded_trackfiles"
OUTPUT_PATH = DATA_ROOT / "interaction_trajectory_risk_features.csv"
DT = 0.1
EPS = 1e-6
CLOSE_NEIGHBOR_RADIUS = 10.0
MAX_AGENTS_PER_FRAME = 60
MAX_FILES = None


def print_progress(current, total, label, width=30):
    ratio = current / total if total else 1.0
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    sys.stdout.write(f"\r[{bar}] {current}/{total} {ratio * 100:5.1f}%  {label[:70]:70}")
    sys.stdout.flush()
    if current >= total:
        sys.stdout.write("\n")
        sys.stdout.flush()


def scenario_type_from_name(name):
    if "Merging" in name:
        return "Merging"
    if "Roundabout" in name:
        return "Roundabout"
    if "Intersection" in name:
        return "Intersection"
    return "Unknown"


def country_from_name(name):
    parts = name.split("_")
    return parts[1] if len(parts) > 1 else "Unknown"


def safe_min(series):
    values = series.replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.min()) if len(values) else np.nan


def safe_max(series):
    values = series.replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.max()) if len(values) else np.nan


def angle_diff(values):
    return np.arctan2(np.sin(values.diff()), np.cos(values.diff()))


def compute_motion_features(df, scenario_name, source_file):
    rows = []
    for track_id, track in df.groupby("track_id", sort=False):
        track = track.sort_values("timestamp_ms").copy()
        speed = np.hypot(track["vx"], track["vy"])
        acc = speed.diff() / DT
        jerk = acc.diff() / DT
        yaw_rate = angle_diff(track["psi_rad"]) / DT

        rows.append({
            "scenario_name": scenario_name,
            "scenario_type": scenario_type_from_name(scenario_name),
            "country": country_from_name(scenario_name),
            "source_file": source_file,
            "track_id": int(track_id),
            "agent_type": track["agent_type"].iloc[0],
            "duration_s": len(track) * DT,
            "num_frames": int(len(track)),
            "length": float(track["length"].median()),
            "width": float(track["width"].median()),
            "speed_mean": float(speed.mean()),
            "speed_max": float(speed.max()),
            "speed_std": float(speed.std(ddof=0)),
            "acc_max": safe_max(acc),
            "acc_min": safe_min(acc),
            "acc_std": float(acc.dropna().std(ddof=0)) if acc.notna().any() else np.nan,
            "jerk_abs_max": safe_max(jerk.abs()),
            "yaw_rate_abs_max": safe_max(yaw_rate.abs()),
        })
    return pd.DataFrame(rows)


def compute_ttc_and_drac(ego, other):
    rx = other.x - ego.x
    ry = other.y - ego.y
    rvx = other.vx - ego.vx
    rvy = other.vy - ego.vy
    distance = math.hypot(rx, ry)
    relative_speed = math.hypot(rvx, rvy)
    closing_speed = -((rx * rvx + ry * rvy) / max(distance, EPS))

    if closing_speed <= 0:
        ttc = np.nan
        drac = 0.0
    else:
        ttc = distance / closing_speed
        drac = closing_speed ** 2 / max(2.0 * distance, EPS)

    bbox_distance = max(0.0, distance - 0.5 * max(float(ego.length), float(ego.width)) - 0.5 * max(float(other.length), float(other.width)))
    thw = distance / max(math.hypot(ego.vx, ego.vy), EPS)
    relative_heading = abs(math.atan2(math.sin(other.psi_rad - ego.psi_rad), math.cos(other.psi_rad - ego.psi_rad)))

    return distance, bbox_distance, ttc, drac, thw, relative_speed, relative_heading


def compute_interaction_features(df, max_agents_per_frame=MAX_AGENTS_PER_FRAME):
    track_ids = df["track_id"].unique()
    stats = {
        int(track_id): {
            "min_distance": np.inf,
            "min_bbox_distance": np.inf,
            "min_ttc": np.inf,
            "max_drac": 0.0,
            "min_thw": np.inf,
            "max_relative_speed": 0.0,
            "max_relative_heading": 0.0,
            "close_neighbor_frames": 0,
            "close_neighbors_max": 0,
            "high_risk_frames": 0,
            "nearest_agent_type": None,
        }
        for track_id in track_ids
    }

    total_frames = df["frame_id"].nunique()
    frame_step = max(1, total_frames // 20)

    for frame_index, (frame_id, frame) in enumerate(df.groupby("frame_id", sort=False), start=1):
        if frame_index == 1 or frame_index % frame_step == 0 or frame_index == total_frames:
            print_progress(frame_index, total_frames, f"frames in current file, frame_id={frame_id}")

        frame = frame.reset_index(drop=True)
        if len(frame) > max_agents_per_frame:
            frame = frame.assign(speed=np.hypot(frame["vx"], frame["vy"])).nlargest(max_agents_per_frame, "speed").drop(columns="speed").reset_index(drop=True)

        ids = frame["track_id"].astype(int).to_numpy()
        x = frame["x"].to_numpy(float)
        y = frame["y"].to_numpy(float)
        vx = frame["vx"].to_numpy(float)
        vy = frame["vy"].to_numpy(float)
        psi = frame["psi_rad"].to_numpy(float)
        length = frame["length"].to_numpy(float)
        width = frame["width"].to_numpy(float)
        agent_types = frame["agent_type"].to_numpy()
        n = len(frame)
        if n < 2:
            continue

        dx = x[None, :] - x[:, None]
        dy = y[None, :] - y[:, None]
        dvx = vx[None, :] - vx[:, None]
        dvy = vy[None, :] - vy[:, None]
        distance = np.hypot(dx, dy)
        np.fill_diagonal(distance, np.inf)

        relative_speed = np.hypot(dvx, dvy)
        closing_speed = -((dx * dvx + dy * dvy) / np.maximum(distance, EPS))
        ttc = np.where(closing_speed > 0, distance / np.maximum(closing_speed, EPS), np.nan)
        drac = np.where(closing_speed > 0, closing_speed ** 2 / np.maximum(2.0 * distance, EPS), 0.0)
        ego_radius = 0.5 * np.maximum(length, width)
        bbox_distance = np.maximum(0.0, distance - ego_radius[:, None] - ego_radius[None, :])
        thw = distance / np.maximum(np.hypot(vx, vy)[:, None], EPS)
        relative_heading = np.abs(np.arctan2(np.sin(psi[None, :] - psi[:, None]), np.cos(psi[None, :] - psi[:, None])))

        finite_distance = np.where(np.isfinite(distance), distance, np.nan)
        nearest_indices = np.nanargmin(finite_distance, axis=1)
        close_counts = np.sum(distance <= CLOSE_NEIGHBOR_RADIUS, axis=1)
        high_risk_counts = np.sum(((ttc < 3.0) & ~np.isnan(ttc)) | (bbox_distance < 2.0) | (drac > 3.0), axis=1)

        for i, track_id in enumerate(ids):
            current = stats[int(track_id)]
            nearest_idx = int(nearest_indices[i])
            nearest_distance = float(distance[i, nearest_idx])
            if nearest_distance < current["min_distance"]:
                current["min_distance"] = nearest_distance
                current["nearest_agent_type"] = agent_types[nearest_idx]
            current["min_bbox_distance"] = min(current["min_bbox_distance"], float(np.nanmin(bbox_distance[i])))
            current_min_ttc = np.nanmin(ttc[i]) if np.any(~np.isnan(ttc[i])) else np.nan
            if not np.isnan(current_min_ttc):
                current["min_ttc"] = min(current["min_ttc"], float(current_min_ttc))
            current["max_drac"] = max(current["max_drac"], float(np.nanmax(drac[i])))
            current["min_thw"] = min(current["min_thw"], float(np.nanmin(thw[i])))
            current["max_relative_speed"] = max(current["max_relative_speed"], float(np.nanmax(relative_speed[i])))
            current["max_relative_heading"] = max(current["max_relative_heading"], float(np.nanmax(relative_heading[i])))
            if close_counts[i] > 0:
                current["close_neighbor_frames"] += 1
            current["close_neighbors_max"] = max(current["close_neighbors_max"], int(close_counts[i]))
            if high_risk_counts[i] > 0:
                current["high_risk_frames"] += 1

    rows = []
    for track_id, values in stats.items():
        row = {"track_id": int(track_id)}
        for key, value in values.items():
            if isinstance(value, float) and np.isinf(value):
                value = np.nan
            row[key] = value
        rows.append(row)
    return pd.DataFrame(rows)


def score_row(row):
    score = 0
    min_ttc = row.get("min_ttc")
    min_distance = row.get("min_bbox_distance")
    max_drac = row.get("max_drac")
    jerk = row.get("jerk_abs_max")
    close_neighbors = row.get("close_neighbors_max")

    if pd.notna(min_ttc):
        if min_ttc < 1.5:
            score += 3
        elif min_ttc < 3.0:
            score += 2
        elif min_ttc < 5.0:
            score += 1

    if pd.notna(min_distance):
        if min_distance < 2.0:
            score += 3
        elif min_distance < 5.0:
            score += 2
        elif min_distance < 10.0:
            score += 1

    if pd.notna(max_drac):
        if max_drac > 6.0:
            score += 3
        elif max_drac > 3.0:
            score += 2
        elif max_drac > 1.5:
            score += 1

    if pd.notna(jerk) and jerk > 10.0:
        score += 1
    if pd.notna(close_neighbors) and close_neighbors >= 3:
        score += 1

    return score


def process_file(path, max_agents_per_frame=MAX_AGENTS_PER_FRAME):
    scenario_name = path.parent.name
    df = pd.read_csv(path)
    df = df.sort_values(["track_id", "timestamp_ms"])
    motion = compute_motion_features(df, scenario_name, path.name)
    interaction = compute_interaction_features(df, max_agents_per_frame=max_agents_per_frame)
    features = motion.merge(interaction, on="track_id", how="left")
    features["risk_score"] = features.apply(score_row, axis=1)
    return features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-files", type=int, default=MAX_FILES, help="Only process the first N vehicle track files for a quick test.")
    parser.add_argument("--max-agents-per-frame", type=int, default=MAX_AGENTS_PER_FRAME, help="Cap pairwise interaction checks per frame to keep runtime manageable.")
    args = parser.parse_args()

    files = sorted(TRACK_ROOT.glob("*/vehicle_tracks_*.csv"))
    if args.max_files is not None:
        files = files[:args.max_files]
    if not files:
        raise FileNotFoundError(f"No vehicle track files found under {TRACK_ROOT}")

    print(f"Processing {len(files)} vehicle track files. Output: {OUTPUT_PATH}", flush=True)
    all_features = []
    for index, path in enumerate(files, start=1):
        label = f"{path.parent.name}/{path.name}"
        print_progress(index, len(files), label)
        all_features.append(process_file(path, max_agents_per_frame=args.max_agents_per_frame))

    print("Merging feature tables...")
    result = pd.concat(all_features, ignore_index=True)
    result = result.sort_values(["risk_score", "max_drac", "min_ttc"], ascending=[False, False, True])
    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Saved {len(result)} trajectory rows to {OUTPUT_PATH}")
    print(result.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
