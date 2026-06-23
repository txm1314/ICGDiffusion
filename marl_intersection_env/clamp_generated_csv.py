"""
Apply physics velocity-vector clamping to any all_generated_tracks.csv.
Reads CSV → groups by (seed, rollout, track_id) → clamps per trajectory → rewrites.
Usage: python -m marl_intersection_env.clamp_generated_csv <path_to_csv>
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

MAX_SPEED = 15.0
MAX_ACCEL = 3.0
MAX_DECEL = 6.0
DT = 0.1
MAX_DV_ACCEL = MAX_ACCEL * DT   # 0.3 m/s
MAX_DV_DECEL = MAX_DECEL * DT   # 0.6 m/s


def clamp_csv(input_path: str, output_path: str = None):
    in_path = Path(input_path)
    if output_path is None:
        out_path = in_path
    else:
        out_path = Path(output_path)

    # Read
    with open(in_path, newline="", encoding="utf-8") as f:
        fieldnames = f.readline().strip().split(",")
        f.seek(0)
        reader = csv.DictReader(f)
        all_rows = list(reader)

    # Group by trajectory
    trajs: Dict[tuple, List[dict]] = defaultdict(list)
    for r in all_rows:
        key = (int(r["seed_index"]), int(r["rollout_index"]), int(r["track_id"]))
        trajs[key].append(r)

    # Clamp each trajectory
    total_clamped = 0
    total_steps = 0
    for pts in trajs.values():
        pts.sort(key=lambda p: int(p["timestamp_ms"]))

        prev_vx = float(pts[0]["vx"])
        prev_vy = float(pts[0]["vy"])

        for i in range(len(pts)):
            raw_vx = float(pts[i]["vx"])
            raw_vy = float(pts[i]["vy"])

            # Speed cap
            speed = math.sqrt(raw_vx * raw_vx + raw_vy * raw_vy)
            if speed > MAX_SPEED:
                scale = MAX_SPEED / speed
                raw_vx *= scale
                raw_vy *= scale

            # Velocity vector change clamp
            dvx = raw_vx - prev_vx
            dvy = raw_vy - prev_vy
            dv = math.sqrt(dvx * dvx + dvy * dvy)
            prev_speed = math.sqrt(prev_vx * prev_vx + prev_vy * prev_vy)

            if dv > 1e-9:
                if prev_speed > 0.01:
                    dv_along = (dvx * prev_vx + dvy * prev_vy) / prev_speed
                    max_dv = MAX_DV_ACCEL if dv_along > 0 else MAX_DV_DECEL
                else:
                    max_dv = MAX_DV_ACCEL

                if dv > max_dv:
                    total_clamped += 1
                    raw_vx = prev_vx + dvx * max_dv / dv
                    raw_vy = prev_vy + dvy * max_dv / dv

            # Reconstruct position from clamped velocity
            if i > 0:
                prev_ts = int(pts[i - 1]["timestamp_ms"])
                curr_ts = int(pts[i]["timestamp_ms"])
                dt_actual = (curr_ts - prev_ts) / 1000.0
                if dt_actual <= 0:
                    dt_actual = DT
                pts[i]["x"] = str(float(pts[i - 1]["x"]) + raw_vx * dt_actual)
                pts[i]["y"] = str(float(pts[i - 1]["y"]) + raw_vy * dt_actual)

            # Update psi_rad from velocity direction
            speed = math.sqrt(raw_vx * raw_vx + raw_vy * raw_vy)
            if speed > 0.05:
                pts[i]["psi_rad"] = str(math.atan2(raw_vy, raw_vx))
            elif i > 0:
                pts[i]["psi_rad"] = pts[i - 1]["psi_rad"]

            pts[i]["vx"] = str(raw_vx)
            pts[i]["vy"] = str(raw_vy)
            prev_vx = raw_vx
            prev_vy = raw_vy
            total_steps += 1

    # Reconstruct all rows in original order
    clamped_rows = []
    for r in all_rows:
        clamped_rows.append(r)

    print(f"Clamped {total_clamped}/{total_steps} steps ({100*total_clamped/max(total_steps,1):.1f}%)")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(clamped_rows)

    print(f"Written → {out_path.resolve()}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python clamp_generated_csv.py <path_to_all_generated_tracks.csv> [output_path]")
        sys.exit(1)
    clamp_csv(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
