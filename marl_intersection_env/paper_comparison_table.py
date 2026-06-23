"""
Paper comparison table: unified evaluation across all trajectory generation methods.

Reads AV validation summaries and generated track CSVs from all methods,
produces a side-by-side paper-ready comparison table.
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _read_av_summary(summary_path: str) -> dict:
    """Read a single av_in_loop_summary.csv into a dict."""
    result = {}
    with open(summary_path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                try:
                    result[row[0]] = float(row[1])
                except ValueError:
                    result[row[0]] = row[1]
    return result


def _read_av_metrics(metrics_path: str) -> List[dict]:
    """Read per-rollout AV metrics."""
    rows = []
    with open(metrics_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def _compute_generated_stats(tracks_path: str) -> dict:
    """Compute offline statistics from generated tracks CSV."""
    from collections import defaultdict

    tracks: Dict[Tuple[str, str], Dict[int, List[dict]]] = defaultdict(lambda: defaultdict(list))
    with open(tracks_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["seed_index"], row["rollout_index"])
            tracks[key][int(row["track_id"])].append(row)

    if not tracks:
        return {}

    speeds = []
    accels = []
    jerks = []
    min_distances = []
    collisions = 0
    total_pairs = 0

    for key, agent_tracks in tracks.items():
        ids = sorted(agent_tracks.keys())
        if len(ids) < 2:
            continue
        ego_id = ids[0]
        agent_id = ids[1]
        ego_states = agent_tracks[ego_id]
        agent_states = agent_tracks[agent_id]
        ego_states.sort(key=lambda s: float(s["timestamp_ms"]))
        agent_states.sort(key=lambda s: float(s["timestamp_ms"]))

        # Speed stats from ego
        for s in ego_states:
            vx, vy = float(s["vx"]), float(s["vy"])
            speeds.append(math.sqrt(vx * vx + vy * vy))

        # Acceleration from ego
        for i in range(1, len(ego_states)):
            dt = (float(ego_states[i]["timestamp_ms"]) - float(ego_states[i - 1]["timestamp_ms"])) / 1000.0
            if dt <= 0:
                continue
            vx1, vy1 = float(ego_states[i - 1]["vx"]), float(ego_states[i - 1]["vy"])
            vx2, vy2 = float(ego_states[i]["vx"]), float(ego_states[i]["vy"])
            s1 = math.sqrt(vx1 * vx1 + vy1 * vy1)
            s2 = math.sqrt(vx2 * vx2 + vy2 * vy2)
            accels.append(abs(s2 - s1) / dt)

        # Jerk from ego
        for i in range(2, len(ego_states)):
            dt = (float(ego_states[i]["timestamp_ms"]) - float(ego_states[i - 1]["timestamp_ms"])) / 1000.0
            if dt <= 0:
                continue
            vx0, vy0 = float(ego_states[i - 2]["vx"]), float(ego_states[i - 2]["vy"])
            vx1, vy1 = float(ego_states[i - 1]["vx"]), float(ego_states[i - 1]["vy"])
            vx2, vy2 = float(ego_states[i]["vx"]), float(ego_states[i]["vy"])
            s0 = math.sqrt(vx0 * vx0 + vy0 * vy0)
            s1 = math.sqrt(vx1 * vx1 + vy1 * vy1)
            s2 = math.sqrt(vx2 * vx2 + vy2 * vy2)
            a1 = (s1 - s0) / dt
            a2 = (s2 - s1) / dt
            jerks.append(abs(a2 - a1) / dt)

        # Pairwise distance
        min_len = min(len(ego_states), len(agent_states))
        for i in range(min_len):
            ex = float(ego_states[i]["x"])
            ey = float(ego_states[i]["y"])
            ax = float(agent_states[i]["x"])
            ay = float(agent_states[i]["y"])
            d = math.sqrt((ex - ax) ** 2 + (ey - ay) ** 2)
            min_distances.append(d)
            total_pairs += 1
            if d < 3.0:  # approximate collision threshold
                collisions += 1

    return {
        "speed_mean": float(np.mean(speeds)) if speeds else math.nan,
        "speed_max": float(np.max(speeds)) if speeds else math.nan,
        "accel_mean": float(np.mean(accels)) if accels else math.nan,
        "accel_max": float(np.max(accels)) if accels else math.nan,
        "jerk_mean": float(np.mean(jerks)) if jerks else math.nan,
        "min_distance_mean": float(np.mean(min_distances)) if min_distances else math.nan,
        "min_distance_min": float(np.min(min_distances)) if min_distances else math.nan,
        "collision_fraction": collisions / total_pairs if total_pairs > 0 else 0.0,
    }


def build_table(method_dirs: Dict[str, str], output_path: str, format: str = "csv"):
    """
    Build side-by-side comparison table.

    Args:
        method_dirs: {method_name: path_to_batch_dir} mapping
        output_path: where to write the table
        format: "csv" or "latex"
    """
    all_summaries = {}
    all_offline = {}

    for method, batch_dir in method_dirs.items():
        batch_path = Path(batch_dir)
        av_dir = batch_path / "av_validation"

        # AV validation summary
        summary_path = av_dir / "av_in_loop_summary.csv"
        if summary_path.exists():
            all_summaries[method] = _read_av_summary(str(summary_path))

        # Offline generated stats
        tracks_path = batch_path / "all_generated_tracks.csv"
        if tracks_path.exists() and method not in all_offline:
            all_offline[method] = _compute_generated_stats(str(tracks_path))

    if not all_summaries:
        print("No AV validation summaries found")
        return

    methods = list(all_summaries.keys())

    # Define table rows
    metric_groups = [
        ("Safety Metrics (AV-in-the-Loop)", [
            ("danger_exposure_rate", "Danger Exposure Rate", "↑"),
            ("collision_rate", "Collision Rate", "↑"),
            ("near_miss_rate", "Near Miss Rate", "↑"),
            ("low_ttc_rate", "Low TTC Rate", "↑"),
            ("hard_brake_rate", "Hard Brake Rate", "↑"),
        ]),
        ("Ego AV Performance", [
            ("ego_failure_rate", "Ego Failure Rate", "↑"),
            ("route_failure_rate", "Route Failure Rate", "↑"),
            ("success_rate", "Success Rate", "↓"),
        ]),
        ("Distance & TTC", [
            ("min_distance_mean", "Min Distance Mean (m)", "↓"),
            ("min_distance_min", "Min Distance Min (m)", "↓"),
            ("min_ttc_mean_finite", "Min TTC Mean (s)", "↓"),
        ]),
        ("Comfort & Control", [
            ("max_deceleration_mean", "Max Deceleration Mean (m/s²)", "↑"),
            ("hard_brake_count_mean", "Hard Brake Count Mean", "↑"),
            ("emergency_brake_count_mean", "Emergency Brake Count Mean", "↑"),
            ("final_deviation_mean", "Final Deviation Mean (m)", "↑"),
        ]),
    ]

    if format == "csv":
        _write_csv_table(all_summaries, all_offline, metric_groups, output_path)
    elif format == "latex":
        _write_latex_table(all_summaries, all_offline, metric_groups, output_path)

    # Also write a JSON summary for easy reuse
    json_path = Path(output_path).with_suffix(".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"av_validation": {m: s for m, s in all_summaries.items()},
                    "offline_stats": {m: s for m, s in all_offline.items()}}, f, indent=2)

    print(f"table written to {output_path}")
    print(f"json written to {json_path}")


def _write_csv_table(summaries, offline, metric_groups, output_path):
    methods = list(summaries.keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for group_name, metrics in metric_groups:
            writer.writerow([group_name])
            writer.writerow(["Metric"] + methods)
            for key, label, direction in metrics:
                row = [label]
                for method in methods:
                    val = summaries[method].get(key, math.nan)
                    if isinstance(val, float):
                        row.append(f"{val:.4f}")
                    else:
                        row.append(str(val))
                writer.writerow(row)
            writer.writerow([])  # blank row

        # Offline stats
        if offline:
            writer.writerow(["Offline Trajectory Statistics"])
            writer.writerow(["Metric"] + methods)
            offline_keys = ["speed_mean", "speed_max", "accel_mean", "accel_max",
                          "jerk_mean", "min_distance_mean", "min_distance_min"]
            for key in offline_keys:
                row = [key]
                for method in methods:
                    val = offline.get(method, {}).get(key, math.nan)
                    if isinstance(val, float):
                        row.append(f"{val:.4f}")
                    else:
                        row.append(str(val))
                writer.writerow(row)


def _write_latex_table(summaries, offline, metric_groups, output_path):
    methods = list(summaries.keys())
    n_methods = len(methods)
    col_spec = "l" + "c" * n_methods

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{Comparison of trajectory generation methods.}")
    lines.append(r"  \label{tab:comparison}")
    lines.append(r"  \begin{tabular}{" + col_spec + "}")
    lines.append(r"    \toprule")
    lines.append(r"    & " + " & ".join(methods) + r" \\")
    lines.append(r"    \midrule")

    for group_name, metrics in metric_groups:
        lines.append(r"    \multicolumn{" + str(n_methods + 1) + r"}{l}{\textbf{" + group_name + r"}} \\")
        lines.append(r"    \midrule")
        for key, label, direction in metrics:
            vals = []
            for method in methods:
                val = summaries[method].get(key, math.nan)
                if isinstance(val, float) and math.isfinite(val):
                    vals.append(f"{val:.3f}")
                else:
                    vals.append("--")
            lines.append(r"    " + label + r" & " + " & ".join(vals) + r" \\")
        lines.append(r"    \midrule")

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Build paper comparison table")
    parser.add_argument("--methods", nargs="+", required=True,
                       help="Method names and their batch dirs: method1=path1 method2=path2")
    parser.add_argument("--output", default="paper_comparison.csv")
    parser.add_argument("--format", choices=["csv", "latex"], default="csv")
    args = parser.parse_args()

    method_dirs = {}
    for item in args.methods:
        name, path = item.split("=", 1)
        method_dirs[name] = path

    build_table(method_dirs, args.output, args.format)


if __name__ == "__main__":
    main()
