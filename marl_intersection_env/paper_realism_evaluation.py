"""Paper-grade realism evaluation for generated interaction trajectories.

This module complements risk/AV-in-the-loop evaluation. It measures whether
generated counterfactual hazards remain physically plausible, close to the
naturalistic seed trajectory, and consistent with the map context.

Outputs:
  - per_track_realism.csv: one row per generated rollout vehicle.
  - realism_summary.csv/json: method-level metrics for paper tables.
  - realism_table.tex: compact LaTeX table.
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

for candidate in [Path(__file__).resolve().parents[1] / "INTERACTION" / "INTERACTION", Path.cwd()]:
    if (candidate / "python" / "utils" / "dataset_reader.py").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
        break

from python.utils import dataset_reader

from .map_bounds import load_map_bounds
from .risk_metrics import VehicleState, wrap_angle


DEFAULT_METRICS = [
    "speed_mean",
    "speed_p95",
    "speed_max",
    "abs_accel_mean",
    "abs_accel_p95",
    "abs_accel_max",
    "abs_jerk_mean",
    "abs_jerk_p95",
    "abs_yaw_rate_mean",
    "ade_to_anchor",
    "fde_to_anchor",
    "offroad_rate",
    "speed_violation_rate",
    "accel_violation_rate",
    "jerk_violation_rate",
]

ANCHOR_METRICS = [
    "anchor_speed_mean",
    "anchor_abs_accel_mean",
    "anchor_abs_jerk_mean",
    "anchor_abs_yaw_rate_mean",
    "speed_mean_delta_to_anchor",
    "abs_accel_mean_delta_to_anchor",
    "abs_jerk_mean_delta_to_anchor",
    "abs_yaw_rate_mean_delta_to_anchor",
]


def _finite(values: Iterable[float]) -> List[float]:
    return [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))]


def _mean(values: Iterable[float]) -> float:
    arr = np.asarray(_finite(values), dtype=float)
    return float(arr.mean()) if arr.size else math.nan


def _percentile(values: Iterable[float], q: float) -> float:
    arr = np.asarray(_finite(values), dtype=float)
    return float(np.percentile(arr, q)) if arr.size else math.nan


def _max(values: Iterable[float]) -> float:
    arr = np.asarray(_finite(values), dtype=float)
    return float(arr.max()) if arr.size else math.nan


def _rate(flags: Iterable[bool]) -> float:
    vals = [bool(flag) for flag in flags]
    return float(sum(vals) / len(vals)) if vals else math.nan


def _threshold_label(value: float) -> str:
    return f"{value:g}".replace("-", "neg").replace(".", "p")


def _parse_float_list(value: str) -> List[float]:
    result = []
    for item in value.split(","):
        item = item.strip()
        if item:
            result.append(float(item))
    if not result:
        raise ValueError("expected at least one threshold")
    return result


def _wasserstein_1d(a_values: Iterable[float], b_values: Iterable[float]) -> float:
    """Small dependency-free 1D Wasserstein distance over empirical samples."""
    a = np.sort(np.asarray(_finite(a_values), dtype=float))
    b = np.sort(np.asarray(_finite(b_values), dtype=float))
    if a.size == 0 or b.size == 0:
        return math.nan
    qs = np.linspace(0.0, 1.0, 101)
    aq = np.quantile(a, qs)
    bq = np.quantile(b, qs)
    return float(np.mean(np.abs(aq - bq)))


def _state_from_row(row: dict) -> VehicleState:
    return VehicleState(
        track_id=int(float(row["track_id"])),
        timestamp_ms=int(float(row["timestamp_ms"])),
        x=float(row["x"]),
        y=float(row["y"]),
        vx=float(row["vx"]),
        vy=float(row["vy"]),
        psi_rad=float(row["psi_rad"]),
        length=float(row.get("length") or 4.5),
        width=float(row.get("width") or 1.8),
        agent_type=row.get("agent_type", "car"),
    )


def _track_state_at(track, timestamp_ms: int, max_error_ms: int = 100) -> Optional[VehicleState]:
    if timestamp_ms in track.motion_states:
        actual = timestamp_ms
    else:
        if not track.motion_states:
            return None
        actual = min(track.motion_states, key=lambda t: abs(t - timestamp_ms))
        if abs(actual - timestamp_ms) > max_error_ms:
            return None
    motion = track.motion_states[actual]
    return VehicleState(
        track_id=int(track.track_id),
        timestamp_ms=int(actual),
        x=float(motion.x),
        y=float(motion.y),
        vx=float(motion.vx),
        vy=float(motion.vy),
        psi_rad=float(motion.psi_rad),
        length=float(getattr(track, "length", 4.5)),
        width=float(getattr(track, "width", 1.8)),
        agent_type=getattr(track, "agent_type", "car"),
    )


def _load_generated_tracks(batch_dir: Path) -> Dict[Tuple[str, str, int], dict]:
    path = batch_dir / "all_generated_tracks.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    tracks: Dict[Tuple[str, str, int], dict] = {}
    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            state = _state_from_row(row)
            key = (row["seed_index"], row["rollout_index"], state.track_id)
            if key not in tracks:
                tracks[key] = {
                    "seed_index": row["seed_index"],
                    "rollout_index": row["rollout_index"],
                    "scenario": row.get("scenario", ""),
                    "source_track_file": row["source_track_file"],
                    "ego_id": int(float(row["ego_id"])),
                    "track_id": state.track_id,
                    "states": [],
                }
            tracks[key]["states"].append(state)
    for item in tracks.values():
        item["states"].sort(key=lambda state: state.timestamp_ms)
    return tracks


def _motion_series(states: Sequence[VehicleState]) -> dict:
    speeds = [state.speed for state in states]
    abs_accels: List[float] = []
    signed_accels: List[float] = []
    abs_jerks: List[float] = []
    abs_yaw_rates: List[float] = []
    delta_vs: List[float] = []

    if len(states) >= 2:
        for prev, cur in zip(states, states[1:]):
            dt = (cur.timestamp_ms - prev.timestamp_ms) / 1000.0
            if dt <= 0:
                continue
            prev_speed = prev.speed
            cur_speed = cur.speed
            accel = (cur_speed - prev_speed) / dt
            signed_accels.append(accel)
            abs_accels.append(abs(accel))
            abs_yaw_rates.append(abs(wrap_angle(cur.psi_rad - prev.psi_rad) / dt))
            delta_vs.append(math.hypot(cur.vx - prev.vx, cur.vy - prev.vy))

    if len(signed_accels) >= 2:
        timestamps = [state.timestamp_ms for state in states]
        for i in range(len(signed_accels) - 1):
            dt = (timestamps[i + 2] - timestamps[i + 1]) / 1000.0
            if dt > 0:
                abs_jerks.append(abs((signed_accels[i + 1] - signed_accels[i]) / dt))

    return {
        "speeds": speeds,
        "abs_accels": abs_accels,
        "abs_jerks": abs_jerks,
        "abs_yaw_rates": abs_yaw_rates,
        "delta_vs": delta_vs,
    }


def _trajectory_metrics(
    states: Sequence[VehicleState],
    anchor_states: Sequence[Optional[VehicleState]],
    map_bounds,
    args,
) -> dict:
    motion = _motion_series(states)
    anchor_valid = [state for state in anchor_states if state is not None]
    anchor_motion = _motion_series(anchor_valid)
    speeds = motion["speeds"]
    abs_accels = motion["abs_accels"]
    abs_jerks = motion["abs_jerks"]
    abs_yaw_rates = motion["abs_yaw_rates"]
    anchor_speeds = anchor_motion["speeds"]
    anchor_abs_accels = anchor_motion["abs_accels"]
    anchor_abs_jerks = anchor_motion["abs_jerks"]
    anchor_abs_yaw_rates = anchor_motion["abs_yaw_rates"]

    paired_distances = []
    for gen, real in zip(states, anchor_states):
        if real is None:
            continue
        paired_distances.append(math.hypot(gen.x - real.x, gen.y - real.y))

    offroad_flags = []
    if map_bounds is not None:
        offroad_flags = [not map_bounds.contains(state.x, state.y) for state in states]

    speed_mean = _mean(speeds)
    accel_mean = _mean(abs_accels)
    jerk_mean = _mean(abs_jerks)
    yaw_rate_mean = _mean(abs_yaw_rates)
    anchor_speed_mean = _mean(anchor_speeds)
    anchor_accel_mean = _mean(anchor_abs_accels)
    anchor_jerk_mean = _mean(anchor_abs_jerks)
    anchor_yaw_rate_mean = _mean(anchor_abs_yaw_rates)

    result = {
        "num_points": len(states),
        "speed_mean": speed_mean,
        "speed_p95": _percentile(speeds, 95),
        "speed_max": _max(speeds),
        "abs_accel_mean": accel_mean,
        "abs_accel_p95": _percentile(abs_accels, 95),
        "abs_accel_max": _max(abs_accels),
        "abs_jerk_mean": jerk_mean,
        "abs_jerk_p95": _percentile(abs_jerks, 95),
        "abs_jerk_max": _max(abs_jerks),
        "abs_yaw_rate_mean": yaw_rate_mean,
        "abs_yaw_rate_p95": _percentile(abs_yaw_rates, 95),
        "abs_yaw_rate_max": _max(abs_yaw_rates),
        "delta_v_max": _max(motion["delta_vs"]),
        "anchor_speed_mean": anchor_speed_mean,
        "anchor_abs_accel_mean": anchor_accel_mean,
        "anchor_abs_jerk_mean": anchor_jerk_mean,
        "anchor_abs_yaw_rate_mean": anchor_yaw_rate_mean,
        "speed_mean_delta_to_anchor": speed_mean - anchor_speed_mean if math.isfinite(speed_mean) and math.isfinite(anchor_speed_mean) else math.nan,
        "abs_accel_mean_delta_to_anchor": accel_mean - anchor_accel_mean if math.isfinite(accel_mean) and math.isfinite(anchor_accel_mean) else math.nan,
        "abs_jerk_mean_delta_to_anchor": jerk_mean - anchor_jerk_mean if math.isfinite(jerk_mean) and math.isfinite(anchor_jerk_mean) else math.nan,
        "abs_yaw_rate_mean_delta_to_anchor": yaw_rate_mean - anchor_yaw_rate_mean if math.isfinite(yaw_rate_mean) and math.isfinite(anchor_yaw_rate_mean) else math.nan,
        "ade_to_anchor": _mean(paired_distances),
        "fde_to_anchor": paired_distances[-1] if paired_distances else math.nan,
        "anchor_coverage": len(paired_distances) / len(states) if states else math.nan,
        "offroad_rate": _rate(offroad_flags),
        "speed_violation_rate": _rate(speed > args.max_realistic_speed for speed in speeds),
        "accel_violation_rate": _rate(accel > args.max_realistic_accel for accel in abs_accels),
        "jerk_violation_rate": _rate(jerk > args.max_realistic_jerk for jerk in abs_jerks),
        "yaw_rate_violation_rate": _rate(rate > args.max_realistic_yaw_rate for rate in abs_yaw_rates),
    }
    for threshold in args.accel_thresholds:
        key = f"accel_violation_rate_at_{_threshold_label(threshold)}"
        result[key] = _rate(accel > threshold for accel in abs_accels)
    return result


def _load_map_bounds(source_track_file: str, maps_dir: Path, cache: dict, margin: float):
    scenario = Path(source_track_file).parent.name
    if scenario in cache:
        return cache[scenario]
    for suffix in [".osm_xy", ".osm"]:
        candidate = maps_dir / f"{scenario}{suffix}"
        if candidate.exists():
            cache[scenario] = load_map_bounds(str(candidate), margin=margin)
            return cache[scenario]
    cache[scenario] = None
    return None


def _anchor_states(track_cache: dict, source_track_file: str, track_id: int, states: Sequence[VehicleState]) -> List[Optional[VehicleState]]:
    if source_track_file not in track_cache:
        track_cache[source_track_file] = dataset_reader.read_tracks(source_track_file)
    tracks = track_cache[source_track_file]
    if track_id not in tracks:
        return [None for _ in states]
    track = tracks[track_id]
    return [_track_state_at(track, state.timestamp_ms) for state in states]


def _method_rows(method: str, batch_dir: Path, args) -> List[dict]:
    generated = _load_generated_tracks(batch_dir)
    track_cache: dict = {}
    map_cache: dict = {}
    rows = []
    for item in generated.values():
        states = item["states"]
        if len(states) < 2:
            continue
        anchors = _anchor_states(track_cache, item["source_track_file"], item["track_id"], states)
        bounds = _load_map_bounds(item["source_track_file"], Path(args.maps_dir), map_cache, args.map_margin)
        metrics = _trajectory_metrics(states, anchors, bounds, args)
        row = {
            "method": method,
            "seed_index": item["seed_index"],
            "rollout_index": item["rollout_index"],
            "scenario": item["scenario"],
            "ego_id": item["ego_id"],
            "track_id": item["track_id"],
            "source_track_file": item["source_track_file"],
        }
        row.update(metrics)
        rows.append(row)
    return rows


def _summarize_method(rows: List[dict]) -> dict:
    summary = {
        "num_tracks": len(rows),
        "num_points_mean": _mean(row["num_points"] for row in rows),
    }
    requested_metrics = DEFAULT_METRICS + ANCHOR_METRICS + [
        "abs_jerk_max",
        "abs_yaw_rate_p95",
        "yaw_rate_violation_rate",
        "anchor_coverage",
        "delta_v_max",
    ]
    discovered_metrics = sorted({
        key
        for row in rows
        for key, value in row.items()
        if isinstance(value, (int, float)) and key not in {"ego_id", "track_id"}
    })
    for metric in list(dict.fromkeys(requested_metrics + discovered_metrics)):
        values = [row.get(metric, math.nan) for row in rows]
        summary[f"{metric}_mean"] = _mean(values)
        summary[f"{metric}_p95"] = _percentile(values, 95)
    return summary


def _naturalism_distances(rows_by_method: Dict[str, List[dict]]) -> Dict[str, dict]:
    """Compare generated motion aggregates to their matched real anchors."""
    result = {}
    for method, rows in rows_by_method.items():
        distances = {}
        pairs = [
            ("speed_mean", "anchor_speed_mean"),
            ("abs_accel_mean", "anchor_abs_accel_mean"),
            ("abs_jerk_mean", "anchor_abs_jerk_mean"),
            ("abs_yaw_rate_mean", "anchor_abs_yaw_rate_mean"),
        ]
        for gen_metric, anchor_metric in pairs:
            distances[f"{gen_metric}_w1_to_anchor"] = _wasserstein_1d(
                [row[gen_metric] for row in rows],
                [row[anchor_metric] for row in rows],
            )
        distances["motion_w1_to_anchor_composite"] = _mean(distances.values())
        result[method] = distances
    return result


def _write_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary_csv(path: Path, summaries: Dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    methods = list(summaries)
    keys = sorted({key for summary in summaries.values() for key in summary})
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric"] + methods)
        for key in keys:
            row = [key]
            for method in methods:
                value = summaries[method].get(key, math.nan)
                row.append(f"{value:.6g}" if isinstance(value, float) and math.isfinite(value) else value)
            writer.writerow(row)


def _latex_value(value) -> str:
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return "--"
    value = float(value)
    if abs(value) < 0.01 and value != 0:
        return f"{value:.2e}"
    return f"{value:.3f}"


def _write_latex_table(path: Path, summaries: Dict[str, dict]) -> None:
    methods = list(summaries)
    rows = [
        ("Speed mean (m/s)", "speed_mean_mean"),
        ("Speed p95 (m/s)", "speed_p95_mean"),
        ("Accel. p95 (m/s$^2$)", "abs_accel_p95_mean"),
        ("Jerk p95 (m/s$^3$)", "abs_jerk_p95_mean"),
        ("Yaw-rate p95 (rad/s)", "abs_yaw_rate_p95_mean"),
        ("ADE to anchor (m)", "ade_to_anchor_mean"),
        ("FDE to anchor (m)", "fde_to_anchor_mean"),
        ("Speed delta to anchor (m/s)", "speed_mean_delta_to_anchor_mean"),
        ("Accel. delta to anchor (m/s$^2$)", "abs_accel_mean_delta_to_anchor_mean"),
        ("Off-road rate", "offroad_rate_mean"),
        ("Speed violation", "speed_violation_rate_mean"),
        ("Accel. violation", "accel_violation_rate_mean"),
        ("Accel. violation @4 m/s$^2$", "accel_violation_rate_at_4_mean"),
        ("Accel. violation @6 m/s$^2$", "accel_violation_rate_at_6_mean"),
        ("Accel. violation @8 m/s$^2$", "accel_violation_rate_at_8_mean"),
        ("Motion W1 to anchor", "motion_w1_to_anchor_composite"),
    ]
    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \caption{Realism evaluation of generated counterfactual trajectories.}",
        r"  \label{tab:realism-evaluation}",
        r"  \begin{tabular}{l" + "c" * len(methods) + r"}",
        r"    \toprule",
        "    Metric & " + " & ".join(methods) + r" \\",
        r"    \midrule",
    ]
    for label, key in rows:
        values = [_latex_value(summaries[method].get(key, math.nan)) for method in methods]
        lines.append(f"    {label} & " + " & ".join(values) + r" \\")
    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def _parse_methods(values: Sequence[str]) -> Dict[str, Path]:
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"expected METHOD=DIR, got {value!r}")
        name, directory = value.split("=", 1)
        result[name] = Path(directory)
    return result


def evaluate(args) -> None:
    method_dirs = _parse_methods(args.methods)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows_by_method: Dict[str, List[dict]] = {}
    all_rows: List[dict] = []
    for method, batch_dir in method_dirs.items():
        rows = _method_rows(method, batch_dir, args)
        rows_by_method[method] = rows
        all_rows.extend(rows)

    summaries = {method: _summarize_method(rows) for method, rows in rows_by_method.items()}
    for method, distances in _naturalism_distances(rows_by_method).items():
        summaries[method].update(distances)

    _write_csv(output_dir / "per_track_realism.csv", all_rows)
    _write_summary_csv(output_dir / "realism_summary.csv", summaries)
    with open(output_dir / "realism_summary.json", "w", encoding="utf-8") as file:
        json.dump({"methods": summaries, "thresholds": {
            "max_realistic_speed": args.max_realistic_speed,
            "max_realistic_accel": args.max_realistic_accel,
            "accel_thresholds": args.accel_thresholds,
            "max_realistic_jerk": args.max_realistic_jerk,
            "max_realistic_yaw_rate": args.max_realistic_yaw_rate,
        }}, file, indent=2)
    _write_latex_table(output_dir / "realism_table.tex", summaries)

    print(f"per_track={str((output_dir / 'per_track_realism.csv').resolve())}")
    print(f"summary={str((output_dir / 'realism_summary.csv').resolve())}")
    print(f"latex={str((output_dir / 'realism_table.tex').resolve())}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper-grade realism evaluation for generated trajectories.")
    parser.add_argument("--methods", nargs="+", required=True,
                        help="Method mappings, e.g. realistic=generated_tracks/icg_realistic")
    parser.add_argument("--output-dir", default="generated_tracks/realism_evaluation")
    parser.add_argument("--maps-dir", default="INTERACTION/INTERACTION/maps")
    parser.add_argument("--map-margin", type=float, default=8.0)
    parser.add_argument("--max-realistic-speed", type=float, default=15.0)
    parser.add_argument("--max-realistic-accel", type=float, default=6.0)
    parser.add_argument("--accel-thresholds", type=_parse_float_list, default=_parse_float_list("3,4,5,6,8"),
                        help="Comma-separated acceleration thresholds for sensitivity analysis.")
    parser.add_argument("--max-realistic-jerk", type=float, default=40.0)
    parser.add_argument("--max-realistic-yaw-rate", type=float, default=1.2)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
