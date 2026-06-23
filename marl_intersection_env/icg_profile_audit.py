"""Audit ICGDiffusion controllability profiles.

The audit has two jobs:

1. Check whether named ICG profiles form an ordered controllability curve.
2. Check whether a chosen ICG profile beats existing baselines on the
   project AV-in-the-loop metrics under metric-specific directions.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List


HIGHER_IS_STRONGER = {
    "danger_exposure_rate",
    "collision_rate",
    "near_miss_rate",
    "low_ttc_rate",
    "hard_brake_rate",
    "ego_failure_rate",
    "max_deceleration_mean",
    "hard_brake_count_mean",
    "emergency_brake_count_mean",
}

LOWER_IS_STRONGER = {
    "route_failure_rate",
    "success_rate",
    "min_distance_mean",
    "min_distance_min",
    "min_ttc_mean_finite",
    "final_deviation_mean",
}

CONTROL_INCREASING = [
    "danger_exposure_rate",
    "collision_rate",
    "near_miss_rate",
    "low_ttc_rate",
    "hard_brake_rate",
    "route_failure_rate",
    "final_deviation_mean",
]

CONTROL_DECREASING = [
    "min_distance_mean",
    "min_distance_min",
    "min_ttc_mean_finite",
]


def _read_summary(batch_dir: str) -> Dict[str, float]:
    path = Path(batch_dir) / "av_validation" / "av_in_loop_summary.csv"
    result: Dict[str, float] = {}
    with open(path, newline="", encoding="utf-8") as file:
        for key, value in csv.reader(file):
            if key == "metric":
                continue
            try:
                result[key] = float(value)
            except ValueError:
                result[key] = value
    return result


def _parse_mapping(values: Iterable[str]) -> Dict[str, str]:
    result = {}
    for item in values:
        if "=" not in item:
            raise ValueError(f"expected NAME=DIR, got {item!r}")
        name, directory = item.split("=", 1)
        result[name] = directory
    return result


def _monotonic(values: List[float], increasing: bool) -> bool:
    pairs = zip(values, values[1:])
    if increasing:
        return all(a <= b for a, b in pairs)
    return all(a >= b for a, b in pairs)


def audit(args) -> None:
    profile_dirs = _parse_mapping(args.profiles)
    baseline_dirs = _parse_mapping(args.baselines)
    profiles = {name: _read_summary(directory) for name, directory in profile_dirs.items()}
    baselines = {name: _read_summary(directory) for name, directory in baseline_dirs.items()}

    rows = []
    ordered_names = list(profile_dirs.keys())
    for metric in CONTROL_INCREASING:
        values = [float(profiles[name][metric]) for name in ordered_names]
        rows.append({
            "check_type": "profile_monotonic",
            "metric": metric,
            "direction": "increasing",
            "values": " ".join(f"{value:.6g}" for value in values),
            "pass": int(_monotonic(values, increasing=True)),
        })
    for metric in CONTROL_DECREASING:
        values = [float(profiles[name][metric]) for name in ordered_names]
        rows.append({
            "check_type": "profile_monotonic",
            "metric": metric,
            "direction": "decreasing",
            "values": " ".join(f"{value:.6g}" for value in values),
            "pass": int(_monotonic(values, increasing=False)),
        })

    selected = profiles[args.selected_profile]
    for metric in sorted(HIGHER_IS_STRONGER | LOWER_IS_STRONGER):
        higher = metric in HIGHER_IS_STRONGER
        selected_value = float(selected[metric])
        baseline_values = [float(summary[metric]) for summary in baselines.values()]
        best_baseline = max(baseline_values) if higher else min(baseline_values)
        passed = selected_value >= best_baseline if higher else selected_value <= best_baseline
        rows.append({
            "check_type": "selected_vs_baselines",
            "metric": metric,
            "direction": "higher" if higher else "lower",
            "values": f"{selected_value:.6g} vs {best_baseline:.6g}",
            "pass": int(passed),
        })

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "icg_profile_audit.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["check_type", "metric", "direction", "values", "pass"])
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / "icg_profile_audit.json"
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump({
            "profiles": profiles,
            "baselines": baselines,
            "selected_profile": args.selected_profile,
            "all_pass": all(bool(row["pass"]) for row in rows),
            "checks": rows,
        }, file, indent=2)

    print(f"audit_csv={csv_path.resolve()}")
    print(f"audit_json={json_path.resolve()}")
    print(f"all_pass={all(bool(row['pass']) for row in rows)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ICGDiffusion profile controllability and baseline dominance.")
    parser.add_argument("--profiles", nargs="+", required=True,
                        help="Ordered profile mappings, e.g. realistic=DIR balanced=DIR attack=DIR")
    parser.add_argument("--baselines", nargs="+", required=True,
                        help="Baseline mappings, e.g. DiffSCTG=DIR TimeGAN=DIR")
    parser.add_argument("--selected-profile", default="balanced",
                        help="Profile name to compare against baselines.")
    parser.add_argument("--output-dir", default="generated_tracks/icg_profile_audit")
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
