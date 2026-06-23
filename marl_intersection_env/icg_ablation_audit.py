"""Audit ICGDiffusion ablation evidence.

This script checks the claims needed for a method section:

- physical risk refinement is necessary for danger;
- automatic profile selector is necessary for realism/control;
- extreme anchor quota is necessary for the closest-conflict tail;
- the full automatic method still beats external baselines.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict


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


def _check(rows, name: str, metric: str, lhs: float, rhs: float, relation: str) -> None:
    if relation == ">":
        passed = lhs > rhs
    elif relation == ">=":
        passed = lhs >= rhs
    elif relation == "<":
        passed = lhs < rhs
    elif relation == "<=":
        passed = lhs <= rhs
    else:
        raise ValueError(relation)
    rows.append({
        "claim": name,
        "metric": metric,
        "lhs": lhs,
        "relation": relation,
        "rhs": rhs,
        "pass": int(passed),
    })


def audit(args) -> None:
    full = _read_summary(args.full)
    no_risk = _read_summary(args.no_risk_refine)
    no_selector = _read_summary(args.no_profile_selector)
    no_extreme = _read_summary(args.no_extreme_quota)
    baselines = {name: _read_summary(path) for name, path in (item.split("=", 1) for item in args.baselines)}

    rows = []
    _check(rows, "risk_refinement_increases_danger", "danger_exposure_rate",
           full["danger_exposure_rate"], no_risk["danger_exposure_rate"], ">")
    _check(rows, "risk_refinement_increases_collision", "collision_rate",
           full["collision_rate"], no_risk["collision_rate"], ">")
    _check(rows, "risk_refinement_reduces_ttc", "min_ttc_mean_finite",
           full["min_ttc_mean_finite"], no_risk["min_ttc_mean_finite"], "<")
    _check(rows, "profile_selector_reduces_route_failure", "route_failure_rate",
           full["route_failure_rate"], no_selector["route_failure_rate"], "<")
    _check(rows, "profile_selector_reduces_final_deviation", "final_deviation_mean",
           full["final_deviation_mean"], no_selector["final_deviation_mean"], "<")
    _check(rows, "extreme_quota_reduces_min_distance_tail", "min_distance_min",
           full["min_distance_min"], no_extreme["min_distance_min"], "<")

    higher_metrics = ["danger_exposure_rate", "collision_rate", "near_miss_rate", "low_ttc_rate", "hard_brake_rate"]
    lower_metrics = ["route_failure_rate", "min_distance_mean", "min_distance_min", "min_ttc_mean_finite", "final_deviation_mean"]
    for metric in higher_metrics:
        best_baseline = max(float(summary[metric]) for summary in baselines.values())
        _check(rows, "full_auto_beats_baselines", metric, full[metric], best_baseline, ">=")
    for metric in lower_metrics:
        best_baseline = min(float(summary[metric]) for summary in baselines.values())
        _check(rows, "full_auto_beats_baselines", metric, full[metric], best_baseline, "<=")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "icg_ablation_audit.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["claim", "metric", "lhs", "relation", "rhs", "pass"])
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / "icg_ablation_audit.json"
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump({
            "all_pass": all(bool(row["pass"]) for row in rows),
            "checks": rows,
        }, file, indent=2)

    print(f"audit_csv={csv_path.resolve()}")
    print(f"audit_json={json_path.resolve()}")
    print(f"all_pass={all(bool(row['pass']) for row in rows)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ICGDiffusion ablation evidence.")
    parser.add_argument("--full", required=True)
    parser.add_argument("--no-risk-refine", required=True)
    parser.add_argument("--no-profile-selector", required=True)
    parser.add_argument("--no-extreme-quota", required=True)
    parser.add_argument("--baselines", nargs="+", required=True)
    parser.add_argument("--output-dir", default="generated_tracks/icg_ablation_audit")
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
