"""Build paper-ready ablation tables for ICGDiffusion final_v2."""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, Tuple


def _read_summary(path: Path) -> dict:
    rows = {}
    with path.open(newline="", encoding="utf-8") as f:
        for key, value in csv.reader(f):
            try:
                rows[key] = float(value)
            except ValueError:
                rows[key] = value
    return rows


def _format(value) -> str:
    if isinstance(value, float) and math.isfinite(value):
        return f"{value:.3f}"
    return str(value)


def _escape_latex(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def build_ablation_table(method_dirs: Dict[str, Path], output_dir: Path, prefix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for method, batch_dir in method_dirs.items():
        summary_path = batch_dir / "av_validation" / "av_in_loop_summary.csv"
        if not summary_path.exists():
            raise FileNotFoundError(f"missing AV summary for {method}: {summary_path}")
        summaries[method] = _read_summary(summary_path)

    rows: Iterable[Tuple[str, str, str]] = [
        ("Danger exposure $\\uparrow$", "Danger exposure (higher is more critical)", "danger_exposure_rate"),
        ("Collision rate $\\uparrow$", "Collision rate (higher is more critical)", "collision_rate"),
        ("Low-TTC rate $\\uparrow$", "Low-TTC rate (higher is more critical)", "low_ttc_rate"),
        ("Min distance mean $\\downarrow$", "Min distance mean (lower is more critical)", "min_distance_mean"),
        ("Final deviation mean $\\downarrow$", "Final deviation mean (lower is more route-consistent)", "final_deviation_mean"),
        ("Max deceleration mean $\\uparrow$", "Max deceleration mean (higher means stronger ego response)", "max_deceleration_mean"),
        ("Route failure rate $\\downarrow$", "Route failure rate (lower is more route-consistent)", "route_failure_rate"),
    ]

    full_csv = output_dir / f"{prefix}.csv"
    with full_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric"] + list(summaries))
        for _, label, key in rows:
            writer.writerow([label] + [_format(summaries[m].get(key, math.nan)) for m in summaries])

    json_path = output_dir / f"{prefix}.json"
    json_path.write_text(json.dumps({"av_validation": summaries}, indent=2), encoding="utf-8")

    tex_path = output_dir / f"{prefix}.tex"
    col_spec = "l" + "c" * len(summaries)
    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \caption{Ablation study of ICGDiffusion-final-v2 in closed-loop AV validation.}",
        r"  \label{tab:icg-ablation-final-v2}",
        rf"  \begin{{tabular}}{{{col_spec}}}",
        r"    \toprule",
        "    Metric & " + " & ".join(_escape_latex(m) for m in summaries) + r" \\",
        r"    \midrule",
    ]
    for label_tex, _, key in rows:
        values = [_format(summaries[m].get(key, math.nan)) for m in summaries]
        lines.append("    " + label_tex + " & " + " & ".join(values) + r" \\")
    lines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table}"])
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"csv={full_csv}")
    print(f"json={json_path}")
    print(f"tex={tex_path}")


def _parse_method(value: str) -> Tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("method must be NAME=DIR")
    name, path = value.split("=", 1)
    if not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("method must be NAME=DIR")
    return name.strip(), Path(path.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ICGDiffusion final_v2 ablation tables.")
    parser.add_argument("--methods", nargs="+", type=_parse_method, required=True)
    parser.add_argument("--output-dir", default="generated_tracks/icg_diffusion_final_v2")
    parser.add_argument("--prefix", default="ablation_final_v2")
    args = parser.parse_args()

    build_ablation_table(dict(args.methods), Path(args.output_dir), args.prefix)


if __name__ == "__main__":
    main()
