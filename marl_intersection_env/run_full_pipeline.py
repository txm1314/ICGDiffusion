"""
Complete evaluation pipeline for all trajectory generation methods.

After both TimeGAN and TTS-GAN models are trained, this script:
1. Generates trajectories from each model
2. Runs closed-loop AV validation
3. Builds the final paper comparison table
"""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET = "baseline_datasets/intersection_trajectory_windows_50x40.npz"


def run(cmd: list, desc: str = "") -> bool:
    print(f"\n{'='*60}")
    print(f"  {desc or ' '.join(cmd)}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    ok = result.returncode == 0
    print(f"  {'OK' if ok else 'FAILED'} (exit {result.returncode})")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Run complete evaluation pipeline")
    parser.add_argument("--skip-train", action="store_true", help="Skip training (models already trained)")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--methods", nargs="*", default=["timegan", "ttsgan"],
                       help="Which methods to process")
    args = parser.parse_args()

    results = {}

    for method in args.methods:
        print(f"\n{'#'*60}")
        print(f"# Processing: {method}")
        print(f"{'#'*60}")

        if method == "timegan":
            batch_dir = "generated_tracks/timegan_baseline"
            adapter = "marl_intersection_env.timegan_baseline_adapter"

            # Generate
            if not run([
                sys.executable, "-m", adapter, "generate",
                "--data-path", DATASET,
                "--output-dir", batch_dir,
                "--num-samples", str(args.num_samples),
                "--cuda",
            ], f"Generate {method} trajectories"):
                continue

        elif method == "ttsgan":
            batch_dir = "generated_tracks/ttsgan_baseline"
            adapter = "marl_intersection_env.ttsgan_baseline_adapter"

            if not run([
                sys.executable, "-m", adapter, "generate",
                "--data-path", DATASET,
                "--load-model", f"{batch_dir}/ttsgan_model.pt",
                "--output-dir", batch_dir,
                "--num-samples", str(args.num_samples),
                "--cuda",
            ], f"Generate {method} trajectories"):
                continue

        # AV Validation
        if not run([
            sys.executable, "-m", "marl_intersection_env.closed_loop_av_validation",
            "--batch-dir", batch_dir,
            "--output-dir", f"{batch_dir}/av_validation",
            "--method-name", method.upper(),
            "--max-rollouts", str(args.num_samples),
        ], f"AV validation for {method}"):
            continue

        results[method] = batch_dir

    # Build final comparison table
    if results:
        methods_arg = []
        for name, path in results.items():
            label = {"timegan": "TimeGAN", "ttsgan": "TTS-GAN"}.get(name, name)
            methods_arg.append(f"{label}={path}")

        # Include existing results
        if (PROJECT_ROOT / "generated_tracks/batch_maddpg_v5/av_validation/av_in_loop_summary.csv").exists():
            methods_arg.append("MADDPG=generated_tracks/batch_maddpg_v5")
        if (PROJECT_ROOT / "generated_tracks/diffusion_baseline/av_validation/av_in_loop_summary.csv").exists():
            methods_arg.append("DiffSCTG=generated_tracks/diffusion_baseline")

        run([
            sys.executable, "-m", "marl_intersection_env.paper_comparison_table",
            "--methods"] + methods_arg + [
            "--output", "paper_comparison_final.csv",
            "--format", "csv",
        ], "Build final comparison table")

        run([
            sys.executable, "-m", "marl_intersection_env.paper_comparison_table",
            "--methods"] + methods_arg + [
            "--output", "paper_comparison_final.tex",
            "--format", "latex",
        ], "Build LaTeX comparison table")


if __name__ == "__main__":
    main()
