"""Regenerate every reported result from the frozen dataset with one command.

    python reproduce.py            # full pipeline, then print the main table
    python reproduce.py --tests    # also run the unit tests first

Steps run in dependency order; the run stops at the first failure.
Input: ml_ready_demand_and_weather.csv (committed, frozen). No data is downloaded.
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("Features, splits, baselines, Ridge, XGBoost tuning, test evaluation", "setup_and_train_model.py"),
    ("Block-bootstrap confidence intervals", "analyze_uncertainty.py"),
    ("Main result and sensitivity figures", "plot_results_figures.py"),
    ("Feature-group ablation (validation only)", "run_ablation.py"),
    ("Robustness: missing demand inputs, training history (validation only)", "run_robustness.py"),
]

MAIN_TABLE_MODELS = [
    "Naive_previous_hour",
    "Naive_previous_day",
    "Naive_previous_week",
    "Ridge",
    "XGB_Default",
    "XGB_Depth_7"
]


def run(cmd, label):
    print(f"\n=== {label} ===", flush=True)
    start = time.time()
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"FAILED: {label} (exit code {result.returncode})")
    print(f"--- done in {time.time() - start:.1f} s", flush=True)


def print_main_table():
    rows = {r["Model"]: r for r in csv.DictReader((ROOT / "results/baseline_table.csv").open())
            if r["Split"] == "test"}
    ci = {r["model"]: r for r in csv.DictReader((ROOT / "results/uncertainty/mae_confidence_intervals.csv").open())
          if r["mean_block_hours"] == "168"}
    print("\nMain result (test split, MAE in MW, 95% block-bootstrap CI with 168 h blocks)")
    print(f"{'Model':<22}{'MAE':>9}{'CI low':>10}{'CI high':>10}{'RMSE':>9}{'MAPE %':>8}")
    for name in MAIN_TABLE_MODELS:
        r, c = rows[name], ci[name]
        print(f"{name:<22}{float(r['MAE_MW']):>9.2f}{float(c['CI95_lower_MW']):>10.2f}"
              f"{float(c['CI95_upper_MW']):>10.2f}{float(r['RMSE_MW']):>9.2f}{float(r['MAPE_pct']):>8.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tests", action="store_true", help="run pytest before the pipeline")
    args = parser.parse_args()

    if not (ROOT / "ml_ready_demand_and_weather.csv").exists():
        sys.exit("Missing ml_ready_demand_and_weather.csv - see 'Data Setup' in README.md.")

    total = time.time()
    if args.tests:
        run([sys.executable, "-m", "pytest", "-q"], "Unit tests")
    for label, script in STEPS:
        run([sys.executable, script], label)

    print_main_table()
    print(f"\nAll steps finished in {time.time() - total:.1f} s. Outputs are in results/ "
          "(figures in results/figures/).")


if __name__ == "__main__":
    main()