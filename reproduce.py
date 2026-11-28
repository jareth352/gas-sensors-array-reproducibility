"""Recompute key results in a new directory using archived predictions or raw inputs."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
V6 = Path("acs_revision_20261006_v6_mechanism_gate/analysis")
V7 = Path("acs_revision_20261006_v7_external_validation/analysis")
ANALYSIS = Path("acs_revision_20261105_evidence/analysis")
FIGURE_SOURCES = Path("acs_revision_20261107_nature/fig4_5")


def run_step(output, path):
    print(f"Running {path.name}", flush=True)
    subprocess.run([sys.executable, "-X", "utf8", str(output / path)], cwd=output, check=True)


def refit_inputs(raw):
    inputs = {
        raw / "array16" / f"batch{batch}.dat": Path("gas+sensor+array+drift+dataset/Dataset") / f"batch{batch}.dat"
        for batch in range(1, 11)
    }
    inputs[raw / "array62/extracted_features.csv"] = Path("15681119/Dataset/extracted_features.csv")
    inputs[raw / "airquality/AirQualityUCI.csv"] = V7.parent / "data/uci360/raw/AirQualityUCI.csv"
    return inputs


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(output):
    policy = read_csv(output / ANALYSIS / "gate_benefit/main_policy_summary.csv")
    methods = ("fixed_initial_SHAP", "gate_primary_002", "historical_SHAP")
    rows = []
    for name in ("array16", "array62", "airquality5"):
        pick = {
            row["method"]: row for row in policy
            if row["dataset"] == name and row["cohort"] == "eligible_complete"
        }
        fixed, rule, shap = (pick[method] for method in methods)
        rows.append({
            "array": name,
            "channel_budget": int(rule["K"]),
            "target_count": int(rule["n_targets"]),
            "fixed_BA_pct": round(float(fixed["mean_BA_percent"]), 2),
            "rule_BA_pct": round(float(rule["mean_BA_percent"]), 2),
            "direct_SHAP_BA_pct": round(float(shap["mean_BA_percent"]), 2),
            "rule_count_below_fixed": int(rule["negative_vs_fixed_count"]),
            "direct_SHAP_count_below_fixed": int(shap["negative_vs_fixed_count"]),
            "rule_worst_difference_pp": round(float(rule["worst_gain_vs_fixed_pp"]), 2),
        })
    write_csv(output / "table_2_recomputed.csv", rows)

    if [(r["target_count"], r["fixed_BA_pct"], r["rule_BA_pct"], r["direct_SHAP_BA_pct"],
         r["rule_count_below_fixed"], r["direct_SHAP_count_below_fixed"]) for r in rows] != [
        (4, 37.54, 46.08, 48.59, 0, 0),
        (22, 47.94, 48.85, 47.18, 2, 6),
        (47, 80.41, 80.92, 81.49, 3, 16),
    ]:
        raise ValueError("Recomputed Table 2 differs from the manuscript values.")

    coverage = read_csv(output / ANALYSIS / "analytic_use/coverage_summary.csv")
    exact = [row for row in coverage if row["method"] == "reference_aware"]
    if [int(row["n_later_reference_contexts"]) for row in exact] != [8, 24, 51] or any(
        float(row["mean_abs_coverage_count_error"]) != 0 for row in exact
    ):
        raise ValueError("Equation (3) coverage check differs from Table S4.")

    estimates = read_csv(output / ANALYSIS / "uncertainty/paired_uncertainty_summary.csv")
    comparisons = {
        (r["dataset"], r["comparison"]): r for r in estimates if r["primary"] == "True"
    }
    for dataset, comparator, expected in (
        ("array16", "penalty_minus_SHAP", (6, 50.21, 43.03)),
        ("airquality5", "penalty_minus_all5", (49, 81.85, 82.28)),
    ):
        result = comparisons[dataset, comparator]
        found = (
            int(result["n_targets"]),
            round(float(result["mean_A_pct"]), 2),
            round(float(result["mean_B_pct"]), 2),
        )
        if found != expected:
            raise ValueError(f"{dataset} {comparator} differs from the manuscript values: {found}")
    print(f"Key manuscript checks passed. See {output / 'table_2_recomputed.csv'}")


def summarize_controlled_runs(output):
    source = ROOT / "evidence" / FIGURE_SOURCES / "Figure5_source.csv"
    rows = read_csv(source)
    methods = ("NoComp", "PCA-blind", "CORAL-blind", "CCA-blind", "Reselect")
    report_rows = []
    for count in (1, 2, 4, 8):
        group = [row for row in rows if int(row["k"]) == count]
        pairs = {(row["mode"], row["alpha"], row["rep"]) for row in group}
        if len(group) != 120 or len(pairs) != 120:
            raise ValueError(f"Expected 120 distinct saved perturbation trials for k={count}.")
        report_rows.append({
            "perturbed_channels": count,
            **{f"{method}_accuracy_pct": round(100 * mean(float(row[method]) for row in group), 2)
               for method in methods},
            "Reselect_minus_CORAL_pp": round(100 * mean(
                float(row["Reselect"]) - float(row["CORAL-blind"]) for row in group
            ), 2),
        })
    if [row["Reselect_minus_CORAL_pp"] for row in report_rows] != [0.40, 0.63, -11.04, -9.44]:
        raise ValueError("The paired controlled comparison differs from Figure 5b.")
    write_csv(output / "figure5_controlled_summary.csv", report_rows)


def summarize_classifier_seeds(output):
    rows = read_csv(output / V6 / "mechanism_results.csv")
    observations = {
        (int(row["classifier_seed"]), int(row["unit"]), row["method"]): float(row["balanced_accuracy"])
        for row in rows
        if row["dataset"] == "array16" and row["K"] == "4" and row["complete_classes"] == "True"
        and row["method"] in {"historical_SHAP", "diversity_SHAP_l05"}
    }
    targets = (2, 6, 7, 8, 9, 10)
    estimates = []
    for seed in (42, 43, 44):
        gain = mean(
            100 * (observations[seed, target, "diversity_SHAP_l05"] - observations[seed, target, "historical_SHAP"])
            for target in targets
        )
        estimates.append({"classifier_seed": seed, "n_batches": len(targets), "mean_paired_gain_pp": gain})
    if [round(row["mean_paired_gain_pp"], 2) for row in estimates] != [7.18, 6.71, 6.67]:
        raise ValueError("The classifier-only seed sensitivity differs from Figure 6e.")
    write_csv(output / "figure6_classifier_seed_sensitivity.csv", estimates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "prepare", "refit"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for results")
    parser.add_argument("--raw-data", type=Path, help="Raw input directory for prepare and refit")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error("--output must be outside the release directory")
    if output.exists():
        parser.error("--output already exists; choose a new directory")
    if args.mode != "verify":
        if args.raw_data is None:
            parser.error("--raw-data is required for prepare and refit")
        inputs = refit_inputs(args.raw_data.resolve())
        missing = [str(source) for source in inputs if not source.is_file()]
        if missing:
            parser.error("missing inputs:\n" + "\n".join(missing))

    shutil.copytree(ROOT / "workflow", output)
    if args.mode == "verify":
        shutil.copytree(ROOT / "evidence", output, dirs_exist_ok=True)
    else:
        for source, relative in inputs.items():
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        run_step(output, V7 / "prepare_airquality.py")
        qc = json.loads((output / V7.parent / "data/uci360/preprocessing_qc.json").read_text(encoding="utf-8"))
        if qc["valid_model_rows"] != 7344 or qc["CO_cutoffs_mg_m3"] != [1.6, 2.7]:
            raise ValueError("The field preprocessing checks differ from the manuscript.")
        if args.mode == "prepare":
            return
        run_step(output, V6 / "run_mechanism_gate.py")
        run_step(output, V6 / "audit_experiments.py")
        for file in (
            "run_sensitivity.py", "run_external.py", "run_external_controls.py",
            "correct_diagnostic_ties.py", "audit_and_summarize.py",
        ):
            run_step(output, V7 / file)
        # This auxiliary Fig. 4c comparison is a saved separate perturbation run.
        relative = Path("acs_revision_20261005_v5_p0/figures/analytic_response_check.csv")
        (output / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "evidence" / relative, output / relative)

    for step in (
        "analytic_use/run_analytic_use.py", "analytic_use/check_analytic_use.py",
        "gate_benefit/replay_gate_benefit.py", "uncertainty/analyze_uncertainty.py",
        "uncertainty/analyze_risk_frequency.py",
    ):
        run_step(output, ANALYSIS / step)
    summarize_controlled_runs(output)
    summarize_classifier_seeds(output)
    report(output)


if __name__ == "__main__":
    main()
