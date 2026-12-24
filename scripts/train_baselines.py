"""Train the baseline and uncertainty-aware models on the fixed split.

    python scripts/train_baselines.py [--config configs/default.yaml]

Fits each configured model on the training partition, reports MAE / RMSE / R²
on validation and test, and -- for models that produce a predictive standard
deviation -- runs the uncertainty diagnostics and writes the calibration
figures.
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from _common import (
    configure_logging,
    environment_metadata,
    load_config,
    resolve,
    write_json,
)

from molecular_al import plots
from molecular_al.evaluation import regression_metrics
from molecular_al.features import FEATURE_NAMES
from molecular_al.models import build_model
from molecular_al.splits import make_split, scaffold_overlap
from molecular_al.uncertainty import evaluate_uncertainty

LOGGER = logging.getLogger("train_baselines")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    configure_logging(args.verbose)
    config = load_config(args.config)

    prepared_path = resolve(config["data"]["prepared_path"])
    if not prepared_path.exists():
        parser.error(
            f"{prepared_path} not found. Run scripts/prepare_data.py first."
        )
    frame = pd.read_csv(prepared_path)

    split_config = config["split"]
    split = make_split(
        frame,
        kind=split_config["kind"],
        frac_train=split_config["frac_train"],
        frac_validation=split_config["frac_validation"],
        frac_test=split_config["frac_test"],
        seed=split_config["seed"],
    )

    overlap = scaffold_overlap(frame, split)
    LOGGER.info("Scaffolds shared between train and test: %d", overlap)
    if split.kind.endswith("scaffold") and overlap:
        raise AssertionError(
            f"Scaffold split leaked {overlap} scaffold(s) across train/test."
        )

    feature_columns = [c for c in FEATURE_NAMES if c in frame.columns]
    X = frame[feature_columns].to_numpy(float)
    y = frame["target"].to_numpy(float)

    partitions = {
        "train": (X[split.train], y[split.train]),
        "validation": (X[split.validation], y[split.validation]),
        "test": (X[split.test], y[split.test]),
    }

    figures_dir = resolve(config["output"]["figures_dir"])
    coverage_levels = tuple(config["baselines"].get("coverage_levels", (0.68, 0.95)))
    n_bins = int(config["baselines"].get("uncertainty_bins", 5))

    results: dict[str, dict] = {}
    rows: list[dict] = []

    for model_name in config["baselines"]["models"]:
        LOGGER.info("Fitting %s on %d training molecules", model_name, len(split.train))
        model = build_model(model_name, seed=split_config["seed"])
        model.fit(*partitions["train"])

        entry: dict = {"metrics": {}}
        for partition_name in ("train", "validation", "test"):
            X_part, y_part = partitions[partition_name]
            if len(y_part) == 0:
                continue
            metrics = regression_metrics(y_part, model.predict(X_part))
            entry["metrics"][partition_name] = metrics.as_dict()
            rows.append({"model": model_name, "partition": partition_name, **metrics.as_dict()})

        if model.provides_uncertainty:
            X_test, y_test = partitions["test"]
            test_mean, test_std = model.predict_with_std(X_test)
            report = evaluate_uncertainty(
                y_test, test_mean, test_std, levels=coverage_levels, n_bins=n_bins
            )
            entry["uncertainty"] = report.as_dict()
            entry["uncertainty_kind"] = model.uncertainty_kind

            plots.plot_error_vs_uncertainty(
                y_test,
                test_mean,
                test_std,
                figures_dir / f"error_vs_uncertainty_{model_name}.png",
                binned=report.binned_error_by_uncertainty,
                title=f"{model_name}: absolute error vs predicted uncertainty",
            )
            plots.plot_calibration(
                report.coverage,
                figures_dir / f"calibration_{model_name}.png",
                title=f"{model_name}: interval coverage (test)",
            )

        plots.plot_parity(
            partitions["test"][1],
            model.predict(partitions["test"][0]),
            figures_dir / f"parity_{model_name}.png",
            title=f"{model_name}: test set predictions",
        )

        results[model_name] = entry

    table = pd.DataFrame(rows)
    reports_dir = resolve(config["output"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(reports_dir / "baseline_metrics.csv", index=False)

    write_json(
        {
            "split": {"kind": split.kind, "seed": split.seed, "sizes": split.sizes,
                      "train_test_scaffold_overlap": overlap},
            "feature_columns": feature_columns,
            "results": results,
            "environment": environment_metadata(),
        },
        reports_dir / "baseline_results.json",
    )

    print()
    print(f"Split ({split.kind}): {split.sizes}")
    print()
    test_table = table[table["partition"] == "test"].set_index("model")
    print("Test-set performance")
    print(test_table[["mae", "rmse", "r2"]].round(3).to_string())
    print()
    for model_name, entry in results.items():
        if "uncertainty" not in entry:
            continue
        unc = entry["uncertainty"]
        print(f"{model_name} uncertainty ({entry['uncertainty_kind']}):")
        print(f"  Spearman(|error|, std) = {unc['spearman_abs_error_vs_std']:+.3f} "
              f"(p = {unc['spearman_pvalue']:.1e})")
        for level, value in sorted(unc["coverage"].items()):
            width = unc["mean_interval_width"][level]
            print(f"  {level}% interval: coverage {value:.3f}, mean width {width:.2f}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
