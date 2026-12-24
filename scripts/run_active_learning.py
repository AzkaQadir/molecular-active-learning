"""Run the simulated active-learning comparison.

    python scripts/run_active_learning.py [--config configs/default.yaml]
                                          [--model gpr] [--seeds 0 1 2]
                                          [--strategies random uncertainty]

Command-line arguments override the matching config values, so the config file
stays the record of the canonical experiment while quick variations remain easy.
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
from molecular_al.active_learning import ActiveLearningConfig, run_experiment
from molecular_al.evaluation import compare_strategies, summarise_learning_curves
from molecular_al.features import FEATURE_NAMES
from molecular_al.splits import make_split, scaffold_overlap

LOGGER = logging.getLogger("run_active_learning")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default=None, help="Override active_learning.model")
    parser.add_argument("--strategies", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--n-rounds", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--n-initial", type=int, default=None)
    parser.add_argument("--tag", default=None, help="Suffix for output filenames.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    configure_logging(args.verbose)
    config = load_config(args.config)

    prepared_path = resolve(config["data"]["prepared_path"])
    if not prepared_path.exists():
        parser.error(f"{prepared_path} not found. Run scripts/prepare_data.py first.")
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
    if split.kind.endswith("scaffold") and overlap:
        raise AssertionError(f"Scaffold split leaked {overlap} scaffold(s) across train/test.")

    feature_columns = [c for c in FEATURE_NAMES if c in frame.columns]
    X = frame[feature_columns].to_numpy(float)
    y = frame["target"].to_numpy(float)

    al_config_dict = dict(config["active_learning"])
    if args.model:
        al_config_dict["model"] = args.model
    if args.strategies:
        al_config_dict["strategies"] = args.strategies
    if args.seeds:
        al_config_dict["seeds"] = args.seeds
    if args.n_rounds is not None:
        al_config_dict["n_rounds"] = args.n_rounds
    if args.batch_size is not None:
        al_config_dict["batch_size"] = args.batch_size
    if args.n_initial is not None:
        al_config_dict["n_initial"] = args.n_initial

    al_config = ActiveLearningConfig(**al_config_dict)
    LOGGER.info(
        "Model=%s strategies=%s seeds=%s budget=%d of %d training molecules",
        al_config.model,
        al_config.strategies,
        al_config.seeds,
        al_config.label_budget(),
        len(split.train),
    )

    curves = run_experiment(
        X[split.train],
        y[split.train],
        X[split.test],
        y[split.test],
        al_config,
    )

    summary = summarise_learning_curves(curves)
    metric = config["output"].get("metric", "rmse")
    comparison = (
        compare_strategies(summary, metric=metric, baseline="random")
        if "random" in al_config.strategies and len(al_config.strategies) > 1
        else pd.DataFrame()
    )

    tag = f"_{args.tag}" if args.tag else ""
    reports_dir = resolve(config["output"]["reports_dir"])
    figures_dir = resolve(config["output"]["figures_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    curves.to_csv(reports_dir / f"al_curves{tag}.csv", index=False)
    summary.to_csv(reports_dir / f"al_summary{tag}.csv", index=False)
    if not comparison.empty:
        comparison.to_csv(reports_dir / f"al_comparison{tag}.csv", index=False)

    for metric_name in ("rmse", "mae", "r2"):
        if f"{metric_name}_mean" in summary.columns:
            plots.plot_learning_curves(
                summary,
                figures_dir / f"learning_curve_{metric_name}{tag}.png",
                metric=metric_name,
                title=f"{al_config.model.upper()}: test {metric_name.upper()} vs label budget",
            )

    write_json(
        {
            "config": al_config_dict,
            "split": {"kind": split.kind, "seed": split.seed, "sizes": split.sizes},
            "feature_columns": feature_columns,
            "environment": environment_metadata(),
        },
        reports_dir / f"al_run_metadata{tag}.json",
    )

    final_round = summary["round"].max()
    final = summary[summary["round"] == final_round].set_index("strategy")
    print()
    print(f"Final round ({int(final['n_labelled'].iloc[0])} labelled molecules), "
          f"mean ± SD over {int(final['n_seeds'].iloc[0])} seeds:")
    for strategy, row in final.iterrows():
        print(f"  {strategy:<22} RMSE {row['rmse_mean']:.3f} ± {row['rmse_std']:.3f}   "
              f"MAE {row['mae_mean']:.3f}   R² {row['r2_mean']:.3f}")

    if not comparison.empty:
        last = comparison[comparison["round"] == final_round]
        print()
        print(f"Versus random acquisition at the final round ({metric.upper()}):")
        for _, row in last.iterrows():
            direction = "better" if row["delta"] < 0 else "worse"
            print(f"  {row['strategy']:<22} {row['delta']:+.3f} ({direction}), "
                  f"{abs(row['delta_in_baseline_sds']):.2f} baseline SDs")
        print()
        print("  A gap under ~1 baseline SD is not evidence of a real difference.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
