"""Recalculate the final main results, subgroup tables, and retrieval comparison."""

import argparse
from pathlib import Path

from data_io import DISTRIBUTED, ROOT, main_inputs, require, write_rows
from metrics import measure, summarize


def evaluate(cases, scopes, configs, predictions):
    tables = {name: [] for name in ("main_216", "matched_mae", "category_metrics",
                                   "localized_vs_distributed_metrics", "distributed_scenario_metrics")}
    for scope, reference in scopes.items():
        common = [key for key in reference if all(run[key] is not None for run in predictions.values())]
        groups = {
            "category_metrics": {category: [k for k in reference if cases[k[0]] == category]
                                 for category in sorted(set(cases.values()))},
            "localized_vs_distributed_metrics": {
                "localized": [k for k in reference if k[0] not in DISTRIBUTED],
                "distributed": [k for k in reference if k[0] in DISTRIBUTED],
            },
            "distributed_scenario_metrics": {sid: [k for k in reference if k[0] == sid]
                                            for sid in sorted(DISTRIBUTED)},
        }
        for run, config in configs.items():
            scores = predictions[run]
            def values(keys):
                return [(reference[key], scores[key]) for key in keys]
            meta = dict(config, variant=scope)
            tables["main_216"].append(dict(meta, group="all", **measure(values(reference))))
            tables["matched_mae"].append(dict(meta, reference_observations=len(reference),
                                               common_valid_observations=len(common), mae=measure(values(common))["mae"]))
            for table, by_group in groups.items():
                tables[table].extend(dict(meta, group=group, **measure(values(keys))) for group, keys in by_group.items())
    return tables


def retrieval_comparison(rows):
    index = {(row["variant"], row["run_id"]): row for row in rows}
    output = []
    for scope in dict.fromkeys(row["variant"] for row in rows):
        for shots in (1, 2, 3):
            cosine = index[scope, shots+1]
            random_runs = [index[scope, 5+(shots-1)*3+i] for i in range(3)]
            require([r["random_seed"] for r in random_runs] == [42, 200, 2000], "Unexpected random seed order")
            for metric in (
                "mae", "rmse", "accuracy_within_1", "exact_match", "valid_predictions",
                "failed_predictions", "validity_rate", "affected_precision", "affected_recall",
                "affected_f1", "affected_false_positive_rate", "impassable_precision",
                "impassable_recall", "impassable_f1", "impassable_false_positive_rate",
            ):
                stats = summarize([r[metric] for r in random_runs])
                output.append(dict(variant=scope, shots=shots, metric=metric, minilm=cosine[metric],
                                   random_seeds="42|200|2000", **{f"random_{k}": v for k, v in stats.items()}))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    tables = evaluate(*main_inputs())
    tables["minilm_vs_random_216"] = retrieval_comparison(tables["main_216"])
    for name, rows in tables.items():
        write_rows(args.output, name, rows)
    print(f"Recalculated 17 main configurations and the no-change baseline in both scopes: {args.output}")


if __name__ == "__main__":
    main()
