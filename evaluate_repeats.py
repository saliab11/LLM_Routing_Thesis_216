"""Compare seven fresh repeats per setting against the final 216 labels."""

import argparse
from pathlib import Path

from data_io import DATA, ROOT, main_inputs, read_rows, read_score, require, write_rows
from metrics import measure, ratio, summarize

SETTINGS = {"zero-shot": 1, "cosine 1-shot": 2, "cosine 2-shot": 3, "cosine 3-shot": 4,
            "random 1-shot (seed 42)": 5}
RECOVERY_SETTING = "cosine 1-shot"


def load_repeats(reference, original):
    result = {setting: {0: {key: original[run][key] for key in reference}, **{i: {} for i in range(1, 8)}}
              for setting, run in SETTINGS.items()}
    for row in read_rows(DATA / "repeat_predictions.csv.gz"):
        setting, repeat = row["setting"], int(row["repeat"])
        key = row["scenario_id"], row["edge_id"]
        require(1 <= repeat <= 7 and key in reference and key not in result[setting][repeat],
                f"Unexpected or duplicate repeat prediction: {setting}/{repeat}/{key}")
        result[setting][repeat][key] = read_score(row["predicted_score"])
    require(all(scores.keys() == reference.keys() for group in result.values() for scores in group.values()),
            "Missing repeat observations")
    return result


def recovered_variant(original):
    runs = {i: dict(scores) for i, scores in original.items()}
    recovered = {}
    for row in read_rows(DATA / "rate_limit_recovery.csv"):
        key = row["scenario_id"], row["edge_id"]
        value = read_score(row["recovered_prediction"])
        require(key not in recovered and value is not None, f"Invalid recovery prediction: {key}")
        recovered[key] = value
    require(len(recovered) == 26 and recovered.keys() == {k for k, v in runs[7].items() if v is None},
            "Recovery must cover exactly the missing repeat 7 observations")
    runs[7].update(recovered)
    return runs


def compare_setting(reference, setting, analysis, runs):
    common = [key for key in reference if all(scores[key] is not None for scores in runs.values())]
    rows = []
    for i, scores in runs.items():
        joint = [key for key in reference if scores[key] is not None and runs[0][key] is not None]
        agreed = sum(scores[key] == runs[0][key] for key in joint)
        rows.append(dict(
            analysis=analysis, setting=setting, repeat=i, role="original" if i == 0 else "fresh_repeat",
            **measure([(truth, scores[key]) for key, truth in reference.items()]),
            common_valid_observations=len(common),
            common_valid_mae=measure([(reference[key], scores[key]) for key in common])["mae"],
            jointly_valid_observations=len(joint), exact_score_agreements=agreed, score_agreement=ratio(agreed, len(joint)),
            validity_agreements=sum((scores[key] is None) == (runs[0][key] is None) for key in reference),
        ))
    summary = []
    for field in rows[0]:
        if field in {"analysis", "setting", "repeat", "role"}:
            continue
        stats = summarize([row[field] for row in rows[1:]])
        summary.append(dict(analysis=analysis, setting=setting, metric=field, original=rows[0][field],
                            fresh_repeat_count=7, defined_repeat_count=stats["count"], fresh_mean=stats["mean"],
                            fresh_sample_sd=stats["sample_sd"], fresh_min=stats["minimum"], fresh_max=stats["maximum"]))
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    _, scopes, _, original = main_inputs()
    reference = scopes["primary_explicit_216"]
    repeats = load_repeats(reference, original)
    results, summaries = [], []
    for setting, runs in repeats.items():
        rows, summary = compare_setting(reference, setting, "as_run", runs)
        results.extend(rows)
        summaries.extend(summary)
    rows, summary = compare_setting(reference, RECOVERY_SETTING, "infrastructure_recovery",
                                    recovered_variant(repeats[RECOVERY_SETTING]))
    results.extend(rows)
    summaries.extend(summary)
    write_rows(args.output, "repeat_metrics_216", results)
    write_rows(args.output, "repeat_summary_216", summaries)
    print(f"Recalculated 35 fresh repeats and one separate quota-recovery comparison: {args.output}")


if __name__ == "__main__":
    main()
