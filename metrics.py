"""Shared metric definitions for the thesis tables."""

from collections import Counter
from math import sqrt
from statistics import mean, variance


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def classification(rows, threshold):
    counts = Counter((target >= threshold, score is not None and score >= threshold)
                     for target, score in rows)
    tp, fp, fn, tn = (counts[key] for key in ((True, True), (False, True), (True, False), (False, False)))
    return dict(
        observations=len(rows), actual_positive=tp+fn, predicted_positive=tp+fp,
        tp=tp, tn=tn, fp=fp, fn=fn, precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
        f1=ratio(2*tp, 2*tp+fp+fn), false_positive_rate=ratio(fp, fp+tn),
        false_negative_rate=ratio(fn, tp+fn), specificity=ratio(tn, tn+fp),
    )


def measure(rows):
    """Score (reference, prediction) pairs. None records a failed prediction."""
    valid = [(target, score) for target, score in rows if score is not None]
    errors = [abs(target-score) for target, score in valid]
    n = len(valid)
    results = dict(
        observations=len(rows), valid_predictions=n, failed_predictions=len(rows)-n,
        validity_rate=ratio(n, len(rows)), mae=ratio(sum(errors), n),
        rmse=sqrt(sum(error**2 for error in errors)/n) if n else None,
        accuracy_within_1=ratio(sum(error <= 1 for error in errors), n), exact_match=ratio(errors.count(0), n),
    )
    for kind, threshold in (("affected", 2), ("impassable", 10)):
        for suffix, subset in (("", rows), ("_valid_only", valid)):
            results.update({f"{kind}{suffix}_{key}": value
                            for key, value in classification(subset, threshold).items()})
    return results


def summarize(values):
    """Descriptive mean and sample SD over defined run-level values."""
    defined = [value for value in values if value is not None]
    return dict(
        count=len(defined), mean=mean(defined) if defined else None,
        sample_sd=sqrt(variance(defined)) if len(defined) > 1 else None,
        minimum=min(defined) if defined else None, maximum=max(defined) if defined else None,
    )
