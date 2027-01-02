"""Evaluate probability calibration for the quiz-band classifier."""
from math import isclose, log, exp


def calibration_bins(confidences, outcomes, num_bins=5):
    """Group predicted probabilities and binary correctness into equal bins."""
    if len(confidences) != len(outcomes):
        raise ValueError("confidences and outcomes must have equal length")
    if num_bins <= 0:
        raise ValueError("num_bins must be positive")
    buckets = [[] for _ in range(num_bins)]
    for confidence, outcome in zip(confidences, outcomes, strict=True):
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must lie in [0, 1]")
        index = min(int(confidence * num_bins), num_bins - 1)
        buckets[index].append((confidence, float(outcome)))
    summary = []
    for index, items in enumerate(buckets):
        low = index / num_bins
        high = (index + 1) / num_bins
        if not items:
            summary.append((low, high, 0, None, None))
            continue
        mean_conf = sum(c for c, _ in items) / len(items)
        accuracy = sum(y for _, y in items) / len(items)
        summary.append((low, high, len(items), mean_conf, accuracy))
    return summary


sample_confidences = [0.2, 0.35, 0.55, 0.85, 0.95]
sample_outcomes = [0, 0, 1, 1, 1]
sample_bins = calibration_bins(sample_confidences, sample_outcomes, num_bins=5)
assert sum(row[2] for row in sample_bins) == len(sample_confidences)
assert sample_bins[0][2] == 0
assert sample_bins[4][2] == 2
assert isclose(sample_bins[4][3], 0.9)
assert isclose(sample_bins[4][4], 1.0)
print("Calibration bins:", sample_bins)
