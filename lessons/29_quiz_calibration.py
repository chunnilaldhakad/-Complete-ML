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


def expected_calibration_error(bins):
    """Weighted mean absolute gap between accuracy and confidence."""
    total = sum(count for _, _, count, _, _ in bins)
    if total == 0:
        return 0.0
    return sum((count / total) * abs(acc - conf)
               for _, _, count, conf, acc in bins if count > 0)


perfect_bins = calibration_bins([0.25, 0.25, 0.75, 0.75], [1, 0, 1, 1], num_bins=2)
# Bin [0, 0.5): conf=0.25, acc=0.50 (gap 0.25). Bin [0.5, 1.0]: conf=0.75, acc=1.00 (gap 0.25).
assert isclose(expected_calibration_error(perfect_bins), 0.25)
exact_bins = calibration_bins([0.5, 0.5, 0.9, 0.9], [1, 0, 1, 1], num_bins=2)
# All four values >= 0.5 land in bin [0.5, 1.0]: conf=0.70, acc=0.75 (gap 0.05).
assert isclose(expected_calibration_error(exact_bins), 0.05)
zero_gap_bins = calibration_bins([0.5, 0.5, 1.0, 1.0], [1, 0, 1, 1], num_bins=2)
assert isclose(expected_calibration_error(zero_gap_bins), 0.0)
print("Sample ECE:", round(expected_calibration_error(sample_bins), 4))


def max_calibration_error(bins):
    """Largest absolute gap between accuracy and confidence across nonempty bins."""
    gaps = [abs(acc - conf) for _, _, count, conf, acc in bins if count > 0]
    return max(gaps, default=0.0)


skewed_conf = [0.5] * 8 + [0.95, 0.95]
skewed_out = [1, 0] * 4 + [0, 0]
skewed_bins = calibration_bins(skewed_conf, skewed_out, num_bins=5)
skewed_ece = expected_calibration_error(skewed_bins)
skewed_mce = max_calibration_error(skewed_bins)
assert isclose(skewed_ece, 0.19)
assert isclose(skewed_mce, 0.95)
assert skewed_mce > skewed_ece
print("Skewed ECE vs MCE:", round(skewed_ece, 3), round(skewed_mce, 3))


def multiclass_brier_score(probs, label):
    """Sum of squared errors between predicted probabilities and the one-hot label."""
    if not isclose(sum(probs), 1.0, abs_tol=1e-9):
        raise ValueError("probabilities must sum to 1")
    return sum((p - (1.0 if i == label else 0.0)) ** 2 for i, p in enumerate(probs))


assert isclose(multiclass_brier_score([1.0, 0.0, 0.0], 0), 0.0)
assert isclose(multiclass_brier_score([0.0, 1.0, 0.0], 0), 2.0)
assert multiclass_brier_score([0.8, 0.1, 0.1], 0) < multiclass_brier_score([0.5, 0.3, 0.2], 0)
assert multiclass_brier_score([0.1, 0.8, 0.1], 0) > multiclass_brier_score([0.4, 0.5, 0.1], 0)
print("Brier (confident right vs wrong):",
      round(multiclass_brier_score([0.8, 0.1, 0.1], 0), 3),
      round(multiclass_brier_score([0.1, 0.8, 0.1], 0), 3))


def mean_brier(prob_rows, labels):
    return sum(multiclass_brier_score(p, y) for p, y in zip(prob_rows, labels, strict=True)) / len(labels)


# Training band labels from lesson 28: two below 65, three 65-74, one 75+.
train_labels = [0, 1, 1, 2, 0, 1]
uniform_probs = [[1 / 3, 1 / 3, 1 / 3] for _ in train_labels]
prior = [train_labels.count(c) / len(train_labels) for c in range(3)]
prior_probs = [prior for _ in train_labels]
uniform_brier = mean_brier(uniform_probs, train_labels)
prior_brier = mean_brier(prior_probs, train_labels)
assert isclose(uniform_brier, 2 / 3)
assert prior_brier < uniform_brier
print("Baseline Brier (uniform vs prior):", round(uniform_brier, 4), round(prior_brier, 4))


def temperature_softmax(scores, temperature=1.0):
    """Apply softmax after dividing logits by a positive temperature."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = [s / temperature for s in scores]
    peak = max(scaled)
    masses = [exp(s - peak) for s in scaled]
    total = sum(masses)
    return [m / total for m in masses]


raw_logits = [0.2, 1.4, 2.6]
cool = temperature_softmax(raw_logits, 0.5)
base = temperature_softmax(raw_logits, 1.0)
warm = temperature_softmax(raw_logits, 2.0)
assert cool[2] > base[2] > warm[2]
assert all(isclose(sum(p), 1.0) for p in (cool, base, warm))
print("Top probability by T (0.5, 1.0, 2.0):", round(cool[2], 3), round(base[2], 3), round(warm[2], 3))


def entropy(probs):
    """Shannon entropy in nats for a discrete probability vector."""
    return -sum(p * log(p) for p in probs if p > 0.0)


assert isclose(entropy([1.0, 0.0, 0.0]), 0.0, abs_tol=1e-12)
assert isclose(entropy([1 / 3, 1 / 3, 1 / 3]), log(3))
assert entropy(cool) < entropy(base) < entropy(warm)
print("Entropy by T (0.5, 1.0, 2.0):", round(entropy(cool), 3), round(entropy(base), 3), round(entropy(warm), 3))


def top_class(probs):
    return max(range(len(probs)), key=probs.__getitem__)


val_logits = [[0.2, 2.8, 0.5], [-1.0, 0.4, 3.2], [2.4, 2.1, -0.5]]
val_labels = [1, 2, 1]
baseline_preds = [top_class(temperature_softmax(row, 1.0)) for row in val_logits]
for temp in (0.5, 1.0, 2.0, 4.0):
    preds = [top_class(temperature_softmax(row, temp)) for row in val_logits]
    assert preds == baseline_preds
print("Validation predictions preserved across temperatures:", baseline_preds)


def mean_nll(logit_rows, labels, temperature=1.0):
    total = 0.0
    for row, label in zip(logit_rows, labels, strict=True):
        probs = temperature_softmax(row, temperature)
        total += -log(max(probs[label], 1e-15))
    return total / len(labels)


def fit_temperature(logit_rows, labels, candidates):
    """Choose the candidate temperature minimizing validation cross-entropy."""
    return min(candidates, key=lambda t: mean_nll(logit_rows, labels, t))


overconf_logits = [[0.0, 4.5, 0.0], [0.0, 0.0, 4.5], [4.0, 3.0, 0.0]]
overconf_labels = [1, 2, 1]
candidates = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
best_t = fit_temperature(overconf_logits, overconf_labels, candidates)
assert best_t > 1.0
assert mean_nll(overconf_logits, overconf_labels, best_t) < mean_nll(overconf_logits, overconf_labels, 1.0)
print("Best T and NLL drop:", best_t,
      round(mean_nll(overconf_logits, overconf_labels, 1.0), 3), "->",
      round(mean_nll(overconf_logits, overconf_labels, best_t), 3))


def smooth_target(label, num_classes, alpha=0.1):
    """Mix a one-hot target with a uniform distribution over classes."""
    base = alpha / num_classes
    return [base + (1.0 - alpha if i == label else 0.0) for i in range(num_classes)]


def smoothed_cross_entropy(scores, label, alpha=0.1):
    probs = temperature_softmax(scores, 1.0)
    targets = smooth_target(label, len(scores), alpha)
    return -sum(t * log(max(p, 1e-15)) for t, p in zip(targets, probs, strict=True))


targets = smooth_target(1, 3, alpha=0.15)
assert isclose(sum(targets), 1.0)
assert isclose(targets[1], 0.9) and isclose(targets[0], 0.05)
hard_loss = smoothed_cross_entropy([0.0, 6.0, 0.0], 1, alpha=0.0)
smooth_loss = smoothed_cross_entropy([0.0, 6.0, 0.0], 1, alpha=0.15)
assert smooth_loss > hard_loss
print("Hard vs smoothed loss at high logit:", round(hard_loss, 4), round(smooth_loss, 4))


def evaluate_with_abstention(prob_rows, labels, min_confidence):
    """Return (coverage, selective_accuracy) when uncertain rows are deferred."""
    accepted = [(top_class(p), max(p), y)
                for p, y in zip(prob_rows, labels, strict=True)
                if max(p) >= min_confidence]
    coverage = len(accepted) / len(prob_rows)
    if not accepted:
        return 0.0, None
    correct = sum(pred == y for pred, _, y in accepted)
    return coverage, correct / len(accepted)


calibrated_probs = [temperature_softmax(row, best_t) for row in val_logits]
cov_all, acc_all = evaluate_with_abstention(calibrated_probs, val_labels, 0.0)
cov_hi, acc_hi = evaluate_with_abstention(calibrated_probs, val_labels, 0.55)
assert isclose(cov_all, 1.0) and isclose(acc_all, 2 / 3)
assert cov_hi < cov_all and acc_hi == 1.0
print("Abstention coverage/accuracy:",
      (round(cov_all, 2), round(acc_all, 2)), "->",
      (round(cov_hi, 2), round(acc_hi, 2)))
