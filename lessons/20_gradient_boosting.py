"""Fit a small gradient-boosted regressor to synthetic study-hour records."""
from statistics import mean

hours = [1, 2, 3, 4, 5, 6, 7, 8]
scores = [46, 48, 50, 68, 70, 71, 82, 85]
initial = mean(scores)
predictions = [initial] * len(scores)
print("Initial score prediction:", initial)

def residuals(actual, fitted):
    return [y - prediction for y, prediction in zip(actual, fitted, strict=True)]


targets = residuals(scores, predictions)
assert sum(targets) == 0
print("Corrections needed:", targets)

def leaf_values(xs, errors, cutoff):
    left = [e for x, e in zip(xs, errors, strict=True) if x <= cutoff]
    right = [e for x, e in zip(xs, errors, strict=True) if x > cutoff]
    return mean(left), mean(right)


print("Corrections for a split at 4.5 hours:", leaf_values(hours, targets, 4.5))
