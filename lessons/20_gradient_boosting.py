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

def correction(stump, x):
    cutoff, left, right = stump
    return left if x <= cutoff else right


def fit_stump(xs, errors):
    values = sorted(set(xs))
    if len(values) == 1:
        return values[0], mean(errors), mean(errors)
    candidates = []
    for low, high in zip(values, values[1:]):
        cutoff = (low + high) / 2
        stump = (cutoff, *leaf_values(xs, errors, cutoff))
        sse = sum((e - correction(stump, x)) ** 2 for x, e in zip(xs, errors, strict=True))
        candidates.append((sse, stump))
    return min(candidates)[1]


first = fit_stump(hours, targets)
print("First fitted correction stump:", first)

rate = 0.5
predictions = [initial + rate * correction(first, x) for x in hours]
first_errors = residuals(scores, predictions)
assert sum(e ** 2 for e in first_errors) < sum(e ** 2 for e in targets)
print("Residuals after the first update:", first_errors)

stumps = [first]
for stage in range(2, 5):
    stump = fit_stump(hours, residuals(scores, predictions))
    stumps.append(stump)
    predictions = [p + rate * correction(stump, x) for p, x in zip(predictions, hours)]
    mse = mean(e ** 2 for e in residuals(scores, predictions))
    print(f"Stage {stage}: cutoff {stump[0]}, training MSE {mse:.2f}")

def predict(x, fitted_stumps):
    return initial + rate * sum(correction(stump, x) for stump in fitted_stumps)


assert all(abs(predict(x, stumps) - p) < 1e-10 for x, p in zip(hours, predictions))
print("Predicted score for 5.5 hours:", round(predict(5.5, stumps), 2))

held_out = [(1.5, 49), (3.5, 62), (5.5, 66), (7.5, 79)]
baseline_mae = mean(abs(y - initial) for x, y in held_out)
boosted_mae = mean(abs(y - predict(x, stumps)) for x, y in held_out)
print(f"Held-out MAE in score points: baseline {baseline_mae:.2f}, boosted {boosted_mae:.2f}")
