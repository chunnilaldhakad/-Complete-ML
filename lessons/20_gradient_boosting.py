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

# Reuse the previously inspected holdout as validation data for stage selection.
validation = [(1.5, 49), (3.5, 62), (5.5, 66), (7.5, 79)]


def model_mae(rows, fitted_stumps):
    return mean(abs(y - predict(x, fitted_stumps)) for x, y in rows)


# Stage zero is the training-mean baseline. Every later prefix is a fitted model.
validation_maes = [model_mae(validation, stumps[:n]) for n in range(len(stumps) + 1)]
for n, error in enumerate(validation_maes):
    print(f"Stage {n}: validation MAE {error:.2f}")

# Comparing unrounded errors preserves small differences. On a tie, take fewer trees.
best_stage = min(range(len(validation_maes)), key=validation_maes.__getitem__)
selected_stumps = stumps[:best_stage]
print(f"Selected {best_stage} trees using validation MAE {validation_maes[best_stage]:.2f}")

# These synthetic students were reserved for the final evaluation.
test = [(1.25, 47), (3.75, 59), (5.25, 67), (7.75, 81)]
test_mae = model_mae(test, selected_stumps)
print(f"Final test MAE ({len(test)} students): {test_mae:.2f} score points")
