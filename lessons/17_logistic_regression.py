"""Fit logistic regression to synthetic study hours and binary exam outcomes."""
from math import exp, log, log1p
from statistics import mean

# Outcomes are observed labels: 1 means pass and 0 means fail.
train = [(1, 0), (2, 0), (3, 1), (4, 0), (5, 1), (6, 1), (7, 1), (8, 1)]
print("Training pass rate:", mean(y for _, y in train))

center = mean(x for x, _ in train)
scale = mean((x - center) ** 2 for x, _ in train) ** 0.5


def standardize(hours):
    return (hours - center) / scale


examples = [(standardize(x), y) for x, y in train]
assert abs(mean(x for x, _ in examples)) < 1e-12

def sigmoid(score):
    # Both branches keep the exponent nonpositive, even for extreme scores.
    if score >= 0:
        return 1 / (1 + exp(-score))
    odds = exp(score)
    return odds / (1 + odds)


assert sigmoid(0) == 0.5
assert sigmoid(-1000) == 0 and sigmoid(1000) == 1
print("Pass probability at a logit of 1:", round(sigmoid(1), 3))

def log_loss(score, label):
    # Positive signed_margin means the score favors the observed class.
    signed_margin = score if label else -score
    return max(0, -signed_margin) + log1p(exp(-abs(signed_margin)))


assert log_loss(3, 1) < log_loss(0, 1) < log_loss(3, 0)
print("Loss for a confident incorrect prediction:", round(log_loss(3, 0), 3))

def gradients(bias, weight):
    errors = [sigmoid(bias + weight * x) - y for x, y in examples]
    slope_gradient = mean(error * x for error, (x, _) in zip(errors, examples))
    return mean(errors), slope_gradient


print("Initial gradients:", gradients(0, 0))

def fit(l2_strength=0.0):
    """Minimize mean training log loss plus l2_strength * weight**2 / 2."""
    bias, weight = 0.0, 0.0
    learning_rate = 0.3
    for _ in range(500):
        bias_gradient, weight_gradient = gradients(bias, weight)
        bias -= learning_rate * bias_gradient
        weight -= learning_rate * (weight_gradient + l2_strength * weight)
    return bias, weight


bias, weight = fit()

loss = mean(log_loss(bias + weight * x, y) for x, y in examples)
assert loss < log_loss(0, 1)
print(f"Mean training loss: {log_loss(0, 1):.3f} initially, {loss:.3f} after fitting")

held_out = [(1.5, 0), (3.5, 1), (5.5, 0), (7.5, 1)]
probabilities = [sigmoid(bias + weight * standardize(hours)) for hours, _ in held_out]
for (hours, observed), probability in zip(held_out, probabilities):
    predicted = int(probability >= 0.5)
    print(f"{hours} hours: P(pass)={probability:.2f}, prediction={predicted}, observed={observed}")

# The intercept-only model predicts the training pass rate for every student.
pass_rate = mean(y for _, y in train)
baseline_logit = log(pass_rate / (1 - pass_rate))
baseline_loss = mean(log_loss(baseline_logit, y) for _, y in held_out)
held_out_loss = mean(log_loss(bias + weight * standardize(x), y) for x, y in held_out)
print(f"Held-out mean log loss: baseline={baseline_loss:.3f}, fitted={held_out_loss:.3f}")

# Hold the data and optimizer fixed to isolate the effect of the L2 penalty.
regularized_bias, regularized_weight = fit(l2_strength=0.1)
assert abs(regularized_weight) < abs(weight)
print(f"Standardized slope: original={weight:.3f}, L2={regularized_weight:.3f}")

study_hours = 5.5
x = standardize(study_hours)
original_probability = sigmoid(bias + weight * x)
regularized_probability = sigmoid(regularized_bias + regularized_weight * x)
print(f"At {study_hours} hours, P(pass): original={original_probability:.3f}, L2={regularized_probability:.3f}")
