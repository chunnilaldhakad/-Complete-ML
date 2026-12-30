"""Predict a quiz-score band from study activity using a softmax output layer."""
from math import exp, isclose, log

bands = ("below 65", "65 to 74", "75 or above")
train = [(2, 8, 58), (4, 15, 71), (3, 12, 65), (5, 18, 78), (2, 10, 62), (4, 16, 74)]


def target(score):
    if score < 65:
        return 0
    if score < 75:
        return 1
    return 2


print("Training targets:", [bands[target(score)] for _, _, score in train])
assert [target(s) for s in (64, 65, 74, 75)] == [0, 1, 1, 2]


# Two fixed ReLUs switch on at different activity levels. The constant
# feature lets each output learn a bias even when both ReLUs are zero.
def features(hours, exercises, thresholds=(0.5, 1.0)):
    activity = 0.5 * hours / 4 + 0.5 * exercises / 16
    return (1.0, max(0.0, activity - thresholds[0]), max(0.0, activity - thresholds[1]))


assert features(2, 8) == (1.0, 0.0, 0.0)
assert features(5, 18) == (1.0, 0.6875, 0.1875)


def logits(weights, inputs):
    return [sum(w * x for w, x in zip(row, inputs, strict=True)) for row in weights]


# Each row produces one class score. The largest score predicts the band.
example_weights = [(0.5, -1, 0), (0, 1, -1), (-0.5, 1, 2)]
example_inputs = features(5, 18)
scores = logits(example_weights, example_inputs)
print("Week 4 logits:", scores)
assert scores == [-0.1875, 0.5, 0.5625]


def softmax(scores):
    peak = max(scores)
    masses = [exp(score - peak) for score in scores]
    total = sum(masses)
    return [mass / total for mass in masses]


# Adding the same constant to every logit preserves the probabilities.
probabilities = softmax(scores)
assert isclose(sum(probabilities), 1.0)
assert softmax([s + 1000 for s in scores]) == probabilities
print("Week 4 probabilities:", probabilities)


def cross_entropy(scores, label):
    peak = max(scores)
    log_total = log(sum(exp(s - peak) for s in scores))
    return (peak - scores[label]) + log_total


# Even a correct prediction has a cost when its confidence is low.
assert isclose(cross_entropy(scores, 2), -log(probabilities[2]))
assert isclose(cross_entropy([0, 0, 0], 2), log(3))
assert cross_entropy([1000, 0, -1000], 2) == 2000


def logit_gradient(scores, label):
    errors = softmax(scores)
    errors[label] -= 1
    return errors


# Gradient descent raises the observed class score and lowers the others.
errors = logit_gradient(scores, target(train[3][2]))
assert errors[2] < 0 < min(errors[:2])
assert isclose(sum(errors), 0.0, abs_tol=1e-12)


def weight_gradient(weights, inputs, label):
    errors = logit_gradient(logits(weights, inputs), label)
    return [[error * x for x in inputs] for error in errors]


# Week 1 activates neither hidden feature, so only the biases can learn.
week_one_gradient = weight_gradient(example_weights, features(2, 8), target(58))
assert all(row[0] != 0 and row[1:] == [0.0, 0.0] for row in week_one_gradient)


def perturbed_loss(change):
    shifted = [list(row) for row in example_weights]
    shifted[2][1] += change
    return cross_entropy(logits(shifted, example_inputs), 2)


epsilon = 1e-5
measured = (perturbed_loss(epsilon) - perturbed_loss(-epsilon)) / (2 * epsilon)
calculated = weight_gradient(example_weights, example_inputs, 2)[2][1]
assert isclose(measured, calculated, abs_tol=1e-8)


def batch_step(weights, rate):
    totals = [[0.0 for _ in row] for row in weights]
    for hours, exercises, score in train:
        gradient = weight_gradient(weights, features(hours, exercises), target(score))
        for total_row, gradient_row in zip(totals, gradient, strict=True):
            for j, value in enumerate(gradient_row):
                total_row[j] += value
    return [[w - rate * g / len(train) for w, g in zip(row, total, strict=True)]
            for row, total in zip(weights, totals, strict=True)]


# At zero weights all bands start equally likely. The first bias update
# favors the middle band, which occurs in three of the six training weeks.
initial = [[0.0, 0.0, 0.0] for _ in bands]
assert batch_step(initial, 1.0)[1][0] > 0


def mean_loss(weights, rows):
    return sum(cross_entropy(logits(weights, features(h, n)), target(s))
               for h, n, s in rows) / len(rows)


weights = initial
for _ in range(300):
    weights = batch_step(weights, rate=0.5)
print("Mean training loss, before and after:", mean_loss(initial, train), mean_loss(weights, train))
assert mean_loss(weights, train) < mean_loss(initial, train)


def feature_gradient(weights, inputs, label):
    errors = logit_gradient(logits(weights, inputs), label)
    # Column zero holds output biases. Each remaining column connects one
    # hidden feature to all three classes, so its gradient sums three paths.
    return [sum(error * row[j] for error, row in zip(errors, weights, strict=True))
            for j in range(1, len(inputs))]


upstream = feature_gradient(example_weights, example_inputs, 2)
for j, derivative in enumerate(upstream, start=1):
    plus, minus = list(example_inputs), list(example_inputs)
    plus[j] += epsilon
    minus[j] -= epsilon
    change = cross_entropy(logits(example_weights, plus), 2) - cross_entropy(logits(example_weights, minus), 2)
    assert isclose(derivative, change / (2 * epsilon), abs_tol=1e-8)


def threshold_gradient(weights, inputs, label):
    # h = max(0, activity - threshold). Above threshold, dh/dthreshold
    # is -1. At an inactive unit or exactly at the kink, use zero.
    upstream = feature_gradient(weights, inputs, label)
    return [-g if h > 0 else 0.0 for g, h in zip(upstream, inputs[1:], strict=True)]


middle_inputs = features(3, 12)
middle_gradient = threshold_gradient(example_weights, middle_inputs, target(65))
assert middle_gradient[0] != 0 and middle_gradient[1] == 0


# Move only the first threshold on week 4 and compare the measured
# loss slope with backpropagation. Both perturbations keep its ReLU on.
def threshold_loss(change):
    inputs = features(5, 18, thresholds=(0.5 + change, 1.0))
    return cross_entropy(logits(example_weights, inputs), 2)


measured_threshold = (threshold_loss(epsilon) - threshold_loss(-epsilon)) / (2 * epsilon)
assert isclose(threshold_gradient(example_weights, example_inputs, 2)[0],
               measured_threshold, abs_tol=1e-8)


def joint_step(weights, thresholds, row, rate):
    hours, exercises, score = row
    inputs = features(hours, exercises, thresholds)
    label = target(score)
    # Compute both gradients at the same parameter values before updating.
    output_grad = weight_gradient(weights, inputs, label)
    hidden_grad = threshold_gradient(weights, inputs, label)
    new_weights = [[w - rate * g for w, g in zip(class_weights, grad, strict=True)]
                   for class_weights, grad in zip(weights, output_grad, strict=True)]
    new_thresholds = tuple(t - rate * g for t, g in zip(thresholds, hidden_grad, strict=True))
    return new_weights, new_thresholds


updated_weights, updated_thresholds = joint_step(example_weights, (0.5, 1.0), train[3], rate=0.01)
updated_inputs = features(5, 18, updated_thresholds)
updated_loss = cross_entropy(logits(updated_weights, updated_inputs), 2)
print("Week 4 loss before and after a joint step:", cross_entropy(scores, 2), updated_loss)
assert updated_loss < cross_entropy(scores, 2)
