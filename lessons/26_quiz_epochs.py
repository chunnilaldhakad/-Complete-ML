"""Train the quiz network from lesson 25 across multiple synthetic weeks."""
from typing import NamedTuple


class Weights(NamedTuple):
    hours: float
    exercises: float
    output: float


initial = Weights(0.5, 0.5, 20.0)


def forward(weights, hours, exercises, hidden_bias=-0.75):
    z = weights.hours * (hours / 4) + weights.exercises * (exercises / 16) + hidden_bias
    hidden = max(0.0, z)
    return hidden, 60 + weights.output * hidden


def update(weights, row, rate=0.0005):
    hours, exercises, score = row
    hidden, prediction = forward(weights, hours, exercises)
    error = prediction - score
    delta = error * weights.output if hidden > 0 else 0.0
    return Weights(weights.hours - rate * delta * hours / 4,
                   weights.exercises - rate * delta * exercises / 16,
                   weights.output - rate * error * hidden)


# Start with the step-195 example, then use its new weights on another week.
after_one = update(initial, (5, 18, 78))
after_two = update(after_one, (4, 16, 74))
print("Weights after two successive examples:", after_two)

train = [(2, 8, 58), (4, 15, 71), (3, 12, 65),
         (5, 18, 78), (2, 10, 62), (4, 16, 74)]


def train_epoch(weights, rows):
    for row in rows:
        weights = update(weights, row)
    return weights


one_epoch = train_epoch(initial, train)
print("Weights after one pass over the training set:", one_epoch)


def mean_loss(weights, rows):
    errors = [forward(weights, hours, exercises)[1] - score for hours, exercises, score in rows]
    return sum(error ** 2 for error in errors) / (2 * len(rows))


print("Mean training loss before and after one epoch:",
      mean_loss(initial, train), mean_loss(one_epoch, train))

# Epoch zero is the untrained network. Each immutable snapshot can be evaluated later.
history = [initial]
for epoch in range(1, 31):
    history.append(train_epoch(history[-1], train))
    if epoch in (1, 5, 10, 30):
        print(f"Epoch {epoch}: training loss {mean_loss(history[-1], train):.3f}")

reverse_epoch = train_epoch(initial, reversed(train))
print("One-epoch loss in reverse order:", mean_loss(reverse_epoch, train))
# Later examples see weights already changed by earlier examples.

validation = [(3, 11, 66), (5, 20, 82), (2, 9, 60)]
validation_losses = [mean_loss(weights, validation) for weights in history]
print("Validation loss at epochs 0 and 30:", validation_losses[0], validation_losses[-1])

best_epoch = min(range(len(history)), key=validation_losses.__getitem__)
selected = history[best_epoch]
print(f"Selected epoch {best_epoch}: validation loss {validation_losses[best_epoch]:.3f}")

test = [(4, 17, 75), (3, 14, 69), (5, 19, 80)]
absolute_errors = []
for hours, exercises, score in test:
    _, prediction = forward(selected, hours, exercises)
    absolute_errors.append(abs(prediction - score))
    print(f"Held-out quiz: forecast {prediction:.2f}, observed {score}")
print(f"Test MAE: {sum(absolute_errors) / len(test):.2f} points")

# A more negative bias moves the activation threshold to higher exercise counts.
for bias in (-0.75, -1.0):
    activation, score = forward(initial, 4, 12, hidden_bias=bias)
    print(f"Hidden bias {bias}: activation {activation:.3f}, score {score:.2f}")


def hidden_features(hours, exercises, units=(initial, initial)):
    early, _ = forward(units[0], hours, exercises)
    late, _ = forward(units[1], hours, exercises, hidden_bias=-1.0)
    return early, late


def two_unit_score(hours, exercises, outputs=(20.0, -10.0), units=(initial, initial)):
    early, late = hidden_features(hours, exercises, units)
    return 60 + outputs[0] * early + outputs[1] * late


for exercises in (8, 16, 24):
    print(f"Four hours, {exercises} exercises: two-unit score {two_unit_score(4, exercises):.2f}")

for hours, exercises, score in train:
    print("Hidden features and target:", hidden_features(hours, exercises), score)


def output_gradients(row, outputs):
    hours, exercises, observed = row
    residual = two_unit_score(hours, exercises, outputs) - observed
    early, late = hidden_features(hours, exercises)
    return residual * early, residual * late


starting_outputs = (20.0, -10.0)
print("Week 4 output gradients:", output_gradients(train[3], starting_outputs))


def output_step(rows, outputs, rate):
    gradients = [output_gradients(row, outputs) for row in rows]
    early_sum, late_sum = map(sum, zip(*gradients))
    return (outputs[0] - rate * early_sum / len(rows),
            outputs[1] - rate * late_sum / len(rows))


print("Output weights after one full-batch step:", output_step(train, starting_outputs, 1.0))


def output_loss(rows, outputs):
    errors = [two_unit_score(h, n, outputs) - score for h, n, score in rows]
    return sum(error ** 2 for error in errors) / (2 * len(rows))


learned_outputs = starting_outputs
for _ in range(100):
    learned_outputs = output_step(train, learned_outputs, rate=1.0)
print("Training loss before and after fitting:",
      output_loss(train, starting_outputs), output_loss(train, learned_outputs))

for name, outputs in [("Hand-picked", starting_outputs), ("Fitted", learned_outputs)]:
    print(f"{name} validation loss: {output_loss(validation, outputs):.3f}")

# Increase only the later neuron's sensitivity to exercise count.
changed_units = (initial, initial._replace(exercises=0.75))
print("Week 4 activations before and after changing one incoming weight:",
      hidden_features(5, 18), hidden_features(5, 18, changed_units))


def incoming_gradients(row, outputs, units):
    hours, exercises, observed = row
    activations = hidden_features(hours, exercises, units)
    residual = two_unit_score(hours, exercises, outputs, units) - observed
    gradients = []
    for activation, coefficient in zip(activations, outputs, strict=True):
        delta = residual * coefficient if activation > 0 else 0.0
        gradients.append((delta * hours / 4, delta * exercises / 16))
    return gradients


print("Week 4 incoming gradients:", incoming_gradients(train[3], starting_outputs, (initial, initial)))


# Start from yesterday's fitted output coefficients and hold them fixed.
tuned_units = (initial, initial)
for _ in range(10):
    for row in train:
        gradients = incoming_gradients(row, learned_outputs, tuned_units)
        tuned_units = tuple(
            unit._replace(hours=unit.hours - 0.0001 * dh, exercises=unit.exercises - 0.0001 * de)
            for unit, (dh, de) in zip(tuned_units, gradients, strict=True)
        )

for name, units in [("Fixed features", (initial, initial)), ("Tuned features", tuned_units)]:
    errors = [two_unit_score(h, n, learned_outputs, units) - score for h, n, score in validation]
    print(f"{name} validation MAE: {sum(map(abs, errors)) / len(errors):.3f} points")
