"""Explore initialization in the two-ReLU quiz network from lesson 26."""
from random import Random
from statistics import median
from typing import NamedTuple


class Unit(NamedTuple):
    hours: float
    exercises: float
    bias: float
    output: float


def preactivation(unit, hours, exercises):
    return unit.hours * hours / 4 + unit.exercises * exercises / 16 + unit.bias


def activation(unit, hours, exercises, negative_slope=0.0):
    z = preactivation(unit, hours, exercises)
    return z if z > 0 else negative_slope * z


def predict(units, hours, exercises, negative_slope=0.0):
    return 60 + sum(u.output * activation(u, hours, exercises, negative_slope) for u in units)


train = [(2, 8, 58), (4, 15, 71), (3, 12, 65), (5, 18, 78), (2, 10, 62), (4, 16, 74)]
unit = Unit(0.5, 0.5, -0.75, 10)
twins = (unit, unit)
# Two identical features weighted by 10 equal one feature weighted by 20.
print("Two twins and one equivalent unit:", predict(twins, 5, 18),
      predict([unit._replace(output=20)], 5, 18))


def gradients(units, row, negative_slope=0.0):
    hours, exercises, observed = row
    residual = predict(units, hours, exercises, negative_slope) - observed
    result = []
    for u in units:
        h = activation(u, hours, exercises, negative_slope)
        # At the kink we choose the left derivative.
        local_slope = 1.0 if preactivation(u, hours, exercises) > 0 else negative_slope
        delta = residual * u.output * local_slope
        result.append(Unit(delta * hours / 4, delta * exercises / 16, delta, residual * h))
    return result


print("Twin gradients on week 4:", gradients(twins, train[3]))

opposites = (unit, unit._replace(output=-10))
print("Same hidden activation, opposite hidden-bias gradients:",
      [g.bias for g in gradients(opposites, train[3])])


def active_count(u, rows):
    return sum(activation(u, h, n) > 0 for h, n, _ in rows)


silent = unit._replace(bias=-2)
print("Active weeks for original and silent units:", [active_count(u, train) for u in (unit, silent)])

pair = (unit, silent)
silent_gradients = [gradients(pair, row)[1] for row in train]
print("Silent unit gradients over six weeks:", set(silent_gradients))
# Both the ReLU slope and the hidden activation are zero on every training week.


def initialize(seed, scale=1.0):
    rng = Random(seed)
    return tuple(Unit(rng.uniform(-scale, scale), rng.uniform(-scale, scale), 0, 10)
                 for _ in range(2))


print("Seed 7 starting units:", initialize(7))

for scale in (0.1, 1.0, 5.0):
    units = initialize(2, scale)
    print(f"Scale {scale}: week 4 activations {[activation(u, 5, 18) for u in units]}")
# At zero bias, multiplying every input weight by a positive scale rescales ReLU output.


def train_network(units, epochs=10, rate=0.0005, negative_slope=0.0):
    for _ in range(epochs):
        for row in train:
            slopes = gradients(units, row, negative_slope)
            units = tuple(Unit(*(value - rate * slope for value, slope in zip(u, g, strict=True)))
                          for u, g in zip(units, slopes, strict=True))
    return units


print("Twin units after ten epochs:", train_network(twins))

validation = [(3, 11, 66), (5, 20, 82), (2, 9, 60)]


def validation_mae(units, negative_slope=0.0):
    return sum(abs(predict(units, h, n, negative_slope) - y) for h, n, y in validation) / len(validation)


trials = []
for seed in range(5):
    start = initialize(seed)
    end = train_network(start)
    trials.append(validation_mae(end))
    print(f"Seed {seed}: active weeks {[active_count(u, train) for u in start]}, "
          f"validation MAE {trials[-1]:.3f}")

print(f"Five-seed validation MAE: median {median(trials):.3f}, "
      f"range {min(trials):.3f} to {max(trials):.3f} points")
# All runs use the same synthetic data, example order, update rate and epoch count.

# A negative hidden value can now contribute to the forecast.
print("Week 4, silent unit alone (ReLU and leaky ReLU):",
      [predict([silent], 5, 18, slope) for slope in (0.0, 0.1)])

# Even below zero, the hidden bias and output weight now both receive a gradient.
print("Week 4, silent unit gradients (leaky ReLU):",
      gradients([silent], train[3], negative_slope=0.1)[0])

# Paired experiment: start from the same seed with two inactive ReLU units.
# Keep the training rows, update rate and epoch count fixed across runs.
start = initialize(4)
for slope in (0.0, 0.1):
    end = train_network(start, negative_slope=slope)
    print(f"Seed 4, negative slope {slope}: parameters moved {end != start}, "
          f"validation MAE {validation_mae(end, slope):.3f} points")
