"""Explore initialization in the two-ReLU quiz network from lesson 26."""
from typing import NamedTuple


class Unit(NamedTuple):
    hours: float
    exercises: float
    bias: float
    output: float


def activation(unit, hours, exercises):
    return max(0.0, unit.hours * hours / 4 + unit.exercises * exercises / 16 + unit.bias)


def predict(units, hours, exercises):
    return 60 + sum(u.output * activation(u, hours, exercises) for u in units)


train = [(2, 8, 58), (4, 15, 71), (3, 12, 65), (5, 18, 78), (2, 10, 62), (4, 16, 74)]
unit = Unit(0.5, 0.5, -0.75, 10)
twins = (unit, unit)
# Two identical features weighted by 10 equal one feature weighted by 20.
print("Two twins and one equivalent unit:", predict(twins, 5, 18),
      predict([unit._replace(output=20)], 5, 18))
