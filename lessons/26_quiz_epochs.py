"""Train the quiz network from lesson 25 across multiple synthetic weeks."""
from typing import NamedTuple


class Weights(NamedTuple):
    hours: float
    exercises: float
    output: float


initial = Weights(0.5, 0.5, 20.0)


def forward(weights, hours, exercises):
    z = weights.hours * (hours / 4) + weights.exercises * (exercises / 16) - 0.75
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
