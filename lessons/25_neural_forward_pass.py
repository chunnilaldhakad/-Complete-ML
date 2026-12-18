"""Trace a tiny neural network on the quiz project's pre-quiz features.

The weights are chosen by hand so every intermediate value can be checked.
One input unit represents four practice hours or sixteen exercises.
"""


def preactivation(hours, exercises):
    return 0.5 * (hours / 4) + 0.5 * (exercises / 16) - 0.75


print("Weighted input for 4 hours and 16 exercises:", preactivation(4, 16))
