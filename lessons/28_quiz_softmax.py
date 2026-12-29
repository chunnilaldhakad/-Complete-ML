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
