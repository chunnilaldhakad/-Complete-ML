"""Trace a tiny neural network on the quiz project's pre-quiz features.

The weights are chosen by hand so every intermediate value can be checked.
One input unit represents four practice hours or sixteen exercises.
"""


def preactivation(hours, exercises):
    return 0.5 * (hours / 4) + 0.5 * (exercises / 16) - 0.75


print("Weighted input for 4 hours and 16 exercises:", preactivation(4, 16))


def hidden_activation(hours, exercises):
    return max(0.0, preactivation(hours, exercises))


for hours, exercises in [(2, 8), (4, 16)]:
    print(f"Inputs {(hours, exercises)}: weighted input {preactivation(hours, exercises):.2f}, "
          f"ReLU output {hidden_activation(hours, exercises):.2f}")


def predict_score(hours, exercises):
    # The linear output starts at 60 points and adds 20 per unit of activation.
    return 60 + 20 * hidden_activation(hours, exercises)


print("Illustrative quiz forecast:", predict_score(4, 16))

# Training week 6 from lesson 24: hours, exercises, observed score.
graded = (4, 16, 74)


def loss(predicted, observed):
    return 0.5 * (predicted - observed) ** 2


print("Initial half-squared loss:", loss(predict_score(*graded[:2]), graded[2]))
