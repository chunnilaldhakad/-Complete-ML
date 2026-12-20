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


def predict_score(hours, exercises, weight=20.0, bias=60.0):
    # The output weight gives the score increase per unit of activation.
    return bias + weight * hidden_activation(hours, exercises)


print("Illustrative quiz forecast:", predict_score(4, 16))

# Training week 6 from lesson 24: hours, exercises, observed score.
graded = (4, 16, 74)


def loss(predicted, observed):
    return 0.5 * (predicted - observed) ** 2


print("Initial half-squared loss:", loss(predict_score(*graded[:2]), graded[2]))


def weight_gradient(hours, exercises, observed, weight):
    residual = predict_score(hours, exercises, weight) - observed
    return residual * hidden_activation(hours, exercises)


initial_weight = 20.0
gradient = weight_gradient(*graded, initial_weight)
print("Loss slope with respect to output weight:", gradient)


def example_loss(weight):
    hours, exercises, observed = graded
    return loss(predict_score(hours, exercises, weight), observed)


epsilon = 0.001
numerical = (example_loss(initial_weight + epsilon) - example_loss(initial_weight - epsilon)) / (2 * epsilon)
print(f"Central difference {numerical:.4f}, analytic gradient {gradient:.4f}")

rate = 4.0
updated_weight = initial_weight - rate * gradient
print(f"After one step: weight={updated_weight:.2f}, loss={example_loss(updated_weight):.3f}")

for trial_rate in (1, 16, 40):
    trial_weight = initial_weight - trial_rate * gradient
    print(f"Rate {trial_rate}: forecast={predict_score(*graded[:2], trial_weight):.2f}, "
          f"loss={example_loss(trial_weight):.2f}")

trained_weight = initial_weight
for step in range(1, 6):
    trained_weight -= rate * weight_gradient(*graded, trained_weight)
    print(f"Step {step}: training loss={example_loss(trained_weight):.3f}")

# Week 1 has a negative hidden input. Its zero activation blocks this weight update.
inactive = (2, 8, 58)
print("Inactive example loss:", loss(predict_score(*inactive[:2]), inactive[2]))
print("Inactive example weight gradient:", weight_gradient(*inactive, initial_weight))

# The derivative of the prediction with respect to bias is one.
bias_gradient = predict_score(*inactive[:2]) - inactive[2]
new_bias = 60 - 0.5 * bias_gradient
print("Inactive example after a bias step:", predict_score(*inactive[:2], bias=new_bias))

# Restart from the original parameters and keep bias fixed in this experiment.
batch = [graded, (5, 18, 78)]
batch_gradient = sum(weight_gradient(*row, initial_weight) for row in batch) / len(batch)
batch_weight = initial_weight - rate * batch_gradient
print(f"Two-example gradient={batch_gradient:.3f}, updated weight={batch_weight:.3f}")


def mean_loss(rows, weight):
    return sum(loss(predict_score(hours, exercises, weight), observed)
               for hours, exercises, observed in rows) / len(rows)


validation_rows = [(3, 11, 66)]  # Week 7, excluded from the gradient calculation.
for weight in (initial_weight, batch_weight):
    print(f"Weight {weight:.3f}: batch loss={mean_loss(batch, weight):.3f}, "
          f"validation loss={mean_loss(validation_rows, weight):.3f}")


def hidden_input_gradient(hours, exercises, observed, output_weight):
    """Differentiate half-squared loss with respect to the input of ReLU."""
    residual = predict_score(hours, exercises, output_weight) - observed
    # Use the conventional zero slope at the ReLU kink.
    relu_slope = float(preactivation(hours, exercises) > 0)
    return residual * output_weight * relu_slope


for row in (graded, inactive):
    print("Gradient entering hidden preactivation:", hidden_input_gradient(*row, initial_weight))


def hidden_parameter_gradients(hours, exercises, observed, output_weight):
    delta = hidden_input_gradient(hours, exercises, observed, output_weight)
    return delta * (hours / 4), delta * (exercises / 16), delta


# Use unequal scaled inputs so the two incoming weights receive different gradients.
practice_week = (5, 18, 78)
print("Gradients for hours weight, exercises weight and hidden bias:",
      hidden_parameter_gradients(*practice_week, initial_weight))
