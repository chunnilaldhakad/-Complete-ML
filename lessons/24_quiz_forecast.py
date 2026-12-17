"""Forecast a synthetic learner's Friday quiz score from pre-quiz practice."""
from statistics import linear_regression, mean, median
from typing import NamedTuple


class Week(NamedTuple):
    number: int
    practice_hours: float
    exercises: int
    quiz_score: int


weeks = [
    Week(1, 2, 8, 58), Week(2, 4, 15, 71), Week(3, 3, 12, 65),
    Week(4, 5, 18, 78), Week(5, 2, 10, 62), Week(6, 4, 16, 74),
    Week(7, 3, 11, 66), Week(8, 5, 20, 82), Week(9, 2, 9, 60),
    Week(10, 4, 17, 75), Week(11, 3, 14, 69), Week(12, 5, 19, 80),
]

# Future predictions can use only earlier graded weeks for fitting.
train, validation, test = weeks[:6], weeks[6:9], weeks[9:]
for name, split in [("Train", train), ("Validation", validation), ("Test", test)]:
    print(f"{name}: weeks {split[0].number} through {split[-1].number}")

# A training median minimizes absolute error among constant predictions.
baseline = median(week.quiz_score for week in train)
errors = [abs(week.quiz_score - baseline) for week in validation]
print(f"Constant forecast: {baseline:g} points")
print("Validation absolute errors:", errors)
print(f"Validation MAE: {mean(errors):.2f} points")


def fit_line(feature):
    inputs = [getattr(week, feature) for week in train]
    return linear_regression(inputs, [week.quiz_score for week in train])


def forecast(line, value):
    return line.intercept + line.slope * value


hours_line = fit_line("practice_hours")
print(f"Estimated points per additional practice hour: {hours_line.slope:.2f}")
print(f"Forecast at three hours: {forecast(hours_line, 3):.2f}")


def line_mae(line, feature, rows):
    return mean(abs(week.quiz_score - forecast(line, getattr(week, feature))) for week in rows)


validation_mae = {"baseline": mean(errors),
                  "practice_hours": line_mae(hours_line, "practice_hours", validation)}
print(f"Hours model validation MAE: {validation_mae['practice_hours']:.2f}")

exercise_line = fit_line("exercises")
validation_mae["exercises"] = line_mae(exercise_line, "exercises", validation)
print(f"Exercise model validation MAE: {validation_mae['exercises']:.2f}")

# A tie favors the earlier entry, starting with the constant baseline.
selected = min(validation_mae, key=validation_mae.get)
lines = {"practice_hours": hours_line, "exercises": exercise_line}


def selected_forecast(practice_hours, exercises):
    if selected == "baseline":
        return baseline
    values = {"practice_hours": practice_hours, "exercises": exercises}
    return forecast(lines[selected], values[selected])


print("Selected forecast rule:", selected)

# Keep the selected rule and its training coefficients fixed for the final check.
test_errors = []
for week in test:
    prediction = selected_forecast(week.practice_hours, week.exercises)
    test_errors.append(abs(week.quiz_score - prediction))
    print(f"Week {week.number}: predicted {prediction:.2f}, observed {week.quiz_score}")

print(f"Held-out MAE: {mean(test_errors):.2f} score points")
