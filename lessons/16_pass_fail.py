"""Turn numeric score predictions into pass/fail decisions on synthetic records."""

# Each pair contains a forecast made before the exam and the observed exam score.
records = [(73, 80), (60, 64), (68, 52), (58, 63), (54, 55), (49, 60)]
pass_mark = 60
actual = [score >= pass_mark for _, score in records]
predicted = [forecast >= pass_mark for forecast, _ in records]
assert predicted[1] and actual[-1]  # Exactly 60 counts as a pass.
print("Predicted pass labels:", predicted)
