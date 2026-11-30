"""Turn numeric score predictions into pass/fail decisions on synthetic records."""

# Each pair contains a forecast made before the exam and the observed exam score.
records = [(73, 80), (60, 64), (68, 52), (58, 63), (54, 55), (49, 60)]
pass_mark = 60
actual = [score >= pass_mark for _, score in records]
predicted = [forecast >= pass_mark for forecast, _ in records]
assert predicted[1] and actual[-1]  # Exactly 60 counts as a pass.
print("Predicted pass labels:", predicted)

# Rows of the matrix are actual classes; columns are predicted classes.
from collections import Counter

counts = Counter(zip(actual, predicted, strict=True))
tn, fp = counts[False, False], counts[False, True]
fn, tp = counts[True, False], counts[True, True]
assert (tn, fp, fn, tp) == (1, 1, 2, 2)
print("                 predicted fail  predicted pass")
print(f"actual fail      {tn:14}  {fp:14}")
print(f"actual pass      {fn:14}  {tp:14}")

# Precision uses all predicted passes. Recall uses all actual passes.
for metric, total in (("Precision", tp + fp), ("Recall", tp + fn)):
    if total:
        print(f"{metric}: {tp}/{total} = {tp / total:.1%}")
    else:
        print(f"{metric}: undefined (denominator is zero)")
