"""Fit a one-split decision tree to synthetic pass/fail labels (1 = pass)."""
from statistics import mean

train = [(1, 0), (2, 0), (3, 1), (4, 0), (5, 1), (6, 1), (7, 1), (8, 1)]
def candidate_cutoffs(rows):
    hours = sorted({x for x, _ in rows})
    return [(low + high) / 2 for low, high in zip(hours, hours[1:])]


cutoffs = candidate_cutoffs(train)
print("Candidate splits:", cutoffs)

def gini(labels):
    pass_rate = mean(labels)
    return 2 * pass_rate * (1 - pass_rate)


assert gini([1, 1]) == 0
assert gini([0, 1]) == 0.5
parent_impurity = gini([y for _, y in train])
print("Unsplit Gini impurity:", parent_impurity)

def partition(rows, cutoff):
    left = [y for x, y in rows if x <= cutoff]
    right = [y for x, y in rows if x > cutoff]
    return left, right


def weighted_impurity(rows, cutoff):
    left, right = partition(rows, cutoff)
    return (len(left) * gini(left) + len(right) * gini(right)) / len(rows)


for cutoff in cutoffs:
    print(f"Split {cutoff}: weighted Gini {weighted_impurity(train, cutoff):.3f}")

# Ascending cutoffs give the smaller threshold priority in an exact tie.
best_cutoff = min(cutoffs, key=lambda cutoff: weighted_impurity(train, cutoff))
gain = parent_impurity - weighted_impurity(train, best_cutoff)
assert best_cutoff == 4.5 and gain > 0
print(f"Chosen cutoff: {best_cutoff}, Gini reduction: {gain:.3f}")

left, right = partition(train, best_cutoff)
# A tied leaf predicts pass under this rule.
left_prediction = int(mean(left) >= 0.5)
right_prediction = int(mean(right) >= 0.5)
held_out = [(1.5, 0), (3.5, 1), (5.5, 0), (7.5, 1)]
correct = 0
for x, observed in held_out:
    prediction = left_prediction if x <= best_cutoff else right_prediction
    correct += prediction == observed
    print(f"{x} hours: predicted {prediction}, observed {observed}")
print(f"Held-out accuracy: {correct}/{len(held_out)}")

# At the next level, only rows that reach this branch can supply cutoffs.
left_rows = [row for row in train if row[0] <= best_cutoff]
child_cutoffs = candidate_cutoffs(left_rows)
assert child_cutoffs == [1.5, 2.5, 3.5]
print("Left branch candidate splits:", child_cutoffs)

# The root's right branch is already pure. Split only the mixed left branch.
child_cutoff = min(child_cutoffs, key=lambda cutoff: weighted_impurity(left_rows, cutoff))
child_gain = gini(left) - weighted_impurity(left_rows, child_cutoff)
assert child_cutoff == 2.5 and child_gain > 0
print(f"Left branch split: {child_cutoff}, local Gini reduction: {child_gain:.3f}")

lower, upper = partition(left_rows, child_cutoff)
lower_prediction = int(mean(lower) >= 0.5)
upper_prediction = int(mean(upper) >= 0.5)


def predict_depth_two(hours):
    if hours > best_cutoff:
        return right_prediction
    if hours <= child_cutoff:
        return lower_prediction
    return upper_prediction


assert [predict_depth_two(x) for x in (2.5, 3.5, 4.5, 5)] == [0, 1, 1, 1]

for name, rows in (("Training", train), ("Held-out", held_out)):
    stump_errors = sum((left_prediction if x <= best_cutoff else right_prediction) != y
                       for x, y in rows)
    deeper_errors = sum(predict_depth_two(x) != y for x, y in rows)
    print(f"{name} errors: depth 1 = {stump_errors}/{len(rows)}, depth 2 = {deeper_errors}/{len(rows)}")
