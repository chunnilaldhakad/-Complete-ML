"""Fit a one-split decision tree to synthetic pass/fail labels (1 = pass)."""
from statistics import mean

train = [(1, 0), (2, 0), (3, 1), (4, 0), (5, 1), (6, 1), (7, 1), (8, 1)]
hours = sorted({x for x, _ in train})
cutoffs = [(low + high) / 2 for low, high in zip(hours, hours[1:])]
print("Candidate splits:", cutoffs)

def gini(labels):
    pass_rate = mean(labels)
    return 2 * pass_rate * (1 - pass_rate)


assert gini([1, 1]) == 0
assert gini([0, 1]) == 0.5
parent_impurity = gini([y for _, y in train])
print("Unsplit Gini impurity:", parent_impurity)

def partition(cutoff):
    left = [y for x, y in train if x <= cutoff]
    right = [y for x, y in train if x > cutoff]
    return left, right


def weighted_impurity(cutoff):
    left, right = partition(cutoff)
    return (len(left) * gini(left) + len(right) * gini(right)) / len(train)


for cutoff in cutoffs:
    print(f"Split {cutoff}: weighted Gini {weighted_impurity(cutoff):.3f}")

# Ascending cutoffs give the smaller threshold priority in an exact tie.
best_cutoff = min(cutoffs, key=weighted_impurity)
gain = parent_impurity - weighted_impurity(best_cutoff)
assert best_cutoff == 4.5 and gain > 0
print(f"Chosen cutoff: {best_cutoff}, Gini reduction: {gain:.3f}")

left, right = partition(best_cutoff)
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
