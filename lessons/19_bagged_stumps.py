"""Bag small decision stumps on synthetic study records."""
from collections import Counter
from itertools import permutations
from random import Random
from statistics import mean

train = [(1, 0), (2, 0), (3, 1), (4, 0), (5, 1), (6, 1), (7, 1), (8, 1)]


def bootstrap_ids(rng, size):
    return [rng.randrange(size) for _ in range(size)]


rng = Random(42)
first_draw = bootstrap_ids(rng, len(train))
print("Training row IDs drawn with replacement:", first_draw)

multiplicity = Counter(first_draw)
assert sum(multiplicity.values()) == len(train)
print("Times each selected row contributes:", sorted(multiplicity.items()))

all_ids = set(range(len(train)))
omitted = all_ids.difference(first_draw)
assert omitted.isdisjoint(first_draw)
print("Available for out-of-bag evaluation:", sorted(omitted))

def fit_stump(rows):
    hours = sorted({x for x, _ in rows})
    labels = [y for _, y in rows]
    majority = int(mean(labels) >= 0.5)
    best = (None, majority, majority)
    best_impurity = 2 * mean(labels) * (1 - mean(labels))
    for low, high in zip(hours, hours[1:]):
        cutoff = (low + high) / 2
        left = [y for x, y in rows if x <= cutoff]
        right = [y for x, y in rows if x > cutoff]
        impurity = 0.0
        for group in (left, right):
            rate = mean(group)
            impurity += len(group) / len(rows) * 2 * rate * (1 - rate)
        if impurity < best_impurity:
            best_impurity = impurity
            best = (cutoff, int(mean(left) >= 0.5), int(mean(right) >= 0.5))
    return best


first_model = fit_stump([train[i] for i in first_draw])
assert fit_stump([(2, 1), (2, 1)]) == (None, 1, 1)
print("First stump (cutoff, left vote, right vote):", first_model)

ensemble = [(first_model, set(first_draw))]
for _ in range(20):
    draw = bootstrap_ids(rng, len(train))
    model = fit_stump([train[i] for i in draw])
    ensemble.append((model, set(draw)))
print("Distinct stumps among 21 fits:", len({model for model, _ in ensemble}))

def vote(model, hours):
    cutoff, left, right = model
    return left if cutoff is None or hours <= cutoff else right


def majority_vote(votes):
    # A tie predicts pass, as in the single-tree lesson.
    return int(mean(votes) >= 0.5)


query = 3.5
votes = [vote(model, query) for model, _ in ensemble]
print(f"Pass votes at {query} hours: {sum(votes)}/{len(votes)}, label={majority_vote(votes)}")

held_out = [(1.5, 0), (3.5, 1), (5.5, 0), (7.5, 1)]
single_model = fit_stump(train)
single_hits = bagged_hits = 0
for hours, observed in held_out:
    votes = [vote(model, hours) for model, _ in ensemble]
    single_hits += vote(single_model, hours) == observed
    bagged_hits += majority_vote(votes) == observed
print(f"Held-out correct: single {single_hits}/{len(held_out)}, bagged {bagged_hits}/{len(held_out)}")

oob_votes = {}
for i, (hours, _) in enumerate(train):
    oob_votes[i] = [vote(model, hours) for model, sampled in ensemble if i not in sampled]
print("Eligible votes per training row:", [len(v) for v in oob_votes.values()])

covered = [i for i, votes in oob_votes.items() if votes]
print(f"Out-of-bag coverage: {len(covered)}/{len(train)}")
if covered:
    hits = sum(majority_vote(oob_votes[i]) == train[i][1] for i in covered)
    print(f"Out-of-bag correct: {hits}/{len(covered)}")

def vote_margin(hours):
    votes = [vote(model, hours) for model, _ in ensemble]
    return abs(2 * sum(votes) - len(votes))


closest_hours, observed = min(held_out, key=lambda row: vote_margin(row[0]))
print(f"Closest vote: {closest_hours} hours, margin {vote_margin(closest_hours)}, observed {observed}")

# Give each synthetic training row a second pre-exam feature.
practice_counts = [1, 5, 8, 2, 7, 4, 9, 6]
features = {"hours": [hours for hours, _ in train], "practice": practice_counts}


def fit_feature(draw, feature):
    values = features[feature]
    return fit_stump([(values[i], train[i][1]) for i in draw])


# Keep the sampled students fixed while changing the available split feature.
for feature in features:
    print(feature, "stump on the first draw:", fit_feature(first_draw, feature))

# Each stump has one split. Sample one candidate feature at that split.
# Independent random streams let both ensembles use identical bootstrap rows.
row_rng = Random(42)
feature_rng = Random(17)
feature_stumps = []
for _ in range(len(ensemble)):
    draw = bootstrap_ids(row_rng, len(train))
    feature = feature_rng.choice(list(features))
    feature_stumps.append((feature, fit_feature(draw, feature)))

print("Candidate feature counts:", Counter(feature for feature, _ in feature_stumps))

# Compare votes on the same students using the same row draws.
test_practice = [3, 8, 2, 7]
for (hours, observed), practice in zip(held_out, test_practice, strict=True):
    row = {"hours": hours, "practice": practice}
    hours_votes = [vote(model, hours) for model, _ in ensemble]
    mixed_votes = [vote(model, row[feature]) for feature, model in feature_stumps]
    print(f"{hours} h, {practice} exercises: pass votes {sum(hours_votes)} (hours only), "
          f"{sum(mixed_votes)} (sampled feature), actual={observed}")

# Permutation importance: keep the fitted trees, hours and labels fixed.
# Reassign practice counts across students and measure the drop in accuracy.
def accuracy_with_practice(counts):
    hits = 0
    for (hours, observed), practice in zip(held_out, counts, strict=True):
        row = {"hours": hours, "practice": practice}
        votes = [vote(model, row[feature]) for feature, model in feature_stumps]
        hits += majority_vote(votes) == observed
    return hits / len(held_out)


original_accuracy = accuracy_with_practice(test_practice)
# Four students give only 24 arrangements, so we can average over all of them.
permuted_accuracy = mean(accuracy_with_practice(order) for order in permutations(test_practice))
print(f"Practice permutation importance: {100 * (original_accuracy - permuted_accuracy):.1f} percentage points"
      f" ({original_accuracy:.1%} original, {permuted_accuracy:.1%} after permutation)")
