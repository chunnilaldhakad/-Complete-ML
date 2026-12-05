"""Bag small decision stumps on synthetic study records."""
from collections import Counter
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
