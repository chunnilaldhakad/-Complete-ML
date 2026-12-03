"""Fit a one-split decision tree to synthetic pass/fail labels (1 = pass)."""
from statistics import mean

train = [(1, 0), (2, 0), (3, 1), (4, 0), (5, 1), (6, 1), (7, 1), (8, 1)]
hours = sorted({x for x, _ in train})
cutoffs = [(low + high) / 2 for low, high in zip(hours, hours[1:])]
print("Candidate splits:", cutoffs)
