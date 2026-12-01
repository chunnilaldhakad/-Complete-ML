"""Fit logistic regression to synthetic study hours and binary exam outcomes."""
from math import exp, log, log1p
from statistics import mean

# Outcomes are observed labels: 1 means pass and 0 means fail.
train = [(1, 0), (2, 0), (3, 1), (4, 0), (5, 1), (6, 1), (7, 1), (8, 1)]
print("Training pass rate:", mean(y for _, y in train))
