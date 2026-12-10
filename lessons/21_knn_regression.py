"""Predict a synthetic exam score using k-nearest neighbors."""
from math import dist
from statistics import mean, pstdev

# Each input pair contains study hours and the number of practice questions.
train = [((1, 10), 45), ((2, 35), 56), ((3, 20), 58), ((4, 60), 72),
         ((5, 40), 70), ((6, 85), 85), ((7, 55), 80), ((8, 95), 92)]
query = (6, 35)
raw_neighbors = sorted(train, key=lambda row: dist(query, row[0]))
print("Nearest in raw units:", raw_neighbors[0])
