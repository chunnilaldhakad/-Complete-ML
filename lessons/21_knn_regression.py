"""Predict a synthetic exam score using k-nearest neighbors."""
from math import dist
from statistics import mean, pstdev

# Each input pair contains study hours and the number of practice questions.
train = [((1, 10), 45), ((2, 35), 56), ((3, 20), 58), ((4, 60), 72),
         ((5, 40), 70), ((6, 85), 85), ((7, 55), 80), ((8, 95), 92)]
query = (6, 35)
raw_neighbors = sorted(train, key=lambda row: dist(query, row[0]))
print("Nearest in raw units:", raw_neighbors[0])

# Centering cancels in pairwise differences; divide each difference by its training SD.
scales = [pstdev(column) or 1.0 for column in zip(*(x for x, _ in train))]


def distance(a, b):
    return sum(((u - v) / scale) ** 2 for u, v, scale in zip(a, b, scales, strict=True)) ** 0.5


neighbors = sorted(train, key=lambda row: distance(query, row[0]))
print("Nearest after scaling:", neighbors[0])

def predict(x, k):
    if not 1 <= k <= len(train):
        raise ValueError("k must be between 1 and the training size")
    # Stable sorting breaks distance ties by the original training order.
    ranked = sorted(train, key=lambda row: distance(x, row[0]))
    return mean(score for _, score in ranked[:k])


assert predict(query, 1) == neighbors[0][1]
print("Three-neighbor score:", predict(query, 3))

validation = [((1.5, 15), 48), ((3.5, 50), 67), ((6.5, 70), 81)]


def mae(rows, k):
    return mean(abs(y - predict(x, k)) for x, y in rows)


errors = {k: mae(validation, k) for k in (1, 3, 5)}
best_k = min(errors, key=errors.get)
print("Validation MAE by k:", errors)
print("Selected k:", best_k)

test = [((2.5, 27), 57), ((4.5, 42), 71), ((7.5, 89), 88)]
baseline = mean(y for _, y in train)
baseline_mae = mean(abs(y - baseline) for _, y in test)
print(f"Test MAE in marks: training mean {baseline_mae:.2f}, KNN {mae(test, best_k):.2f}")
