"""Choose representative study sessions using Euclidean distance in hours."""
from math import dist

higher_hours = [(6, 6), (6, 7), (7, 6)]


def total_distance(candidate, points):
    return sum(dist(candidate, point) for point in points)


for candidate in higher_hours:
    print("Candidate and total distance:", candidate, round(total_distance(candidate, higher_hours), 3))
