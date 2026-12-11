"""Group synthetic study sessions by hours spent reading and solving problems."""
from math import dist
from statistics import mean

sessions = [(1, 1), (1, 2), (2, 1), (6, 6), (6, 7), (7, 6)]
# Both coordinates are hours. Start with two observed sessions as centers.
centers = [sessions[0], sessions[2]]


def assign(points, centers):
    return [min(range(len(centers)), key=lambda i: dist(point, centers[i])) for point in points]


labels = assign(sessions, centers)
print("First assignments (zero-based cluster IDs):", labels)
