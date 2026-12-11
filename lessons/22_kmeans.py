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

def update_centers(points, labels, previous):
    updated = []
    for i, old_center in enumerate(previous):
        members = [p for p, label in zip(points, labels, strict=True) if label == i]
        # Keep the previous center if a cluster receives no sessions.
        updated.append(tuple(map(mean, zip(*members))) if members else old_center)
    return updated


centers = update_centers(sessions, labels, centers)
print("Centers after averaging the first groups:", centers)
