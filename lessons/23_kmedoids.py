"""Choose representative study sessions using Euclidean distance in hours."""
from itertools import combinations
from math import dist
from statistics import mean

higher_hours = [(6, 6), (6, 7), (7, 6)]


def total_distance(candidate, points):
    return sum(dist(candidate, point) for point in points)


for candidate in higher_hours:
    print("Candidate and total distance:", candidate, round(total_distance(candidate, higher_hours), 3))


def medoid(points):
    """Return the first observed point attaining the minimum total distance."""
    return min(points, key=lambda candidate: total_distance(candidate, points))


def centroid(points):
    return tuple(map(mean, zip(*points)))


print("Medoid and centroid:", medoid(higher_hours), centroid(higher_hours))

extended = higher_hours + [(10, 6)]
for name, center in [("medoid", medoid), ("centroid", centroid)]:
    before, after = center(higher_hours), center(extended)
    print(f"{name}: {before} -> {after}; shift = {dist(before, after):.3f} hours")

# Double the distance from a fixed center and compare the two loss contributions.
for point in [(8, 6), (10, 6)]:
    distance = dist(point, (6, 6))
    print("Session, distance, squared distance:", point, distance, distance ** 2)

sessions = [(1, 1), (1, 2), (2, 1)] + higher_hours


def nearest(point, representatives):
    return min(representatives, key=lambda center: dist(point, center))


trial_pair = (sessions[0], sessions[1])
print("Trial representatives:", trial_pair)
for session in sessions:
    print(session, "belongs to", nearest(session, trial_pair))


def assignment_cost(points, representatives):
    return sum(dist(point, nearest(point, representatives)) for point in points)


swapped_pair = (trial_pair[0], higher_hours[0])
for pair in (trial_pair, swapped_pair):
    print("Representative pair and assignment cost:", pair, round(assignment_cost(sessions, pair), 3))

# Six sessions have only 15 distinct pairs, so we can check every candidate.
best_pair = min(combinations(sessions, 2), key=lambda pair: assignment_cost(sessions, pair))
print("Optimal pair and cost:", best_pair, assignment_cost(sessions, best_pair))

# Keep the selected representatives fixed and measure distance on new sessions.
held_out = [(2, 2), (7, 7), (10, 6)]
mean_distance = assignment_cost(held_out, best_pair) / len(held_out)
farthest = max(held_out, key=lambda p: dist(p, nearest(p, best_pair)))
print(f"Held-out mean distance: {mean_distance:.3f} hours")
print("Least well represented session:", farthest)
