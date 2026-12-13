"""Group synthetic study sessions by hours spent reading and solving problems."""
from itertools import combinations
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

def fit(points, initial_centers):
    """Alternate assignment and averaging until every membership is stable."""
    current = list(initial_centers)
    groups = assign(points, current)
    for _ in range(100):
        current = update_centers(points, groups, current)
        next_groups = assign(points, current)
        if next_groups == groups:
            return current, groups
        groups = next_groups
    raise RuntimeError("The iteration limit was reached before convergence")


centers, labels = fit(sessions, [sessions[0], sessions[2]])
inertia = sum(dist(point, centers[label]) ** 2 for point, label in zip(sessions, labels, strict=True))
print("Final memberships:", labels)
print("Final centers:", centers)
print(f"Within-cluster sum of squared distances: {inertia:.3f}")

alternate_centers, alternate_labels = fit(sessions, [sessions[0], sessions[-1]])
print("Memberships when the starts are far apart:", alternate_labels)

def partition(labels):
    return {frozenset(i for i, group in enumerate(labels) if group == label)
            for label in set(labels)}


_, reversed_labels = fit(sessions, [sessions[-1], sessions[0]])
print("Same groups after swapping center order:", partition(labels) == partition(reversed_labels))

# Each tuple is one measurement on a line. Where does the gap fall after fitting?
line = [(0,), (4,), (5,), (9,)]
for starts in [(line[0], line[1]), (line[1], line[2])]:
    fitted, groups = fit(line, starts)
    print("Starting centers:", starts, "Final centers:", fitted, "Groups:", groups)

def within_sum(points, centers, groups):
    return sum(dist(point, centers[group]) ** 2
               for point, group in zip(points, groups, strict=True))


for starts in [(line[0], line[1]), (line[1], line[2])]:
    print("Starting centers:", starts, "Inertia:", within_sum(line, *fit(line, starts)))

def best_restart(points, k):
    # Enumerating starts is practical here because the teaching dataset is tiny.
    fits = (fit(points, starts) for starts in combinations(points, k))
    return min(fits, key=lambda result: within_sum(points, *result))


print("Best observed-start inertia on the line:", within_sum(line, *best_restart(line, 2)))

scores = {}
for k in range(1, 5):
    scores[k] = within_sum(sessions, *best_restart(sessions, k))
    print(f"k={k}: inertia={scores[k]:.3f}")

for k in range(2, 5):
    print(f"Adding center {k} reduces inertia by {scores[k - 1] - scores[k]:.3f}")
# Look for a large early drop followed by smaller gains. An elbow is a heuristic.

def silhouette(points, groups, index):
    own = groups[index]
    peers = [p for i, p in enumerate(points) if groups[i] == own and i != index]
    others = set(groups) - {own}
    if not others:
        raise ValueError("Silhouette requires at least two occupied clusters")
    if not peers:
        return 0.0  # Conventional score for a singleton cluster.
    point = points[index]
    a = mean(dist(point, peer) for peer in peers)
    b = min(mean(dist(point, p) for p, label in zip(points, groups, strict=True)
                 if label == group) for group in others)
    return (b - a) / max(a, b) if max(a, b) else 0.0


print("First session's silhouette:", round(silhouette(sessions, labels, 0), 3))

for k in range(2, 5):
    _, groups = best_restart(sessions, k)
    average = mean(silhouette(sessions, groups, i) for i in range(len(sessions)))
    print(f"k={k}: mean silhouette={average:.3f}")
# A higher score indicates tighter groups relative to their nearest alternative.

new_session = (5, 6)
group = assign([new_session], centers)[0]
print("New session:", new_session, "Nearest learned center:", centers[group])

# Four sessions form a rectangle: (reading hours, problem-solving hours).
rectangle = [(1, 1), (1, 3), (5, 1), (5, 3)]
mixed_units = [(reading, 60 * solving) for reading, solving in rectangle]
_, hour_groups = best_restart(rectangle, 2)
_, mixed_groups = best_restart(mixed_units, 2)
print("Both axes in hours:", hour_groups)
print("Solving axis in minutes:", mixed_groups)
# A one-hour solving difference now contributes 60² times as much squared distance.

# Set the intended metric explicitly: one hour on either activity has equal weight.
def session_in_hours(reading_hours, solving_minutes):
    return reading_hours, solving_minutes / 60


canonical = [session_in_hours(*session) for session in mixed_units]
canonical_centers, canonical_groups = best_restart(canonical, 2)
print("Original grouping recovered:", partition(canonical_groups) == partition(hour_groups))
query = session_in_hours(4, 120)
print("Center for 4 reading hours and 120 solving minutes:",
      canonical_centers[assign([query], canonical_centers)[0]])
