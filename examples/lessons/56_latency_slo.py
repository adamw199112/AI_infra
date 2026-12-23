"""第 56 课 · 两个副本的 p95 怎么合并，首字延迟达标了吗？"""

from itertools import accumulate
from math import ceil, inf, isclose

edges = [0.25, 0.5, 1, 2, inf]
a, b = [20, 18, 8, 2, 0], [8, 12, 17, 7, 4]
counts = list(accumulate(x + y for x, y in zip(a, b)))
assert counts == [28, 58, 83, 92, 96]

success = counts[-1]
rank = success * 0.95
i = next(i for i, c in enumerate(counts) if c >= rank)
assert 0 < i < len(edges) - 1
fraction = (rank - counts[i-1]) / (counts[i] - counts[i-1])
estimate = edges[i-1] + fraction * (edges[i] - edges[i-1])
print("rank", ceil(rank), "p95 estimate", round(estimate, 3))

failures, target = 4, 95
requests = success + failures
good = counts[edges.index(1)]
bad = requests - good
budget = requests * (100 - target) // 100
print("good", good, "of", requests, "budget left", budget - bad)
assert isclose(estimate, 1 + 8.2/9)
assert (good, bad, budget, budget - bad) == (83, 17, 5, -12)
