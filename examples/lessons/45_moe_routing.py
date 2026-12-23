"""第 45 课 · MoE 每次只选两个专家，为什么要存四份权重？"""

from math import exp, isclose, log

a = log(3)
scores = [
    [a, 0, -1, -2], [a, -1, 0, -2], [a, 0, -1, -2], [a, -1, -2, 0],
    [a, -1, 0, -2], [a, -1, -2, 0], [-1, -2, a, 0], [-1, a, -2, 0],
]
routes, outputs = [], []
for t, row in enumerate(scores):
    ids = sorted(range(len(row)), key=lambda e: (-row[e], e))[:2]
    mass = [exp(row[e] - row[ids[0]]) for e in ids]
    weights = [m / sum(mass) for m in mass]
    x = t + 1
    y = sum(w * (e + 1) * x for w, e in zip(weights, ids))
    assert isclose(sum(weights), 1)
    routes.append(ids)
    outputs.append(y)
    print(t, ids, round(y, 2))

assert routes[1] == [0, 2] and isclose(outputs[1], 3)
assert {e for pair in routes for e in pair} == {0, 1, 2, 3}
