"""第 71 课 · FSDP2 怎样用一片权重完成整层计算？"""

from itertools import chain

shards = [[10, 20], [30, 40]]
full = list(chain.from_iterable(shards))
grads = [[2, 4, 6, 8], [6, 8, 10, 12]]
parts = []
for rank, weights in enumerate(shards):
    start = rank * len(weights)
    own = [sum(g[j] for g in grads) / len(grads)
           for j in range(start, start + len(weights))]
    parts.append(own)

updated = [[w - 0.5 * g for w, g in zip(ws, gs)]
           for ws, gs in zip(shards, parts)]
reference = [w - 0.5 * (x + y) / 2
             for w, x, y in zip(full, *grads)]
assert parts == [[4, 6], [8, 10]]
assert list(chain.from_iterable(updated)) == reference
print(parts, updated)
