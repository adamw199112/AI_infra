"""第 46 课 · 专家总容量够用，为什么还会丢掉部分分支？"""

from math import ceil

routes = [[0, 1], [0, 2], [0, 1], [0, 3],
          [0, 2], [0, 3], [2, 3], [1, 3]]
experts = 4
total = sum(map(len, routes))

def admit(factor):
    capacity = ceil(factor * total / experts)
    used = [0] * experts
    dropped = []
    for t, pair in enumerate(routes):
        for e in pair:
            if used[e] < capacity:
                used[e] += 1
            else:
                dropped.append((t, e))
    empty = experts * capacity - sum(used)
    affected = {t for t, e in dropped}
    assert sum(used) + len(dropped) == total
    print(capacity, used, empty, dropped, sorted(affected))
    return dropped, empty

assert admit(1.00) == ([(4, 0), (5, 0)], 2)
assert admit(1.25) == ([(5, 0)], 5)
assert admit(1.50) == ([], 8)
